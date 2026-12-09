"""가짜 사례 시험 (노트북 3-5절 누수 점검 (6)).

실제 개발 구간 사례의 장소에 개발 구간의 무작위 시각(가짜 사례)을 넣고, 분류 모델용 세트(cc_ml)와 같은 함수로
앞쪽 대조·특성·분할을 만들어 교차검증 AUC를 본다. 가짜 사례 시각은 지진과 무관하므로 누수가 없으면 AUC ≈ 0.5.

- 가짜 사례 시각: 1974-01-01 ~ 2020-06-30에서 균등하게 뽑되, 대조 자격과 같은 기준을 만족해야 함
  (사례 규모 이상인 본진의 Gardner-Knopoff 창 밖). 가짜 사례에는 "자기 군집"이 없으므로 모든 군집의 본진을 봄.
- 대조·특성: cc.sample_controls(prior_only=True), cc.add_v1(exclude_case_aftershocks=False), cc.add_gfz,
  cc.add_ncep, cc.add_e4_meta — cc_ml을 만드는 함수 그대로. 대조 5개 묶음만, 분할은 cc.blocked_purged_splits.
- 민감도 확인(일부러 누수를 넣은 예 — 누수를 보여 주기 위한 잘못된 예, 결론에 쓰지 않음): 같은 가짜 사례에
  판정용 세트 방식(앞뒤 대조 + V1 사례 여진 제외)을 쓰면 AUC가 0.5에서 벗어나는지 본다.

결과는 data/processed/fake_case_test.json에 캐시. 지문 = casecross 결과 지문(스크립트·입력) + 이 파일 + 특성·모델 설정·시드.
NCEP 원본이 없으면 다시 계산할 수 없으므로 캐시를 그대로 읽는다(채점 환경).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import casecross as cc  # noqa: E402

CACHE = cc.OUT / "fake_case_test.json"


def fake_case_times(cases, m5, rng, n_try=200):
    """사례 장소마다 개발 구간의 무작위 시각 하나. 사례 규모 이상인 모든 본진의 Gardner-Knopoff 창 밖이어야 함."""
    ms = m5[m5.is_mainshock].reset_index(drop=True)
    Lm, Tm = cc.gk_window(ms.mag.to_numpy())
    mt, mmag = ms.t.to_numpy(), ms.mag.to_numpy()
    tree = cc._tree(ms.latitude, ms.longitude)
    idx, dist = tree.query_radius(np.radians(cases[["latitude", "longitude"]].to_numpy()),
                                  r=Lm.max() / cc.R_EARTH, return_distance=True)
    lo, hi = cc.to_days([cc.CASE_START])[0], cc.to_days([cc.DEV_END])[0]
    out = np.full(len(cases), np.nan)
    for i, mc in enumerate(cases.mag.to_numpy()):
        j, d = idx[i], dist[i] * cc.R_EARTH
        j = j[(mmag[j] >= mc) & (d <= Lm[j])]
        cand = lo + rng.random(n_try) * (hi - lo)
        ok = ~(np.abs(cand[:, None] - mt[j][None, :]) <= Tm[j][None, :]).any(axis=1) if len(j) else np.ones(n_try, bool)
        if ok.any():
            out[i] = cand[ok][0]
    return out


def build_fake_set(seed, m5, eq, g, prior_only=True, exclude_case_aftershocks=False, with_ncep=True):
    """가짜 사례 세트 하나 (대조 5개 묶음, 개발 구간)."""
    rng = np.random.default_rng(seed)
    real = cc.make_cases(m5)
    real = real[real.time < cc.DEV_END].reset_index(drop=True)
    t_fake = fake_case_times(real, m5, rng)
    fc = real[~np.isnan(t_fake)].copy()
    fc["t"] = t_fake[~np.isnan(t_fake)]
    fc["time"] = cc.from_days(fc.t.to_numpy())
    fc = fc.sort_values("t", ignore_index=True)
    fc["set_id"] = np.arange(len(fc))
    # 대조 자격: 가짜 사례에는 자기 군집이 없음 → 어떤 군집과도 다른 이름으로 모든 군집의 본진을 봄
    rows = cc.sample_controls(fc.assign(case_id="__fake__"), m5, eq.t.max(), rng, prior_only=prior_only)
    # V1: 분류 모델용 규칙(여진 제외 없음)에서는 case_id를 쓰지 않음. 민감도 확인용 옛 규칙은 실제 사례의 군집을 "자기 군집"으로 둠
    cc.add_v1(rows, fc, eq, exclude_case_aftershocks=exclude_case_aftershocks)
    cc.add_gfz(rows, g)
    cc.add_e4_meta(rows)
    if with_ncep:
        cc.add_ncep([rows], fc)
    return cc.complete_sets(rows[rows.split == "dev"])


def oof_auc(df, feats, log1p_cols, model):
    X = df[feats].astype(float)
    X[log1p_cols] = np.log1p(X[log1p_cols])
    y = df.is_case.astype(int)
    p = np.full(len(y), np.nan)
    for tr, te in cc.blocked_purged_splits(df, n_blocks=5):
        p[te] = clone(model).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1]
    return roc_auc_score(y, p)


def run(feats, log1p_cols, models, seeds=(42, 43, 44), leak_model=None, leak_feats=None, rerun=False, log=print):
    """seeds마다 가짜 사례 세트를 만들고 models(이름 → 학습 전 모델)의 교차검증 AUC.
    leak_model: 민감도 확인(앞뒤 대조 + 여진 제외 V1, 시드 seeds[0])에 쓸 모델, leak_feats: 그 특성."""
    leak_feats = leak_feats or feats
    spec = repr((feats, log1p_cols, sorted((k, repr(m)) for k, m in models.items()), list(seeds), repr(leak_model), leak_feats))
    key = hashlib.sha256((cc.build_signature() + Path(__file__).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
                          + spec).encode()).hexdigest()[:16]
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    has_ncep = any((cc.DATA / "ncep").glob("*.nc"))
    if not rerun and (cache.get("key") == key or (not has_ncep and cache)):
        if cache.get("key") != key:
            log("안내: NCEP 원본이 없어 가짜 사례 시험을 다시 계산할 수 없습니다. 저장된 결과를 읽습니다.")
        return cache
    m5, eq = cc.load_catalogs()
    g = cc.load_gfz()
    res = {"key": key, "seeds": {}}
    for s in seeds:
        t0 = time.time()
        df = build_fake_set(s, m5, eq, g)
        res["seeds"][str(s)] = {"n_sets": int(df.set_id.nunique()), "n_rows": len(df),
                                **{name: oof_auc(df, feats, log1p_cols, m) for name, m in models.items()}}
        log(f"  시드 {s}: {res['seeds'][str(s)]} ({time.time() - t0:.0f}초)")
    if leak_model is not None:
        t0 = time.time()
        df = build_fake_set(seeds[0], m5, eq, g, prior_only=False, exclude_case_aftershocks=True)
        res["leak_example"] = {"n_sets": int(df.set_id.nunique()), "auc": oof_auc(df, leak_feats, [c for c in log1p_cols if c in leak_feats], leak_model)}
        log(f"  (잘못된 예) 앞뒤 대조 + 여진 제외 V1: {res['leak_example']} ({time.time() - t0:.0f}초)")
    CACHE.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res
