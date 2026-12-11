"""가짜 사례 시험 (노트북 3-5절 누수 점검 (6)).

실제 개발 구간 사례의 장소에 개발 구간의 무작위 시각(가짜 사례)을 넣고, 분류 모델용 세트(cc_ml)와 같은 함수·같은 평가 방법으로
앞쪽 대조·특성·분할을 만들어 교차검증 AUC를 본다. 가짜 사례 시각은 지진과 무관하므로 누수가 없으면 AUC ≈ 0.5.

- 가짜 사례 시각: 1974-01-01 ~ 2020-06-30에서 균등하게 뽑되, 대조 자격과 같은 기준을 만족해야 함
  (사례 규모 이상인 본진의 Gardner-Knopoff 창 밖). 가짜 사례에는 "자기 군집"이 없으므로 모든 군집의 본진을 봄.
  사례 장소·규모는 2021 이전 목록의 개발 구간 사례에서 가져옴.
- 평가는 실제 모델과 같은 방법(cc.eval_plan의 바깥 평가 4개): 2~5구간을 앞으로만 시험. 구간마다 학습 세트는
  시험 시작 전 목록(본진·대조 자격)으로 만들고, 학습 사례는 1974-07-01부터 시험 시작 6개월 전까지의 7월~6월 온전한 해,
  시험 세트는 2021 이전 목록으로 만들고 시험 사례는 온전한 달력 해(2026-12-10, 계절 흔적 누수 수정).
  시드마다 세트 5개(학습용 1984·1994·2003·2012, 시험용 2021). AUC는 시험한 행(1984~2019년 사례)을 모두 모아 계산.
- 대조·특성: cc.sample_controls(prior_only=True), cc.add_v1(exclude_case_aftershocks=False), cc.add_gfz,
  cc.add_ncep, cc.add_e4_meta — cc_ml을 만드는 함수 그대로. 대조 5개 묶음만.
- 민감도 확인(일부러 누수를 넣은 예 — 누수를 보여 주기 위한 잘못된 예, 결론에 쓰지 않음): 같은 가짜 사례에
  판정용 세트 방식(앞뒤 대조 + V1 사례 여진 제외)을 쓰면 AUC가 0.5에서 벗어나는지 본다(같은 분할).
- 옛 분할 비교(누수를 보여 주기 위한 잘못된 예, 결론에 쓰지 않음): 같은 가짜 사례 세트·같은 모델을 고치기 전의 분할
  (cc.wrong_eval_plan_half_year — 학습이 6월 30일에 끝나고 5구간 시험에 2020년 1~6월이 들어감)로도 평가해 "WRONG_half_year"에 둔다.
  두 분할의 바깥 평가는 학습 목록·학습 끝이 같아 같은 세트를 쓴다.

결과는 data/processed/fake_case_test.json에 캐시. 지문 = casecross 결과 지문(스크립트·입력) + 이 파일 + 특성·모델 설정·시드·두 분할.
NCEP 원본이 없으면 다시 계산할 수 없으므로 캐시를 그대로 읽는다(채점 환경).
"""
import gc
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


def _day(s):
    """날짜(문자열 또는 UTC 시각, 예: cc.CASE_START) → 1970-01-01부터의 일수."""
    ts = pd.Timestamp(s)
    return cc.to_days([ts if ts.tzinfo else ts.tz_localize("UTC")])[0]


def outer_plan(plan=None):
    """실제 모델과 같은 바깥 평가 4개 (plan이 없으면 cc.eval_plan)."""
    plan = cc.eval_plan() if plan is None else plan
    return plan[plan.kind == "바깥"].reset_index(drop=True)


def fold_rows(sets, r):
    """바깥 평가 한 줄 r의 (학습 묶음, 시험 묶음): 학습 = 학습 목록 세트에서 사례가 [train_start, train_end),
    시험 = 시험 목록 세트에서 사례가 [test_start, test_end). 겹침 제거는 실제 평가와 같은 안전장치."""
    tr = sets[r.train_list]
    tr = tr[(tr.case_t >= _day(r.train_start)) & (tr.case_t < _day(r.train_end))]
    te = sets[r.test_list]
    te = te[(te.case_t >= _day(r.test_start)) & (te.case_t < _day(r.test_end))]
    return tr[~cc._overlapping_sets(tr, te.t.min(), te.t.max())], te


def n_tested(sets, plan=None):
    """바깥 평가 4개에서 시험하는 묶음 수."""
    return int(sum(fold_rows(sets, r)[1].set_id.nunique() for r in outer_plan(plan).itertuples()))


def fake_case_times(cases, m5, rng, n_try=200):
    """사례 장소마다 개발 구간의 무작위 시각 하나. 사례 규모 이상인 모든 본진의 Gardner-Knopoff 창 밖이어야 함.
    난수는 장소마다 n_try개씩 늘 같은 양을 쓰므로, 본진 목록이 달라도 후보 시각은 같고 고르는 결과만 달라진다."""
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


def build_fake_set(seed, real, list_end, case_lo, case_hi, g, prior_only=True, exclude_case_aftershocks=False):
    """가짜 사례 세트 하나(NCEP 특성 전): 목록 list_end로 가짜 사례 시각과 대조 자격을 정하고, 사례 시각이 [case_lo, case_hi)인 묶음.
    반환: (행, 가짜 사례 표) — NCEP는 여러 세트를 함께 붙임(cc.add_ncep)."""
    m5, eq = cc.load_catalogs(list_end)
    rng = np.random.default_rng(seed)
    t_fake = fake_case_times(real, m5, rng)
    fc = real[~np.isnan(t_fake)].copy()
    fc["t"] = t_fake[~np.isnan(t_fake)]
    fc = fc[(fc.t >= case_lo) & (fc.t < case_hi)].sort_values("t", ignore_index=True)
    fc["time"] = cc.from_days(fc.t.to_numpy())
    fc["set_id"] = np.arange(len(fc))
    # 대조 자격: 가짜 사례에는 자기 군집이 없음 → 어떤 군집과도 다른 이름으로 모든 군집의 본진을 봄
    rows = cc.sample_controls(fc.assign(case_id="__fake__"), m5, cc._data_end_t(list_end, eq), rng, prior_only=prior_only)
    # V1: 분류 모델용 규칙(여진 제외 없음)에서는 case_id를 쓰지 않음. 민감도 확인용 옛 규칙은 실제 사례의 군집을 "자기 군집"으로 둠
    cc.add_v1(rows, fc, eq, exclude_case_aftershocks=exclude_case_aftershocks)
    cc.add_gfz(rows, g)
    cc.add_e4_meta(rows)
    return rows, fc


def build_fake_sets(seed, real, g, prior_only=True, exclude_case_aftershocks=False, with_ncep=True):
    """바깥 평가 4개에 필요한 세트 5개: {목록 끝: 대조 5개 묶음}. 학습용은 사례가 1974-01-01부터 시험 시작 6개월 전까지,
    시험용(2021 이전)은 1984년부터 개발 구간 끝까지. 평가에 쓰는 사례 구간은 fold_rows가 분할 표대로 고른다."""
    plan = outer_plan()
    specs = {r.train_list: (cc.CASE_START, r.train_end) for r in plan.itertuples()}
    specs[cc.DEV_LIST] = (plan.test_start.min(), cc.DEV_END)
    built = {le: build_fake_set(seed, real, le, _day(lo), _day(hi), g, prior_only, exclude_case_aftershocks)
             for le, (lo, hi) in specs.items()}
    if with_ncep:
        cc.add_ncep([r for r, _ in built.values()], [c for _, c in built.values()])
    return {le: cc.complete_sets(r[r.split == "dev"]) for le, (r, _) in built.items()}


def forward_auc(sets, feats, log1p_cols, model, plan=None):
    """바깥 4구간을 앞으로만(fold_rows): 학습 = 시험 시작 전 목록 세트, 시험 = 2021 이전 목록 세트의 그 구간.
    반환: 시험한 행을 모두 모은 AUC."""
    def X(df):
        x = df[feats].astype(float)
        x[log1p_cols] = np.log1p(x[log1p_cols])
        return x
    ys, ps = [], []
    for r in outer_plan(plan).itertuples():
        tr, te = fold_rows(sets, r)
        ps.append(clone(model).fit(X(tr), tr.is_case.astype(int)).predict_proba(X(te))[:, 1])
        ys.append(te.is_case.astype(int).to_numpy())
    return roc_auc_score(np.concatenate(ys), np.concatenate(ps))


def run(feats, log1p_cols, models, seeds=(42, 43, 44), leak_model=None, leak_feats=None, rerun=False, log=print):
    """seeds마다 가짜 사례 세트를 만들고 models(이름 → 학습 전 모델)의 교차검증 AUC(지금 분할 → "seeds").
    같은 세트·같은 모델로 옛 분할(누수를 보여 주기 위한 잘못된 예 — 결론에 쓰지 않음)의 AUC도 구함 → "WRONG_half_year".
    leak_model: 민감도 확인(앞뒤 대조 + 여진 제외 V1, 시드 seeds[0], 지금 분할)에 쓸 모델, leak_feats: 그 특성."""
    leak_feats = leak_feats or feats
    plan, wrong = outer_plan(), outer_plan(cc.wrong_eval_plan_half_year())
    same = ["train_list", "train_end", "test_list", "test_start"]
    assert plan[same].equals(wrong[same]), "두 분할의 바깥 평가는 같은 세트(학습 목록·학습 끝)를 써야 함"
    spec = repr((feats, log1p_cols, sorted((k, repr(m)) for k, m in models.items()), list(seeds), repr(leak_model), leak_feats,
                 plan.to_dict("records"), wrong.to_dict("records")))
    key = hashlib.sha256((cc.build_signature() + Path(__file__).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
                          + spec).encode()).hexdigest()[:16]
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    has_ncep = any((cc.DATA / "ncep").glob("*.nc"))
    if not rerun and (cache.get("key") == key or (not has_ncep and cache)):
        if cache.get("key") != key:
            log("안내: NCEP 원본이 없어 가짜 사례 시험을 다시 계산할 수 없습니다. 저장된 결과를 읽습니다.")
        return cache
    m5, _ = cc.load_catalogs(cc.DEV_LIST)
    real = cc.make_cases(m5)
    real = real[real.time < cc.DEV_END].reset_index(drop=True)          # 사례 장소·규모: 2021 이전 목록의 개발 구간 사례
    g = cc.load_gfz()
    res = {"key": key, "seeds": {}, "WRONG_half_year": {}}
    for s in seeds:
        t0 = time.time()
        sets = build_fake_sets(s, real, g)
        for out, p in [(res["seeds"], None), (res["WRONG_half_year"], cc.wrong_eval_plan_half_year())]:
            n_test = n_tested(sets, p)
            out[str(s)] = {"n_sets": n_test, "n_rows": n_test * (cc.N_CTRL + 1),
                           **{name: forward_auc(sets, feats, log1p_cols, m, p) for name, m in models.items()}}
        del sets
        gc.collect()
        log(f"  시드 {s}: {res['seeds'][str(s)]} / (잘못된 예, 옛 분할) {res['WRONG_half_year'][str(s)]} ({time.time() - t0:.0f}초)")
    if leak_model is not None:
        t0 = time.time()
        sets = build_fake_sets(seeds[0], real, g, prior_only=False, exclude_case_aftershocks=True)
        res["leak_example"] = {"n_sets": n_tested(sets),
                               "auc": forward_auc(sets, leak_feats, [c for c in log1p_cols if c in leak_feats], leak_model)}
        del sets
        gc.collect()
        log(f"  (잘못된 예) 앞뒤 대조 + 여진 제외 V1: {res['leak_example']} ({time.time() - t0:.0f}초)")
    CACHE.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res
