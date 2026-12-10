"""4-3절 참고 확인 (결과를 본 뒤 추가 — 판정·모델 선택에 쓰지 않음).

4-3절 "단독: E1 기상"(조절 변수 + 기상 특성)의 교차검증 AUC가 0.5보다 조금 낮게 나와(바깥 4구간 모두), 이것이 분석 과정
(앞쪽 대조·앞으로만 분할·목록별 세트)에서 생기는 현상인지 가짜 사례로 확인한다. 3-5절 누수 점검 (6)과 같은 가짜 사례 세트
(시드 42~44, 지진과 무관한 시각)에 실제와 같은 모델(바깥 구간마다 4-2절에서 고른 부스팅 설정)·같은 앞으로만 분할로
B0·E1 단독·E2 단독(비교용)을 돌리고, 전체 AUC·묶음 안 AUC(같은 묶음의 사례와 대조끼리만 비교)·바깥 구간별 AUC를 구한다.
실제 자료로 다시 계산한 예측이 노트북 4-3절 예측과 같은지도 확인한다(모델을 똑같이 재현했는지).

실행: python scripts/fake_e1_check.py (약 6분, NCEP 원본 필요) → data/processed/fake_e1_check.json
노트북은 저장된 결과만 읽는다. 지문(결과 파일 지문·이 파일·가짜 사례 시험 코드·바깥 구간별 설정)이 다르면 멈춘다.
"""
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import casecross as cc  # noqa: E402
import fake_case_test as fct  # noqa: E402

CACHE = cc.OUT / "fake_e1_check.json"
MOD = ["mod_depth", "mod_mag", "mod_abslat"]
E1_ML = ["e1_slp_hpa_d1", "e1_slp_anom30_d1", "e1_slp_change1_d1", "e1_precip_d1", "e1_precip_prior2", "e1_precip_prior7", "e1_etc_prior30"]
E2_ML = ["e2_kp_max_d1", "e2_ap_d1", "e2_storm5_prior30", "e2_storm7_prior30"]
CONFIGS = {"B0 (조절 변수만)": MOD, "단독: E1 기상": MOD + E1_ML, "단독: E2 지자기": MOD + E2_ML}
SEEDS = (42, 43, 44)


def _key(fold_params):
    files = [Path(__file__), Path(fct.__file__)]
    body = cc.build_signature() + repr([dict(sorted(p.items())) for p in fold_params]) + repr(CONFIGS) + repr(SEEDS)
    return hashlib.sha256(b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in files) + body.encode()).hexdigest()[:16]


def within_set_auc(y, p, sid):
    """묶음 안에서 사례 예측이 대조 예측보다 큰 비율(같으면 0.5) — 묶음 사이 비교를 뺀 AUC."""
    df = pd.DataFrame({"y": y, "p": p, "s": sid})
    case = df[df.y == 1].set_index("s").p
    ctl = df[df.y == 0]
    cp = case.reindex(ctl.s).to_numpy()
    return float(np.mean((cp > ctl.p.to_numpy()) + 0.5 * (cp == ctl.p.to_numpy())))


def _summary(kind, name, y, p, sid, fold):
    r = {"자료": kind, "모델": name, "전체 AUC": roc_auc_score(y, p), "묶음 안 AUC": within_set_auc(y, p, sid)}
    for k in range(int(fold.max()) + 1):
        m = fold == k
        r[f"바깥 {k + 2}구간"] = roc_auc_score(y[m], p[m])
    return r


def compute(fold_params, log=print):
    hgb = lambda k: HistGradientBoostingClassifier(**fold_params[k], early_stopping=False, random_state=cc.SEED)
    rows = []
    # 1. 실제 자료: 노트북 4-3절 예측(delta_4_3.parquet)을 똑같이 다시 만드는지
    cc_ml = pd.read_parquet(cc.OUT / "cc_ml.parquet")
    ml_all, first_diff = cc.ml_pool(cc_ml, with_test=True)
    pool = ml_all.iloc[:int((ml_all.list_end != cc.FULL_LIST).sum())]
    plan = cc.eval_plan()
    splits = cc.eval_splits(ml_all, first_diff, plan)
    cv = [splits[k] for k in np.flatnonzero(plan.kind == "바깥")]
    tested = np.sort(np.concatenate([te for _, te in cv]))
    X, y = pool[list(dict.fromkeys(sum(CONFIGS.values(), [])))].astype(float), pool.is_case.astype(int)
    d43 = pd.read_parquet(cc.OUT / "delta_4_3.parquet")
    fold_of = np.empty(len(pool), int)
    for k, (_, te) in enumerate(cv):
        fold_of[te] = k
    for name, feats in CONFIGS.items():
        p = np.full(len(y), np.nan)
        for k, (tr, te) in enumerate(cv):
            p[te] = hgb(k).fit(X[feats].iloc[tr], y.iloc[tr]).predict_proba(X[feats].iloc[te])[:, 1]
        p = p[tested]
        assert np.allclose(p, d43[name].to_numpy()), f"{name}: 노트북 4-3절 예측과 다름 — 모델을 똑같이 재현하지 못함"
        rows.append(_summary("실제", name, y.to_numpy()[tested], p, pool.set_id.to_numpy()[tested], fold_of[tested]))
    log("  실제 자료: 노트북 4-3절 예측과 같음")
    del cc_ml, ml_all, pool, X
    # 2. 가짜 사례 세트: 3-5절 (6)과 같은 세트·같은 분할
    m5, _ = cc.load_catalogs(cc.DEV_LIST)
    real = cc.make_cases(m5)
    real = real[real.time < cc.DEV_END].reset_index(drop=True)
    g = cc.load_gfz()
    outer = fct.outer_plan()
    for s in SEEDS:
        t0 = time.time()
        sets = fct.build_fake_sets(s, real, g)
        ys, ps, sids, folds = [], {n: [] for n in CONFIGS}, [], []
        for k, r in enumerate(outer.itertuples()):
            tr = sets[r.train_list]
            tr = tr[tr.case_t < fct._day(r.train_end)]
            te = sets[r.test_list]
            te = te[(te.case_t >= fct._day(r.test_start)) & (te.case_t < fct._day(r.test_end))]
            tr = tr[~cc._overlapping_sets(tr, te.t.min(), te.t.max())]
            for name, feats in CONFIGS.items():
                ps[name].append(hgb(k).fit(tr[feats].astype(float), tr.is_case.astype(int)).predict_proba(te[feats].astype(float))[:, 1])
            ys.append(te.is_case.astype(int).to_numpy()); sids.append(te.set_id.to_numpy()); folds.append(np.full(len(te), k))
        yy, sid, fold = np.concatenate(ys), np.concatenate(sids), np.concatenate(folds)
        for name in CONFIGS:
            rows.append(_summary(f"가짜 시드 {s}", name, yy, np.concatenate(ps[name]), sid, fold))
        log(f"  가짜 시드 {s}: 시험한 묶음 {len(np.unique(sid)):,}개 ({time.time() - t0:.0f}초)")
        del sets
    return rows


def check(fold_params, rerun=False, log=print):
    """노트북: 저장된 결과를 표로 돌려준다(계산하지 않음). 지문이 다르면 멈춘다(NCEP 원본이 없으면 안내만 하고 읽음)."""
    key = _key(fold_params)
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    if cache.get("key") != key:
        if cache and not any((cc.DATA / "ncep").glob("*.nc")):
            log("안내: NCEP 원본이 없어 다시 계산할 수 없습니다. 저장된 결과를 읽습니다.")
        else:
            raise RuntimeError("가짜 사례 E1 확인 결과가 없거나 지금 입력과 다릅니다 — 먼저 python scripts/fake_e1_check.py 를 실행하세요.")
    return pd.DataFrame(cache["rows"])


def notebook_fold_params():
    """노트북 4-2절과 같은 부스팅 후보와 바깥 구간별 선택(tune_4_2.pkl의 chosen)."""
    from scipy.stats import loguniform, randint, uniform
    from sklearn.model_selection import ParameterSampler
    base = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=0.0)
    space = {"learning_rate": loguniform(0.02, 0.2), "max_iter": randint(100, 1001), "max_leaf_nodes": randint(8, 32),
             "min_samples_leaf": randint(50, 501), "l2_regularization": uniform(0, 10)}
    grid = [base] + [{k: (round(float(v), 4) if k in ("learning_rate", "l2_regularization") else int(v)) for k, v in d.items()}
                     for d in ParameterSampler(space, n_iter=14, random_state=cc.SEED)]
    tune = pickle.loads((cc.OUT / "tune_4_2.pkl").read_bytes())
    return [grid[j] for j in tune["그래디언트 부스팅"]["chosen"]]


if __name__ == "__main__":
    t0 = time.time()
    fp = notebook_fold_params()
    rows = compute(fp)
    CACHE.write_text(json.dumps({"key": _key(fp), "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {CACHE} ({time.time() - t0:.0f}초)")
