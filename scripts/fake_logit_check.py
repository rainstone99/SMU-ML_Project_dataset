"""3-5절 누수 점검 (9)의 이어짐 — 가짜 사례 로지스틱의 계절 쏠림 (결과를 본 뒤 추가 — 판정·모델 선택에 쓰지 않음).

가짜 사례 시험(3-5절 (6))에서 로지스틱의 교차검증 AUC가 고치기 전 분할에서 시드 3개 모두 0.5보다 조금 컸다(0.5003·0.5039·0.5002).
까닭은 계절 흔적 누수였다: 앞쪽 대조는 늘 사례보다 16~180일 앞서, 1~6월 사례는 계절 sin 값이 대조보다 크고 7~12월 사례는 작다.
온전한 해에서는 서로 상쇄되지만, 고치기 전 분할은 학습 자료(시험 시작 6개월 전 = 6월 30일에 끝남)와 바깥 5구간 시험(2020년 1~6월까지)에
1~6월이 반년 더 들어가, 로지스틱이 계절 값으로 사례를 구별하도록 배웠다. 분할을 온전한 해로 고친 뒤(cc.eval_plan) 그 쏠림이
사라졌는지 가짜 사례 세트로만 확인한다(실제 사례 자료는 쓰지 않음).

3-5절 (6)과 같은 가짜 사례 세트(시드 42~44)·같은 로지스틱(4-2절에서 고른 C)을 두 분할로 평가한다(같은 세트, 사례 구간만 다름):
  - "지금": cc.eval_plan (온전한 해)
  - "고치기 전": cc.wrong_eval_plan_half_year — 누수를 보여 주기 위한 잘못된 예, 결론에 쓰지 않음
- 모델: 전체 특성(가짜 사례 시험과 같은 AUC인지 확인), 특성 그룹을 하나씩 뺀 모델, 마지막 M6 이후 날 수 하나만 뺀 모델,
  조절 변수 + 계절만 쓴 모델. 전체 AUC·묶음 안 AUC·바깥 구간별 AUC와 사례 1~6월 / 7~12월 묶음의 묶음 안 AUC
  (같은 묶음의 사례 점수가 대조 점수보다 높은 비율, 같으면 절반).
- 계절: 바깥 구간마다 학습·시험의 사례 1~6월 / 7~12월 묶음별 (사례 값 − 같은 묶음 대조 평균)의 계절 sin·cos 평균과 묶음 수,
  전체 특성 로지스틱의 계절 계수.
- 특성마다(지금 분할의 시험 행): 묶음 안 AUC와 전체 단변량 AUC.

실행: python scripts/fake_logit_check.py (약 5분, NCEP 원본 필요) → data/processed/fake_logit_check.json
노트북은 저장된 결과만 읽는다. 지문(결과 파일 지문·이 파일·가짜 사례 시험 코드·특성·모델 설정·두 분할)이 다르면 멈춘다.
"""
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ.setdefault(_v, "2")              # 동시에 쓰는 코어 2개 (노트북과 같음)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import casecross as cc  # noqa: E402
import fake_case_test as fct  # noqa: E402

CACHE = cc.OUT / "fake_logit_check.json"
MOD = ["mod_depth", "mod_mag", "mod_abslat"]
V1_ALL = ["v1_n1d_100km", "v1_n7d_100km", "v1_n30d_100km", "v1_n1d_300km", "v1_n7d_300km", "v1_n30d_300km", "v1_days_since_m6"]
E1_ML = ["e1_slp_hpa_d1", "e1_slp_anom30_d1", "e1_slp_change1_d1", "e1_precip_d1", "e1_precip_prior2", "e1_precip_prior7", "e1_etc_prior30"]
E2_ML = ["e2_kp_max_d1", "e2_ap_d1", "e2_storm5_prior30", "e2_storm7_prior30"]
E3_ML = ["e3_f107_d1", "e3_f107_dev27_d1", "e3_sn_d1", "e3_sn_dev27_d1"]
E4_ML = ["e4_doy_sin", "e4_doy_cos"]
FEATS = MOD + V1_ALL + E1_ML + E2_ML + E3_ML + E4_ML          # 노트북 ML_FEATS와 같은 27개(노트북에서 확인)
LOG1P = V1_ALL[:6]                                          # 지진 수 → log(1+x) (노트북 V1_ALL[:6])
M6 = "v1_days_since_m6"
GROUPS = {"V1 최근 지진 활동": V1_ALL, "E1 기상": E1_ML, "E2 지자기": E2_ML, "E3 태양": E3_ML, "E4 계절": E4_ML}
CONFIGS = ({"전체 (가짜 사례 시험과 같은 모델)": FEATS, "B0 (조절 변수만)": MOD}
           | {f"제거: {g}": [c for c in FEATS if c not in f] for g, f in GROUPS.items()}
           | {"제거: 마지막 M6 이후 날 수": [c for c in FEATS if c != M6], "단독: E4 계절": MOD + E4_ML})
SEEDS = (42, 43, 44)
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)                       # 노트북 4-2절 로지스틱 후보
NOW, WRONG = "지금", "고치기 전"
PLANS = {NOW: cc.eval_plan, WRONG: cc.wrong_eval_plan_half_year}   # 고치기 전 = 누수를 보여 주기 위한 잘못된 예(결론에 쓰지 않음)


def make_logit(C):
    """노트북 4-2절 MAKERS["B1 로지스틱 (전체)"]와 같은 모델."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def notebook_C():
    """노트북 4-2절 FINAL_PARAMS["B1 로지스틱 (전체)"]와 같은 C: 바깥 4개 구간의 안쪽 AUC 평균이 가장 높은 후보."""
    tune = pickle.loads((cc.OUT / "tune_4_2.pkl").read_bytes())
    mean_inner = tune["B1 로지스틱 (전체)"]["inner"].groupby("조합")["안쪽 AUC"].mean()
    return C_GRID[int(mean_inner.idxmax())]


def _key(feats, log1p_cols, C):
    files = [Path(__file__), Path(fct.__file__)]
    body = cc.build_signature() + repr((list(feats), list(log1p_cols), float(C), CONFIGS, SEEDS,
                                        {k: f().to_dict("records") for k, f in PLANS.items()}))
    return hashlib.sha256(b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in files) + body.encode()).hexdigest()[:16]


def _X(df, feats):
    x = df[feats].astype(float)
    lc = [c for c in LOG1P if c in feats]
    x[lc] = np.log1p(x[lc])
    return x


def within_set_auc(y, p, sid):
    """묶음 안에서 사례 값이 대조 값보다 큰 비율(같으면 절반, 대조 값이 NaN인 쌍은 뺌) — 묶음 사이 비교를 뺀 AUC."""
    df = pd.DataFrame({"y": y, "p": p, "s": sid})
    case = df[df.y == 1].set_index("s").p
    ctl = df[df.y == 0]
    cp, op = case.reindex(ctl.s).to_numpy(), ctl.p.to_numpy()
    ok = ~(np.isnan(cp) | np.isnan(op))
    return float(np.mean((cp[ok] > op[ok]) + 0.5 * (cp[ok] == op[ok])))


def set_diff(df, col):
    """묶음마다 사례 값 − 같은 묶음 대조 값 평균 (NaN 묶음은 뺌)."""
    x, c, sid = df[col].astype(float).to_numpy(), df.is_case.to_numpy() == 1, df.set_id.to_numpy()
    ctl = pd.Series(x[~c]).groupby(sid[~c]).mean()
    return pd.Series(x[c] - ctl.reindex(sid[c]).to_numpy()).dropna()


def season_rows(plan_name, s, k, part, df):
    """사례 1~6월 / 7~12월 묶음별 (사례 − 같은 묶음 대조 평균)의 계절 sin·cos 평균과 묶음 수."""
    h1 = np.asarray(cc.from_days(df.case_t.to_numpy()).month <= 6)
    out = []
    for half, m in [("사례 1~6월", h1), ("사례 7~12월", ~h1)]:
        d = df[m]
        out.append({"분할": plan_name, "시드": s, "바깥 구간": k + 2, "부분": part, "반기": half, "묶음 수": int(d.set_id.nunique()),
                    "sin 차이 평균": float(set_diff(d, "e4_doy_sin").mean()), "cos 차이 평균": float(set_diff(d, "e4_doy_cos").mean())})
    return out


def compute(C, log=print):
    m5, _ = cc.load_catalogs(cc.DEV_LIST)
    real = cc.make_cases(m5)
    real = real[real.time < cc.DEV_END].reset_index(drop=True)      # 가짜 사례 장소·규모: 3-5절 (6)과 같음
    g = cc.load_gfz()
    saved = json.loads(fct.CACHE.read_text(encoding="utf-8"))
    saved = {NOW: saved["seeds"], WRONG: saved["WRONG_half_year"]}  # 3-5절 (6) 결과: 지금 분할 / 고치기 전 분할(잘못된 예)
    jsin, jcos = FEATS.index("e4_doy_sin"), FEATS.index("e4_doy_cos")
    full = list(CONFIGS)[0]
    models, feats_rows, seasons, coefs = [], [], [], []
    for s in SEEDS:
        t0 = time.time()
        sets = fct.build_fake_sets(s, real, g)                          # 두 분할이 같은 세트를 씀
        for pname, make_plan in PLANS.items():
            folds = [fct.fold_rows(sets, r) for r in fct.outer_plan(make_plan()).itertuples()]   # 3-5절 (6)과 같은 바깥 4구간
            for k, (tr, te) in enumerate(folds):
                seasons += season_rows(pname, s, k, "학습", tr) + season_rows(pname, s, k, "시험", te)
            te_all = pd.concat([te for _, te in folds], ignore_index=True)
            y = te_all.is_case.astype(int).to_numpy()
            sid = te_all.set_id.to_numpy()
            fold = np.concatenate([np.full(len(te), k) for k, (_, te) in enumerate(folds)])
            h1 = np.asarray(cc.from_days(te_all.case_t.to_numpy()).month <= 6)
            for name, feats in CONFIGS.items():
                ps = []
                for k, (tr, te) in enumerate(folds):
                    mdl = make_logit(C).fit(_X(tr, feats), tr.is_case.astype(int))
                    ps.append(mdl.predict_proba(_X(te, feats))[:, 1])
                    if name == full:
                        b = mdl[-1].coef_[0]
                        coefs.append({"분할": pname, "시드": s, "바깥 구간": k + 2, "sin 계수": float(b[jsin]), "cos 계수": float(b[jcos])})
                p = np.concatenate(ps)
                row = {"분할": pname, "시드": s, "모델": name, "전체 AUC": roc_auc_score(y, p), "묶음 안 AUC": within_set_auc(y, p, sid)}
                for k in range(len(folds)):
                    row[f"바깥 {k + 2}구간"] = roc_auc_score(y[fold == k], p[fold == k])
                row["묶음 안 AUC (사례 1~6월)"] = within_set_auc(y[h1], p[h1], sid[h1])
                row["묶음 안 AUC (사례 7~12월)"] = within_set_auc(y[~h1], p[~h1], sid[~h1])
                models.append(row)
                if name == full:
                    assert abs(row["전체 AUC"] - saved[pname][str(s)]["로지스틱"]) < 1e-9, \
                        f"시드 {s} {pname}: 가짜 사례 시험(3-5절 (6))의 로지스틱 AUC와 다름"
            if pname == NOW:
                Xa = _X(te_all, FEATS)
                for f in FEATS:
                    x = Xa[f].to_numpy()
                    ok = ~np.isnan(x)
                    feats_rows.append({"시드": s, "특성": f, "묶음 안 AUC": within_set_auc(y, x, sid),
                                       "전체 단변량 AUC": roc_auc_score(y[ok], x[ok]) if np.nanstd(x) > 0 else 0.5})
            log(f"  가짜 시드 {s} {pname}: 시험한 묶음 {len(np.unique(sid)):,}개(사례 1~6월 {len(np.unique(sid[h1])):,}개)")
            del folds, te_all
        log(f"  가짜 시드 {s} 끝 ({time.time() - t0:.0f}초)")
        del sets
    return models, feats_rows, seasons, coefs


def check(feats, log1p_cols, C, log=print):
    """노트북: 저장된 결과를 표 네 개(모델·특성·계절 차이·계절 계수)로 돌려준다(계산하지 않음).
    지문이 다르면 멈춘다(NCEP 원본이 없으면 안내만 하고 읽음)."""
    key = _key(feats, log1p_cols, C)
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    if cache.get("key") != key:
        if cache and not any((cc.DATA / "ncep").glob("*.nc")):
            log("안내: NCEP 원본이 없어 다시 계산할 수 없습니다. 저장된 결과를 읽습니다.")
        else:
            raise RuntimeError("가짜 사례 로지스틱 확인 결과가 없거나 지금 입력과 다릅니다 — 먼저 python scripts/fake_logit_check.py 를 실행하세요.")
    return tuple(pd.DataFrame(cache[k]) for k in ("models", "features", "seasons", "coefs"))


if __name__ == "__main__":
    t0 = time.time()
    C = notebook_C()
    print(f"로지스틱 C = {C} (노트북 4-2절에서 고른 설정)", flush=True)
    models, feats_rows, seasons, coefs = compute(C, log=lambda *a: print(*a, flush=True))
    CACHE.write_text(json.dumps({"key": _key(FEATS, LOG1P, C), "models": models, "features": feats_rows, "seasons": seasons,
                                 "coefs": coefs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {CACHE} ({time.time() - t0:.0f}초)", flush=True)
