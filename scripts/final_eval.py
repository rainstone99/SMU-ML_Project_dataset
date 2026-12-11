"""최종 확인 구간 평가 (노트북 5-8절, 04 §3-3의 계획 — 실행 전 고정). 결과가 어떻게 나와도 판정·모델·설정은 바꾸지 않는다.

지진 목록(2026-12-09, 라벨 정의 누수 수정): 학습 자료의 정답(독립 지진)과 대조 자격은 시험 구간이 시작되기 전의 목록,
시험 자료의 정답은 그 평가가 놓인 범위의 목록으로 정한다(cc.eval_plan의 "최종"·"연습" 줄과 같음 — classification_data가 확인).
분류 평가의 사례 구간(2026-12-10, 계절 흔적 누수 수정): 학습은 1974-07-01부터 7월~6월 온전한 해, 시험은 온전한 해(cc.eval_plan).
  - 최종: 2021 이전 목록 세트의 1974-07-01~2020-06-30 사례로 학습 → 전체 목록 세트의 2021~2025년 사례를 평가.
  - 연습: 2015-07-01 전 목록 세트의 1974-07-01~2014-06-30 사례로 학습 → 2021 이전 목록 세트의 2015-07-01~2020-06-30 사례를 평가.
  판정 재확인과 폭풍 전후는 구간을 바꾸지 않고(test), 시험 목록의 독립 지진을 쓴다(최종 = 전체 목록, 연습 = 2021 이전 목록).
  고치기 전 결과는 남겨 두고 고치기 전후 비교에만 쓴다(결론에 쓰지 않음):
  - 1차(라벨 정의 누수를 고치기 전, 2026-12-08): final_eval_run1.pkl·final_eval_practice_run1.pkl·final_eval_inputs_run1.pkl (load_run1)
  - 2차(계절 흔적 누수를 고치기 전, 2026-12-10): final_eval_run2.pkl·final_eval_practice_run2.pkl·final_eval_inputs_run2.pkl (load_run2)

1. 분류 모델: 분류 모델용 세트(앞쪽 대조)로 학습(최종 구간 행 날짜와 겹치는 묶음은 뺌 — 6개월 완충이 있어 실제로는 0행)하고 최종 구간을 예측.
   최종 구간 사례는 NCEP 끝(2026-03-17) 전이어야 한다(2026-12-08, 실행 전 발견한 누수 수정): 그 뒤 사례는 전날 기상 값이 비지만
   앞쪽 대조는 덜 비어, 결측 여부만으로 사례를 구별할 수 있었음(기상 빈칸 사례 13.2% / 대조 8.6%, 결측 여부 AUC 0.523).
   그 안의 온전한 해인 2021~2025년 사례를 평가한다(class_test, 계절 흔적 누수 수정).
   학습·평가 자료 모두 특성별 결측 여부만으로 구한 AUC가 0.5±0.005 안이어야 함(assert).
   신뢰구간: 사례 시각의 달력 분기 단위 부트스트랩.
2. 판정 표 재확인: 같은 모델·같은 표준화 값(개발 구간)·같은 E4 방향 u(개발 구간), 판정용 세트, 폭풍 중 행 제외,
   사례는 NCEP 끝 − 180일(2025-09-18) 이전. p값·BH·새 판정 없이 효과 크기와 95% 구간(행 날짜의 달력 분기별 점수 부호 부트스트랩).
3. 폭풍 전후: 개발 구간과 같은 가짜 폭풍 방법(storm_compare.typhoon·geomagnetic, 구간만 바꿈). 시대별 그룹은 넣지 않음.

실행 방법 (메모리를 아끼려고 계산은 노트북 밖에서 따로 함):
  1. 노트북 5-8절 입력 셀이 입력(모델·설정·특성·표준화 값·E4 방향·검정 목록·폭풍 효과 함수의 코드)을
     data/processed/final_eval_inputs.pkl에 저장한다. 자료는 저장하지 않고 여기서 같은 결과 파일로 다시 만든다.
  2. python scripts/final_eval.py practice — 같은 코드를 개발 구간 안에서 연습(2014-06-30까지 학습, 2015-07-01~2020-06-30을
     가짜 최종 구간). 결과는 final_eval_practice_run3.pkl에 저장하고, 노트북 5-8절의 실행 뒤 누수 점검 셀이 읽기만 한다(판정·모델 선택에 쓰지 않음).
  3. python scripts/final_eval.py final — 최종 확인 구간을 한 번만 계산해 data/processed/final_eval_run3.pkl에 저장(실행 시각·
     실행 전 커밋 번호 포함). 이미 있으면 다시 계산하지 않는다(3차 = 계절 흔적 누수를 고친 뒤의 평가, 노트북 1-6절의 예외).
  4. 노트북 5-8절은 load_final()로 저장된 결과만 읽는다(어느 경우에도 다시 계산하지 않음). 지문은 둘:
     - 계획 지문(plan_key): 특성·우리가 정한 모델 설정·검정 목록·반복 수·자료·구간·표준화 값과 E4 방향 u(유효숫자 8자리).
       다르면 멈춘다(저장된 결과가 지금 계획의 결과가 아님).
     - 코드 지문(code_key): 코드 파일 바이트. 이것만 다르면(주석 수정, 채점 환경 줄바꿈 등) 안내만 출력하고 저장된 결과를 읽는다.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ.setdefault(_v, "2")              # 동시에 쓰는 코어 2개 (모델 설정은 그대로)

import gc
import hashlib
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis as an  # noqa: E402
import casecross as cc  # noqa: E402
import storm_compare as scm  # noqa: E402

CACHE = cc.OUT / "final_eval_run3.pkl"
INPUTS = cc.OUT / "final_eval_inputs.pkl"
PRACTICE_CACHE = cc.OUT / "final_eval_practice_run3.pkl"   # 연습 결과(노트북 5-8절 실행 뒤 누수 점검 셀이 읽기만 함)
RUN1 = {"final": cc.OUT / "final_eval_run1.pkl", "practice": cc.OUT / "final_eval_practice_run1.pkl",
        "inputs": cc.OUT / "final_eval_inputs_run1.pkl"}      # 라벨 정의 누수를 고치기 전(1차) — 비교에만
RUN2 = {"final": cc.OUT / "final_eval_run2.pkl", "practice": cc.OUT / "final_eval_practice_run2.pkl",
        "inputs": cc.OUT / "final_eval_inputs_run2.pkl"}      # 계절 흔적 누수를 고치기 전(2차, 직전) — 비교에만
NCEP_END = "2026-03-17"
assert pd.Timestamp(NCEP_END, tz="UTC") == cc.NCEP_END
MISSING_TOL = 0.005
# plan = cc.eval_plan()의 kind. train_list·test_list = 학습·시험 자료의 정답과 대조 자격을 정한 지진 목록
# 분류 모델: 학습 사례 [train_start, train_end], 평가 사례 class_test (모두 온전한 해, 양 끝 포함)
# 판정 재확인·폭풍 전후: test 구간 (판정 재확인은 그 안에서 NCEP 끝 − 180일 이전 사례)
REAL = {"name": "최종 확인 구간", "plan": "최종", "train_list": cc.DEV_LIST, "train_start": "1974-07-01", "train_end": "2020-06-30",
        "test_list": cc.FULL_LIST, "class_test": ("2021-01-01", "2025-12-31"), "test": ("2021-01-01", "2026-11-24")}
# 연습 평가는 2015-07-01부터: NCEP 강수의 빈 구간(2014-01-01~2014-10-18)에 대조(16~180일 전)가 걸리는 2015년 초 사례를 빼려고
# (2015-01-01부터면 결측 여부 AUC 0.4948로 결측 점검 assert가 실패함 — assert는 그대로 둠)
PRACTICE = {"name": "연습 (개발 구간 안)", "plan": "연습", "train_list": "2015-07-01", "train_start": "1974-07-01", "train_end": "2014-06-30",
            "test_list": cc.DEV_LIST, "class_test": ("2015-07-01", "2020-06-30"), "test": ("2015-07-01", "2020-06-30")}


def _d(s):
    return cc.to_days([pd.Timestamp(s, tz="UTC")])[0]


def quarter(t_days):
    """1970-01-01부터의 일수 → 달력 분기 번호(연도 × 4 + 분기)."""
    ts = pd.Timestamp("1970-01-01") + pd.to_timedelta(np.floor(np.asarray(t_days, float)), unit="D")
    return (ts.year * 4 + (ts.month - 1) // 3).to_numpy()


def missing_auc(df, feats):
    """특성별 결측 여부(값·예측은 쓰지 않음)만으로 사례와 대조를 구별한 AUC. 이진 점수의 AUC = 0.5 + (사례 결측률 − 대조 결측률) / 2."""
    y = df.is_case.to_numpy() == 1
    out = {}
    for c in feats:
        m = df[c].isna().to_numpy()
        out[c] = 0.5 + (m[y].mean() - m[~y].mean()) / 2
    return out


def check_missing(df, feats, label):
    """결측 여부만으로 구한 AUC가 모든 특성에서 0.5±0.005 안인지. 반환: (통과 여부, 가장 먼 특성과 값)."""
    a = missing_auc(df, feats)
    worst = max(a, key=lambda c: abs(a[c] - 0.5))
    return abs(a[worst] - 0.5) <= MISSING_TOL, (label, worst, round(a[worst], 4))


# ───────────────────────── 1. 분류 모델 ─────────────────────────
def classification_data(ml, first_diff, spec):
    """학습: 학습 목록(train_list) 세트에서 사례 시각이 train_start~train_end, 평가: 시험 목록(test_list) 세트에서 사례 시각이
    class_test 구간 안이고 NCEP 끝까지. 학습은 평가 행 날짜와 겹치는 묶음을 뺌(안전장치). 고른 행이 평가 계획(cc.eval_plan)의
    같은 줄과 같은지 확인."""
    ct = ml.case_t.to_numpy()
    tr = cc.world_rows(ml, spec["train_list"], first_diff) & (ct >= _d(spec["train_start"])) & (ct < _d(spec["train_end"]) + 1)
    hi = min(_d(spec["class_test"][1]), _d(NCEP_END)) + 1
    te = cc.world_rows(ml, spec["test_list"], first_diff) & (ct >= _d(spec["class_test"][0])) & (ct < hi)
    plan = cc.eval_plan()
    (ptr, pte), = cc.eval_splits(ml, first_diff, plan[plan.kind == spec["plan"]], purge=False)
    assert np.array_equal(np.flatnonzero(tr), ptr) and np.array_equal(np.flatnonzero(te), pte), "평가 계획(cc.eval_plan)과 학습·평가 행이 다름"
    train, test = ml[tr], ml[te]
    keep = cc.purge_for_final(train, test)
    return train[keep].reset_index(drop=True), test.reset_index(drop=True), int((~keep).sum())


def classify(train, test, models, log1p_cols, n_boot, seed=cc.SEED):
    """models: {이름: (특성, 학습 전 모델)}. 반환: 지표 표, 분기 부트스트랩 표, 예측."""
    def X(df, feats):
        x = df[feats].astype(float).copy()
        lc = [c for c in feats if c in log1p_cols]
        x[lc] = np.log1p(x[lc])
        return x
    ytr, yte = train.is_case.astype(int), test.is_case.astype(int)
    preds = {}
    for name, (feats, model) in models.items():
        preds[name] = model.fit(X(train, feats), ytr).predict_proba(X(test, feats))[:, 1]
    q = quarter(test.case_t)
    boot = cc.year_bootstrap(yte, preds, q, n_boot=n_boot, seed=seed)
    rows = []
    for name, p in preds.items():
        auc, ll, ap = cc.weighted_metrics(yte, p)
        b = boot[boot.모델 == name]
        rows.append({"모델": name, "AUC": auc, "AUC 하한": b.AUC.quantile(0.025), "AUC 상한": b.AUC.quantile(0.975),
                     "로그 손실": ll, "로그 손실 하한": b["로그 손실"].quantile(0.025), "로그 손실 상한": b["로그 손실"].quantile(0.975),
                     "PR-AUC": ap, "기준선 PR-AUC": float(yte.mean())})
    return pd.DataFrame(rows), boot, preds


# ───────────────────────── 2. 판정 표 재확인 ─────────────────────────
def judgment_data(rows, spec):
    """판정용 세트의 시험 목록(test_list) 행에서 사례 시각이 test 구간 안이고 NCEP 끝 − 180일 이전인 묶음(대조 5개 묶음), 폭풍 중 행 제외."""
    hi = min(_d(spec["test"][1]) + 1, _d(NCEP_END) - 180)
    d = cc.complete_sets(rows[(rows.list_end == spec["test_list"]) & (rows.case_t >= _d(spec["test"][0])) & (rows.case_t < hi)])
    return d[~((d.etc_during == 1) | (d.tc_during == 1))].reset_index(drop=True)


def recheck(data_by_model, tests, scale, log1p, u, n_boot, seed=cc.SEED):
    """tests: [(검정, 모델, 열들)], data_by_model: {모델: (자료, 특성)}. 열 하나는 exp(β), sin·cos 두 열은 exp(β·u)(u = 개발 구간 방향)."""
    out = []
    for name, model, cols in tests:
        df, feats = data_by_model[model]
        d, X = an.clogit_design(df, feats, log1p=log1p, scale=scale)
        D = an.CLogitData(X, d.set_id.to_numpy(), d.is_case.to_numpy(), d.case_year.to_numpy(), quarter(d.t))
        beta = an.clogit_fit(D)[0]
        z = np.array([feats.index(c) for c in cols])
        bs = an.score_bootstrap(D, beta, z, n_boot, seed)
        if len(z) == 1:
            est, dist = np.exp(beta[z[0]]), np.exp(bs[:, 0])
        else:
            uu = np.asarray(u[name], float)
            est, dist = np.exp(beta[z] @ uu), np.exp(bs @ uu)
        lo, hi = np.quantile(dist, [0.025, 0.975])
        out.append({"검정": name, "모델": model, "효과 크기": float(est), "하한": float(lo), "상한": float(hi),
                    "묶음": int(d.set_id.nunique()), "행": len(d), "결측으로 빠진 행": int(len(df) - len(d)), "분기 수": len(D.ry_values)})
    return pd.DataFrame(out)


# ───────────────────────── 3. 폭풍 전후 ─────────────────────────
def storms(spec, storm_effect, n_fake, seed=cc.SEED):
    """폭풍 전후: 독립 지진은 시험 목록(test_list)으로 정함."""
    res = {"태풍": scm.typhoon(period=spec["test"], n_fake=n_fake, seed=seed, eras={}, list_end=spec["test_list"])}
    res.update(scm.geomagnetic(period=spec["test"], n_fake=n_fake, seed=seed, eras={}, list_end=spec["test_list"]))
    rows = []
    for name, r in res.items():
        for g, gr in r["groups"].items():
            fr = np.asarray(gr["fake_ratio"], float)
            ok = np.isfinite(fr) & (fr > 0)                       # 작은 그룹에서 전 또는 후가 0인 가짜는 로그 비율을 못 구해 뺌
            if np.isfinite(gr["ratio"]) and gr["ratio"] > 0 and ok.sum() >= 100:
                est, lo, hi, p = storm_effect(gr["ratio"], fr[ok])
            else:
                est, lo, hi, p = (np.nan,) * 4
            rows.append({"폭풍": name, "그룹": g, "전": int(gr["before"]), "후": int(gr["after"]), "실제 비율": gr["ratio"],
                         "가짜 비율 중앙값": float(np.median(fr[ok])) if ok.any() else np.nan, "효과 크기": est, "하한": lo, "상한": hi,
                         "p (참고)": p, "쓴 가짜 수": int(ok.sum()), "폭풍 수": r["n_storms"]})
    return pd.DataFrame(rows), res


# ───────────────────────── 실행 ─────────────────────────
def evaluate(spec, inp, log=print):
    """inp: 노트북 5-8절이 만든 입력(모델·특성·표준화 값·E4 방향·검정 목록·자료). 반환: 결과 dict."""
    t0 = time.time()
    out = {"spec": spec}
    # 1. 분류 모델
    train, test, n_purged = classification_data(inp["ml"], inp["first_diff"], spec)
    checks = [check_missing(train, inp["ml_feats"], "학습"), check_missing(test, inp["ml_feats"], "평가")]
    assert all(ok for ok, _ in checks), f"결측 여부만으로 사례를 구별할 수 있음(누수): {[c for ok, c in checks if not ok]}"
    out["missing_check"] = [c for _, c in checks]
    out["n"] = {"학습 사례": int(train.is_case.sum()), "학습 행": len(train), "겹쳐서 뺀 학습 행": n_purged,
                "평가 사례": int(test.is_case.sum()), "평가 행": len(test),
                "평가 사례 기간": (str(cc.from_days([test.case_t.min()])[0].date()), str(cc.from_days([test.case_t.max()])[0].date()))}
    out["classification"], out["class_boot"], _ = classify(train, test, inp["models"], inp["log1p_ml"], inp["n_boot"])
    log(f"  분류 모델 {time.time() - t0:.0f}초")
    # 2. 판정 표 재확인
    data_by_model = {m: (judgment_data(inp["judge_rows"][src], spec), feats) for m, (src, feats) in inp["judge_models"].items()}
    for m, (df, feats) in data_by_model.items():
        assert not df[[f for f in feats if f not in inp["nan_ok"]]].isna().any().any(), f"{m}: 판정 재확인 자료에 결측(자료 범위 밖 값)이 있음"
    out["recheck"] = recheck(data_by_model, inp["judge_tests"], inp["scale"], inp["log1p_j"], inp["u"], inp["n_boot"])
    out["judge_cases"] = {m: int(df.is_case.sum()) for m, (df, _) in data_by_model.items()}
    out["scale_used"], out["u_used"] = dict(inp["scale"]), {k: list(map(float, v)) for k, v in inp["u"].items()}
    log(f"  판정 표 재확인 {time.time() - t0:.0f}초")
    # 3. 폭풍 전후
    out["storms"], raw = storms(spec, storm_effect_of(inp), inp["n_fake"])
    out["storm_profiles"] = {k: {"profile_obs": v["profile_obs"], "profile_fake": v["profile_fake"]} for k, v in raw.items()}
    log(f"  폭풍 전후 {time.time() - t0:.0f}초")
    return out


def storm_effect_of(inp):
    """노트북 5-2절에 고정한 storm_effect 함수를 저장된 코드 그대로 다시 만든다."""
    ns = {"np": np}
    exec(inp["storm_effect_src"], ns)
    return ns["storm_effect"]


def _data_sig(df):
    """자료 지문: 묶음·사례 표시·행 시각(초 단위로 반올림 — 컴퓨터에 따른 소수점 끝자리 차이는 무시)."""
    key = pd.DataFrame({"set_id": df.set_id.to_numpy(), "is_case": df.is_case.to_numpy(),
                        "t_sec": np.round(df.t.to_numpy(float) * 86400).astype(np.int64)})
    return int(pd.util.hash_pandas_object(key, index=False).sum() % (2 ** 61))


def _g8(v):
    """유효숫자 8자리 (컴퓨터에 따른 소수점 끝자리 차이는 지문에 넣지 않음)."""
    return f"{float(v):.8g}"


def _our_settings(est):
    """우리가 정한 모델 설정: 기본값과 다른 파라미터만(실수는 유효숫자 8자리). Pipeline은 단계별로."""
    import inspect
    sig = inspect.signature(type(est).__init__).parameters
    out = []
    for k, v in sorted(est.get_params(deep=False).items()):
        if k == "steps":
            out.append((k, [(n, type(st).__name__, _our_settings(st)) for n, st in v]))
            continue
        d = sig[k].default if k in sig else inspect.Parameter.empty
        if repr(v) != repr(d):
            out.append((k, _g8(v) if isinstance(v, float) else repr(v)))
    return out


def plan_key(inp, spec=REAL):
    """계획 지문: 특성·우리가 정한 모델 설정·검정 목록·반복 수·자료·구간·표준화 값과 E4 방향 u(유효숫자 8자리).
    이것이 다르면 저장된 결과는 지금 계획의 결과가 아니므로 멈춘다."""
    models = {k: (list(f), type(m).__name__, _our_settings(m)) for k, (f, m) in inp["models"].items()}
    body = repr((list(inp["ml_feats"]), models, sorted(inp["log1p_ml"]),
                 sorted((k, _g8(v)) for k, v in inp["scale"].items()),
                 sorted((k, tuple(_g8(x) for x in v)) for k, v in inp["u"].items()),
                 [(a, b, list(c)) for a, b, c in inp["judge_tests"]], {k: (s_, list(f)) for k, (s_, f) in inp["judge_models"].items()},
                 sorted(inp["log1p_j"]), sorted(inp["nan_ok"]), inp["n_boot"], inp["n_fake"], spec, NCEP_END, MISSING_TOL,
                 _data_sig(inp["ml"]), sorted(inp["first_diff"].items()),
                 {k: _data_sig(v) for k, v in sorted(inp["judge_rows"].items())}))
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def code_key(inp):
    """코드 지문: 이 파일·analysis·storm_compare의 바이트와 폭풍 효과 함수 코드. 주석만 고쳐도 바뀐다."""
    files = [Path(__file__), Path(an.__file__), Path(scm.__file__)]
    return hashlib.sha256(b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in files)
                          + inp["storm_effect_src"].encode()).hexdigest()[:16]


CODE_CHANGED = ("안내: 저장할 때와 코드 파일(주석·정리 등)이 다릅니다. 계획 지문(특성·설정·검정·반복 수·자료·구간·표준화 값)은 같으므로 "
                "저장된 결과를 그대로 읽습니다 — 다시 계산하지 않습니다.")


def load_result(path, inp, spec, log=print):
    """저장된 결과 읽기(계산하지 않음). 없으면 None. 계획 지문이 다르면 멈추고, 코드 지문만 다르면 안내만 하고 읽는다."""
    if not path.exists():
        return None
    res = pickle.loads(path.read_bytes())
    if res["plan_key"] != plan_key(inp, spec):
        raise RuntimeError("저장된 결과와 지금 계획(특성·설정·검정·반복 수·자료·구간·표준화 값)이 다릅니다. "
                           "최종 구간은 한 번만 평가하므로 다시 계산하지 않고 멈춥니다.")
    if res["code_key"] != code_key(inp):
        log(CODE_CHANGED)
    return res


SAVED = ("ml_feats", "models", "log1p_ml", "judge_models", "judge_tests", "nan_ok", "scale", "log1p_j", "u", "n_boot", "n_fake",
         "storm_effect_src")


def build_data():
    """노트북 3-4절과 같은 자료: 분류 모델용은 대조 5개 묶음(2021 이전 목록의 개발 구간 + 전체 목록의 최종 구간 + 기준일별 학습 행),
    판정용은 결과 파일 그대로."""
    cc_main, cc_tod, cc_ml = cc.load_or_build()
    ml, first_diff = cc.ml_pool(cc_ml, with_test=True)
    return {"ml": ml, "first_diff": first_diff, "judge_rows": {"main": cc_main, "tod": cc_tod}}


def save_inputs(inp):
    """노트북 5-8절: 입력을 저장하고 지문을 돌려준다(자료는 저장하지 않음)."""
    key = plan_key(inp)
    INPUTS.write_bytes(pickle.dumps({k: inp[k] for k in SAVED} | {"plan_key": key, "code_key": code_key(inp)}))
    return key


def load_inputs():
    """스크립트: 저장된 입력 + 같은 결과 파일로 다시 만든 자료. 지문이 노트북에서 저장한 것과 같은지 확인."""
    if not INPUTS.exists():
        raise FileNotFoundError("final_eval_inputs.pkl이 없습니다. 노트북을 5-8절 입력 셀까지 먼저 실행하세요.")
    saved = pickle.loads(INPUTS.read_bytes())
    inp = {k: saved[k] for k in SAVED} | build_data()
    assert plan_key(inp) == saved["plan_key"], "다시 만든 자료가 노트북에서 저장한 입력과 다릅니다"
    if code_key(inp) != saved["code_key"]:
        print("안내: 노트북이 입력을 저장한 뒤 코드 파일이 바뀌었습니다. 지금 코드로 계산합니다.")
    return inp


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=cc.ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"(git 확인 실패: {e})"


def _peak_gb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 1e9
    except Exception:  # noqa: BLE001
        return float("nan")


def load_final(inp, log=print):
    """노트북 5-8절: 저장된 최종 평가 결과(3차)만 읽는다(계산하지 않음). 없으면 None."""
    return load_result(CACHE, inp, REAL, log)


def load_run1():
    """라벨 정의 누수를 고치기 전의 1차 결과(최종·연습)와 그 입력 — 고치기 전후 비교에만 쓰고 결론에 쓰지 않음.
    1차 자료는 지금 결과 파일과 달라 계획 지문을 다시 계산할 수 없으므로, 저장된 최종 결과와 저장된 입력의 계획 지문이 같은지만 확인."""
    inp, fin, prac = (pickle.loads(RUN1[k].read_bytes()) for k in ("inputs", "final", "practice"))
    assert fin["plan_key"] == inp["plan_key"], "1차 최종 결과와 1차 입력의 계획 지문이 다름"
    return fin, prac, inp


def load_run2():
    """계절 흔적 누수를 고치기 전의 2차 결과(최종·연습)와 그 입력 — 고치기 전후 비교에만 쓰고 결론에 쓰지 않음.
    2차는 분류 평가 구간이 지금과 달라 계획 지문을 다시 계산할 수 없으므로, 저장된 최종 결과와 저장된 입력의 계획 지문이 같은지만 확인."""
    inp, fin, prac = (pickle.loads(RUN2[k].read_bytes()) for k in ("inputs", "final", "practice"))
    assert fin["plan_key"] == inp["plan_key"], "2차 최종 결과와 2차 입력의 계획 지문이 다름"
    return fin, prac, inp


def _store(path, res, inp, spec, started):
    commit, dirty = _git("rev-parse", "HEAD"), _git("status", "--porcelain", "--untracked-files=no")
    res |= {"plan_key": plan_key(inp, spec), "code_key": code_key(inp), "commit": commit, "dirty_tracked_files": dirty,
            "started": str(started), "finished": str(pd.Timestamp.now(tz="Asia/Seoul"))}
    path.write_bytes(pickle.dumps(res))
    return res


def run_final(inp, log=print):
    """최종 확인 구간 평가: 저장된 결과가 있으면 읽기만 함(다시 평가하지 않음). 없을 때 한 번만 계산해 저장."""
    res = load_final(inp, log)
    if res is not None:
        log("이미 저장된 최종 평가가 있습니다 — 다시 계산하지 않습니다.")
        return res
    started = pd.Timestamp.now(tz="Asia/Seoul")
    commit, dirty = _git("rev-parse", "HEAD"), _git("status", "--porcelain", "--untracked-files=no")
    log(f"최종 확인 구간 평가 시작 {started:%Y-%m-%d %H:%M:%S %Z}, 커밋 {commit[:7]}" + (f", 커밋 안 된 변경: {dirty}" if dirty else ""))
    return _store(CACHE, evaluate(REAL, inp, log), inp, REAL, started)


def run_practice(inp, log=print):
    """같은 코드를 개발 구간 안에서 연습. 결과는 final_eval_practice_run3.pkl에 저장(노트북 5-8절 실행 뒤 누수 점검 셀이 읽기만 함)."""
    started = pd.Timestamp.now(tz="Asia/Seoul")
    return _store(PRACTICE_CACHE, evaluate(PRACTICE, inp, log), inp, PRACTICE, started)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    assert mode in ("practice", "final"), "사용법: python scripts/final_eval.py practice|final"
    t0 = time.time()
    inp = load_inputs()
    gc.collect()
    if mode == "practice":
        r = run_practice(inp)
        print("연습 자료:", r["n"]); print("결측 여부 AUC:", r["missing_check"]); print("판정 재확인 사례:", r["judge_cases"])
        print(r["classification"].to_string()); print(r["recheck"].to_string()); print(r["storms"].to_string())
    else:
        r = run_final(inp)
        print(f"저장: {CACHE.name}, 실행 {r['started'][:19]}, 커밋 {r['commit'][:7]}")
    print(f"끝 {time.time() - t0:.0f}초, 최대 메모리 {_peak_gb():.1f}GB")
