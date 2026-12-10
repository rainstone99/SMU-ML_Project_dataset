"""누수를 보여 주기 위한 잘못된 예 — 결론에 쓰지 않음 (노트북 5-7절 (3) 설계 실수 비교, 04 §5-5 ④).

판정용 세트(cc_main)를 만드는 설계에서 하나씩 틀린 설계 두 가지를 개발 구간(1974-01-01~2020-06-30 사례)으로 만들고,
(지진 목록은 개발 구간 판정과 같은 2021 이전 목록 — 2026-12-09 라벨 정의 누수 수정)
판정 주 모델(조건부 로지스틱 13개 특성)을 올바른 설계와 같은 방법·같은 표준화 값으로 적합해 판정 표가 어떻게 바뀌는지 본다.
행 단위 무작위 분할(세 번째 실수)은 분류 모델의 문제라 노트북에서 직접 계산한다.

A. 여진 미제거 (wrong_aftershocks): 디클러스터링을 하지 않고 M5.0 이상 지진을 모두 사례로 씀(본진·여진·전진).
   대조 = 같은 진앙의 ±16~180일(±15일 제외) 같은 시·분 후보 중 무작위 5개. 군집이 없으므로 대조 자격 규칙도 없음.
   V1은 모든 행에서 그 시점 이전 지진을 모두 셈(여진이라는 구분이 없으므로).
B. 장소 미고정 (wrong_location): 사례와 대조 시각은 판정용 세트 그대로 두고, 대조의 장소를 다른 개발 구간 사례의 진앙
   (무작위 하나)으로 바꿈. 특성은 행마다 그 행의 장소에서 계산(V1 규칙은 판정용 세트와 같음 — 사례 여진 제외).

두 설계 모두 폭풍 중 제외는 온대 저기압(etc_during)만 적용한다(태풍 중 행은 개발 구간의 0.7%라 계산을 줄이려고 뺌).
결과는 data/processed/wrong_designs.pkl에 캐시. 지문 = casecross 결과 지문 + 이 파일 + analysis.py + 설정.
NCEP 원본이 없으면 다시 계산할 수 없으므로 캐시를 그대로 읽는다(채점 환경).

계산은 메모리를 아끼려고 노트북 밖에서 한다: python scripts/wrong_designs.py
  (노트북 5-2·5-3절과 같은 입력을 notebook_inputs()가 다시 만든다. 노트북은 run(compute=False)로 결과만 읽고,
   지문이 다르면 — 즉 입력이 노트북과 하나라도 다르면 — 멈춘다.)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ.setdefault(_v, "2")              # 동시에 쓰는 코어 2개

import gc
import hashlib
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis as an  # noqa: E402
import casecross as cc  # noqa: E402

CACHE = cc.OUT / "wrong_designs.pkl"
ERA_CODES = ["1974-1989", "1990-2009", "2010-2020H1"]
META = ["set_id", "case_id", "t", "latitude", "longitude", "depth", "mag", "magType"]


def _finish(rows, cases):
    """sample_controls와 같은 형식으로 사례 정보를 붙이고 정렬."""
    rows = rows.merge(cases[META].rename(columns={"t": "case_t"}), on="set_id")
    rows["time"] = cc.from_days(rows.t)
    return rows.sort_values(["set_id", "t"], ignore_index=True)


def wrong_aftershocks(m5, eq, g, rng, log=print):
    """A. 여진 미제거: 개발 구간의 M5.0 이상 지진 모두가 사례, 대조 자격 규칙 없음."""
    c = m5[(m5.time >= cc.CASE_START) & (m5.time < cc.DEV_END)].sort_values("time", ignore_index=True)
    n_main = int(c.is_mainshock.sum())
    # add_v1은 사례 번호로 군집을 찾으므로(여진 제외 계산용 — 여기서는 끔) 모든 지진이 가진 cluster_id를 넣음
    cases = c.assign(case_id=c.cluster_id).drop(columns=["id", "cluster_id", "is_mainshock"])
    cases.insert(0, "set_id", np.arange(len(cases)))
    offsets = np.r_[np.arange(-cc.WIN_DAYS, -cc.EXCL_DAYS), np.arange(cc.EXCL_DAYS + 1, cc.WIN_DAYS + 1)].astype(float)
    tc = cases.t.to_numpy()
    pick = np.sort(np.stack([rng.choice(offsets, cc.N_CTRL, replace=False) for _ in range(len(cases))]), axis=1)
    rows = pd.DataFrame({"set_id": np.repeat(cases.set_id.to_numpy(), cc.N_CTRL + 1),
                         "is_case": np.tile(np.r_[1, [0] * cc.N_CTRL], len(cases)).astype(np.int8),
                         "t": np.c_[tc, tc[:, None] + pick].ravel()})
    rows = _finish(rows, cases)
    cc.add_v1(rows, cases, eq, exclude_case_aftershocks=False)
    cc.add_gfz(rows, g)
    cc.add_ncep([rows], cases)
    cc.add_e4_meta(rows)
    log(f"  A 여진 미제거: 사례 {len(cases):,}건(본진 {n_main:,}, 여진·전진 {len(cases) - n_main:,}), 행 {len(rows):,}")
    return rows, {"사례": len(cases), "본진": n_main}


def wrong_location(main_dev, eq, g, rng, log=print):
    """B. 장소 미고정: 판정용 세트 개발 구간의 사례·대조 시각은 그대로, 대조 장소만 다른 사례의 진앙으로."""
    rows = main_dev[["set_id", "is_case", "t", "case_t", "case_id", "latitude", "longitude", "depth", "mag", "magType"]].copy()
    rows = rows.sort_values(["set_id", "t"], ignore_index=True)
    sets = rows.drop_duplicates("set_id")[["set_id", "latitude", "longitude"]].reset_index(drop=True)
    ctrl = rows.is_case.to_numpy() == 0
    k = rng.integers(0, len(sets) - 1, ctrl.sum())
    own = np.searchsorted(sets.set_id.to_numpy(), rows.set_id.to_numpy()[ctrl])
    k = k + (k >= own)                                                     # 자기 묶음은 고르지 않음
    rows.loc[ctrl, "latitude"] = sets.latitude.to_numpy()[k]
    rows.loc[ctrl, "longitude"] = sets.longitude.to_numpy()[k]
    # 행마다 장소가 다르므로 행 하나를 묶음 하나로 보고 특성을 계산한 뒤 묶음 번호를 되돌림
    orig = rows.set_id.to_numpy().copy()
    rows["set_id"] = np.arange(len(rows))
    pseudo = rows[["set_id", "case_id", "case_t", "latitude", "longitude", "mag"]].rename(columns={"case_t": "t"})
    cc.add_v1(rows, pseudo, eq, exclude_case_aftershocks=True)            # 판정용 세트와 같은 규칙(사례의 여진은 세지 않음)
    cc.add_gfz(rows, g)
    cc.add_ncep([rows], pseudo)
    rows["time"] = cc.from_days(rows.t)
    cc.add_e4_meta(rows)
    rows["set_id"] = orig
    dist = cc.haversine_km(main_dev.sort_values(["set_id", "t"]).latitude.to_numpy()[ctrl],
                           main_dev.sort_values(["set_id", "t"]).longitude.to_numpy()[ctrl],
                           rows.latitude.to_numpy()[ctrl], rows.longitude.to_numpy()[ctrl])
    log(f"  B 장소 미고정: 묶음 {len(sets):,}개, 행 {len(rows):,}, 사례-대조 거리 중앙값 {np.median(dist):,.0f}km")
    # "묶음"은 fit_design이 적는 폭풍 중 제외 뒤의 수 — 여기 수는 다른 이름으로 둬서 덮어쓰지 않음
    return rows, {"폭풍 중 제외 전 묶음": len(sets), "거리 중앙값(km)": float(np.median(dist))}


def fit_design(rows, feats, tests, log1p, scale, n_flip, n_boot):
    """판정 주 모델을 그 설계의 개발 구간 자료로 적합: 효과 크기·95% 구간·p(행 날짜의 달력 연도별 점수)와 시대별 효과."""
    df = cc.complete_sets(rows[rows.split == "dev"])        # 올바른 설계(5-3절)와 같은 순서: 대조 5개 묶음 → 폭풍 중 행만 뺌
    df = df[~(df.etc_during == 1)]

    def data(d):
        d, X = an.clogit_design(d, feats, log1p=log1p, scale=scale)
        return d, an.CLogitData(X, d.set_id.to_numpy(), d.is_case.to_numpy(), d.case_year.to_numpy(), an.row_year_of(d.t))

    d, D = data(df)
    res, beta = an.effect_tests(D, feats, tests, n_flip, n_boot)
    eras = []
    for name, cols in tests:
        z = [feats.index(c) for c in cols]
        effs = []
        for era in ERA_CODES:
            _, De = data(df[df.era == era])
            effs.append(an.clogit_fit(De)[0][z])
        if len(z) == 2:                                                    # E4: 전체 최고 방향으로 본 시대별 효과
            u = beta[z] / np.hypot(*beta[z])
            eras.append([float(np.exp(np.dot(b, u))) for b in effs])
        else:
            eras.append([float(np.exp(b[0])) for b in effs])
    res["시대별"] = eras
    v1 = df.groupby("is_case").v1_n30d_100km.mean()
    return {"tests": res, "묶음": d.set_id.nunique(), "행": len(d),
            "V1 평균 (사례/대조)": (float(v1.loc[1]), float(v1.loc[0]))}


def run(feats, tests, log1p, scale, n_flip=9999, n_boot=1000, compute=False, rerun=False, log=print):
    """compute=False(노트북): 저장된 결과만 읽음. 지문이 다르면 멈춤. compute=True(이 스크립트): 없거나 다르면 계산."""
    files = [Path(__file__), Path(an.__file__)]
    key = hashlib.sha256(b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in files)
                         + repr((cc._sig_of(cc.OUT / "cc_main.parquet"), feats, tests, sorted(log1p), sorted(scale.items()),
                                 n_flip, n_boot, cc.SEED)).encode()).hexdigest()[:16]
    cache = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else {}
    if not any((cc.DATA / "ncep").glob("*.nc")):
        if not cache:
            raise FileNotFoundError("wrong_designs.pkl이 없고 NCEP 원본도 없어 계산할 수 없습니다.")
        if cache.get("key") != key:
            log("안내: NCEP 원본이 없어 설계 실수 비교를 다시 계산할 수 없습니다. 저장된 결과를 읽습니다.")
        return cache
    if not rerun and cache.get("key") == key:
        return cache
    if not compute:
        raise RuntimeError("설계 실수 비교 결과가 없거나 지금 입력과 다릅니다. 메모리를 아끼려고 노트북에서는 계산하지 않습니다 — "
                           "먼저 터미널에서 python scripts/wrong_designs.py 를 실행하세요.")
    t0 = time.time()
    m5, eq = cc.load_catalogs(cc.DEV_LIST)                              # 개발 구간 판정과 같은 목록
    g = cc.load_gfz()
    main = pd.read_parquet(cc.OUT / "cc_main.parquet")
    main_dev = cc.complete_sets(main[(main.list_end == cc.DEV_LIST) & (main.split == "dev")])
    out = {"key": key}
    rows_a, info_a = wrong_aftershocks(m5, eq, g, np.random.default_rng(cc.SEED), log)
    out["여진 미제거"] = {**fit_design(rows_a, feats, tests, log1p, scale, n_flip, n_boot), **info_a}
    log(f"  A 적합 끝 {time.time() - t0:.0f}초")
    del rows_a
    gc.collect()
    rows_b, info_b = wrong_location(main_dev, eq, g, np.random.default_rng(cc.SEED), log)
    out["장소 미고정"] = {**fit_design(rows_b, feats, tests, log1p, scale, n_flip, n_boot), **info_b}
    log(f"  B 적합 끝 {time.time() - t0:.0f}초")
    del rows_b
    gc.collect()
    CACHE.write_bytes(pickle.dumps(out))
    return out


def notebook_inputs():
    """노트북과 같은 입력: 판정 주 모델 특성(5-2절), 검정 12개(판정 표의 주 모델 검정), log(1+x) 열, 표준화 값(5-2절 SCALE),
    반복 수. 여기서 하나라도 다르면 지문이 달라져 노트북이 결과를 읽지 않고 멈춘다."""
    cc_main, _, _ = cc.load_or_build()
    dev = cc.complete_sets(cc_main[(cc_main.list_end == cc.DEV_LIST) & (cc_main.split == "dev")])
    dev_j = dev[~((dev.etc_during == 1) | (dev.tc_during == 1))]
    main_feats = ["v1_n30d_100km", "e1_slp_anom30", "e1_slp_change1", "e1_precip_day", "e1_precip_prior7", "e1_etc_prior30",
                  "e2_kp_max_prior24h", "e2_storm5_prior30", "e2_storm7_prior30", "e3_f107_dev27", "e3_sn_dev27", "e4_doy_sin", "e4_doy_cos"]
    tc_feats, tod_feats = main_feats + ["e1_tc_prior30"], main_feats + ["e4_lst_sin", "e4_lst_cos"]
    neg = ["e1_etc_post30", "e2_storm5_post30", "e2_storm7_post30"], ["e1_tc_post30"]
    appendix = ["v1_n1d_100km", "v1_n7d_100km", "v1_n1d_300km", "v1_n7d_300km", "v1_n30d_300km", "v1_days_since_m6",
                "e1_slp_hpa", "e1_precip_prior2", "e2_kp_3h", "e2_ap_day", "e3_f107", "e3_sn"]
    tc_appx = ["e1_tc_prior30_min_km", "e1_tc_prior30_max_kt"]
    ref_d1 = ["e1_slp_anom30_d1", "e1_slp_change1_d1", "e1_precip_d1", "e2_kp_max_d1", "e3_f107_dev27_d1", "e3_sn_dev27_d1"]
    binary = {"e1_etc_prior30", "e1_tc_prior30", "e2_storm5_prior30", "e2_storm7_prior30",
              "e1_etc_post30", "e1_tc_post30", "e2_storm5_post30", "e2_storm7_post30"}
    raw = {"e4_doy_sin", "e4_doy_cos", "e4_lst_sin", "e4_lst_cos"}
    log1p = [c for c in cc_main.columns if c.startswith("v1_n") and c != "v1_n_case_aftershocks_excluded"]
    all_j = list(dict.fromkeys(tod_feats + tc_feats + neg[0] + neg[1] + appendix + tc_appx + ref_d1))
    cont = [c for c in all_j if c not in binary | raw]
    tmp = dev_j[cont].astype(float)
    tmp[[c for c in cont if c in log1p]] = np.log1p(tmp[[c for c in cont if c in log1p]])
    scale = tmp.std().to_dict()
    tests = [(c, [c]) for c in main_feats[:11]] + [("e4_doy", ["e4_doy_sin", "e4_doy_cos"])]
    return main_feats, tests, set(log1p), scale


if __name__ == "__main__":
    t0 = time.time()
    feats, tests, log1p, scale = notebook_inputs()
    gc.collect()
    run(feats, tests, log1p, scale, 9999, 1000, compute=True, rerun="--force" in sys.argv)
    try:
        import psutil
        mi = psutil.Process().memory_info(); peak = getattr(mi, "peak_wset", mi.rss) / 1e9
    except Exception:  # noqa: BLE001
        peak = float("nan")
    print(f"끝 {time.time() - t0:.0f}초, 최대 메모리 {peak:.1f}GB, 저장 {CACHE}")
