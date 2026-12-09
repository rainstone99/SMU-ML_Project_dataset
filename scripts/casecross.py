"""사례-교차 자료 만들기 (04 §3): 사례·대조 추출(대조 자격 규칙)과 V1·E1·E2·E3·E4 특성.

프로젝트 맨 위에서 실행:  python scripts/casecross.py
결과:
  data/processed/cc_main.parquet  같은 시·분을 유지한 대조 (주 분석)
  data/processed/cc_tod.parquet   시각도 무작위인 대조 (하루 중 시각 분석용)
  data/processed/cc_ml.parquet    분류 모델용: 사례보다 앞선 16~180일 대조 5개, V1은 모든 행에 같은 규칙(여진 제외 없음)
한 행 = 한 장소·한 시점. set_id = 사례 묶음(사례 1행 + 대조 최대 5행), is_case = 정답.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "processed"

SEED = 42
R_EARTH = 6371.0
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
CASE_START = pd.Timestamp("1974-01-01", tz="UTC")
DEV_END = pd.Timestamp("2020-07-01", tz="UTC")       # 개발 구간: 사례 시각이 이보다 앞
TEST_START = pd.Timestamp("2021-01-01", tz="UTC")    # 최종 확인 구간
ERAS = [("1974-01-01", "1990-01-01"), ("1990-01-01", "2010-01-01"), ("2010-01-01", "2020-07-01")]
IBTRACS_START = pd.Timestamp("1980-01-01", tz="UTC")

N_CTRL, WIN_DAYS, EXCL_DAYS = 5, 180, 15             # 대조: 최대 5개, ±180일 안, ±15일 이내 제외
V1_RADII, V1_WINDOWS = (100, 300), (1, 7, 30)        # km, 일
M6_CAP_DAYS = 1095                                    # 가장 이른 대조(1973-07)도 3년 넘게 목록이 있음 → 3년에서 자름
TC_RADIUS, TC_MIN_WIND = 300, 34                      # km, 노트


# ───────────────────────── 공통 ─────────────────────────
def to_days(ts):
    """UTC 시각 → 1970-01-01부터 지난 일수(실수)."""
    return ((pd.Series(ts) - EPOCH) / pd.Timedelta(days=1)).to_numpy(float)


def from_days(t):
    return EPOCH + pd.to_timedelta(np.asarray(t, float), unit="D")


def gk_window(m):
    """Gardner-Knopoff(1974) 창: 거리 L(km), 시간 T(일). scripts/decluster_gk.py와 같은 식."""
    m = np.asarray(m, float)
    L = 10 ** (0.1238 * m + 0.983)
    T = np.where(m >= 6.5, 10 ** (0.032 * m + 2.7389), 10 ** (0.5409 * m - 0.547))
    return L, T


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))


def _tree(lat, lon):
    return BallTree(np.radians(np.c_[lat, lon]), metric="haversine")


def _set_slices(set_id):
    """set_id로 정렬된 배열에서 묶음별 [시작, 끝) 위치."""
    n = set_id.max() + 1
    return np.searchsorted(set_id, np.arange(n)), np.searchsorted(set_id, np.arange(n), "right")


# ───────────────────────── 지진 목록과 사례 ─────────────────────────
def load_catalogs():
    """m5: M5.0 이상 + Gardner-Knopoff 결과, eq: M4.5 이상 전체(M5.0 이상에는 cluster_id 붙임)."""
    m5 = pd.read_parquet(DATA / "m50_declustered_1970.parquet",
                         columns=["time", "latitude", "longitude", "depth", "mag", "magType",
                                  "id", "cluster_id", "is_mainshock"])
    eq = pd.read_parquet(DATA / "usgs_m45_1970_2026.parquet",
                         columns=["time", "latitude", "longitude", "depth", "mag", "id"])
    eq = eq.merge(m5[["id", "cluster_id"]], on="id", how="left").sort_values("time", ignore_index=True)
    m5 = m5.sort_values("time", ignore_index=True)
    m5["t"], eq["t"] = to_days(m5.time), to_days(eq.time)
    m5["cluster_id"] = m5.cluster_id.astype(str)
    return m5, eq


def make_cases(m5):
    """사례 = 독립 지진(본진), M5.0 이상, 1974-01-01 이후."""
    c = m5[m5.is_mainshock & (m5.time >= CASE_START)].sort_values("time", ignore_index=True)
    c = c.rename(columns={"id": "case_id"}).drop(columns=["is_mainshock", "cluster_id"])
    c.insert(0, "set_id", np.arange(len(c)))
    return c


# ───────────────────────── 대조 추출 ─────────────────────────
def sample_controls(cases, m5, data_end_t, rng, random_tod=False, prior_only=False):
    """사례마다 같은 진앙의 다른 시점을 최대 5개 뽑는다 (04 §3-1).

    후보: 사례 ±16~180일 (같은 시·분, random_tod=True면 시각도 무작위). 자료 끝(data_end_t)을 넘으면 뺌.
    대조 자격: 사례 자신의 군집을 뺀 다른 군집의 본진 중 사례 규모 이상인 본진 j의 Gardner-Knopoff 창
    (|t - t_j| <= T_j, 거리 <= L_j) 안이면 뺌. 디클러스터링에서도 본진의 창만 다른 지진을 묶으므로,
    "사례 지진이 없었다고 가정하면, 그 시점에 같은 규모의 지진이 났을 때 독립 지진으로 분류됐을 시점"과 같은 기준이다
    (대조의 약 95%는 사례 자신의 시간 창 안에 있으므로 사례 자신의 군집은 자격 판단에서 뺀다).
    "주변에 지진이 없는 시점"으로 고르지 않는다.
    prior_only=True: 사례보다 앞선 16~180일에서만 뽑음(분류 모델용, 2026-12-07 결정). 뒤쪽 대조는 사례 이후 정보와 얽힘.
    """
    m5 = m5[m5.is_mainshock].reset_index(drop=True)
    Lm, Tm = gk_window(m5.mag.to_numpy())
    mt, mmag, mcl = m5.t.to_numpy(), m5.mag.to_numpy(), m5.cluster_id.to_numpy()
    tree = _tree(m5.latitude, m5.longitude)
    idx, dist = tree.query_radius(np.radians(cases[["latitude", "longitude"]].to_numpy()),
                                  r=Lm.max() / R_EARTH, return_distance=True)
    offsets = np.r_[np.arange(-WIN_DAYS, -EXCL_DAYS), [] if prior_only else np.arange(EXCL_DAYS + 1, WIN_DAYS + 1)].astype(float)

    set_ids, is_case, ts = [], [], []
    n_elig = np.zeros(len(cases), int)
    for i, (sid, tc, mc, cid) in enumerate(cases[["set_id", "t", "mag", "case_id"]].itertuples(index=False)):
        j, d = idx[i], dist[i] * R_EARTH
        j = j[(mcl[j] != cid) & (mmag[j] >= mc) & (d <= Lm[j])]
        cand = np.floor(tc) + offsets + rng.random(len(offsets)) if random_tod else tc + offsets
        ok = cand <= data_end_t
        if len(j):
            ok &= ~(np.abs(cand[:, None] - mt[j][None, :]) <= Tm[j][None, :]).any(axis=1)
        valid = cand[ok]
        n_elig[i] = len(valid)
        pick = np.sort(rng.choice(valid, size=min(N_CTRL, len(valid)), replace=False))
        set_ids += [sid] * (1 + len(pick))
        is_case += [1] + [0] * len(pick)
        ts += [tc, *pick]

    rows = pd.DataFrame({"set_id": set_ids, "is_case": np.array(is_case, np.int8), "t": ts})
    meta = cases[["set_id", "case_id", "t", "latitude", "longitude", "depth", "mag", "magType"]]
    rows = rows.merge(meta.rename(columns={"t": "case_t"}), on="set_id")
    rows["n_eligible"] = n_elig[rows.set_id]
    rows["time"] = from_days(rows.t)
    return rows.sort_values(["set_id", "t"], ignore_index=True)


# ───────────────────────── V1 최근 지진 활동 ─────────────────────────
def add_v1(rows, cases, eq, exclude_case_aftershocks=True):
    """직전 1·7·30일, 반경 100·300km 안 M4.5 이상 지진 수와 마지막 M6 이상 이후 경과 일수(300km, 3년 상한).

    모든 행에서 사례 자신과 그 여진은 세지 않는다(사례의 결과가 대조의 노출로 들어가지 않도록).
    여진 = 사례 시각 이후의 같은 군집 지진(M5.0 이상, cluster_id로 판단) +
           사례 시각 이후 사례의 Gardner-Knopoff 창(T, L) 안의 M5.0 미만 지진(군집 표시가 없으므로 같은 창 기준).
    사례의 전진(사례보다 앞의 같은 군집 지진)은 그 시점 이전 정보이므로 센다.
    exclude_case_aftershocks=False(분류 모델용): 어떤 행이 사례인지 모르고도 계산되도록 모든 행에서 그 시점 이전 지진을 모두 셈.
    여진 제외는 사례(정답)를 알아야 계산되어, 뒤쪽 대조에 흔적이 남음(V1만 쓴 로지스틱 AUC 앞쪽 대조 0.553 / 뒤쪽 0.569).
    """
    et, emag = eq.t.to_numpy(), eq.mag.to_numpy()
    codes, uniq = pd.factorize(eq.cluster_id)          # M5.0 미만은 -1
    code_of = {c: k for k, c in enumerate(uniq)}
    Lc, Tc = gk_window(cases.mag.to_numpy())
    tree = _tree(eq.latitude, eq.longitude)
    idx, dist = tree.query_radius(np.radians(cases[["latitude", "longitude"]].to_numpy()),
                                  r=max(V1_RADII) / R_EARTH, return_distance=True)

    tr_all = rows.t.to_numpy()
    out = {f"v1_n{w}d_{r}km": np.zeros(len(rows)) for r in V1_RADII for w in V1_WINDOWS}
    out["v1_days_since_m6"] = np.full(len(rows), float(M6_CAP_DAYS))
    n_excl = np.zeros(len(cases), int)
    starts, ends = _set_slices(rows.set_id.to_numpy())
    for i, (tc, cid) in enumerate(cases[["t", "case_id"]].itertuples(index=False)):
        j, d = idx[i], dist[i] * R_EARTH
        after = et[j] >= tc
        excl = after & ((codes[j] == code_of[cid]) | ((codes[j] < 0) & (et[j] <= tc + Tc[i]) & (d <= Lc[i])))
        if not exclude_case_aftershocks:
            excl[:] = False
        n_excl[i] = excl.sum()
        j, d = j[~excl], d[~excl]
        tr = tr_all[starts[i]:ends[i]]
        for r in V1_RADII:
            tt = np.sort(et[j[d <= r]])
            for w in V1_WINDOWS:
                out[f"v1_n{w}d_{r}km"][starts[i]:ends[i]] = (np.searchsorted(tt, tr, "left")
                                                             - np.searchsorted(tt, tr - w, "left"))
        t6 = np.sort(et[j[emag[j] >= 6.0]])
        k = np.searchsorted(t6, tr, "left")
        has = k > 0
        last = np.where(has, t6[np.maximum(k - 1, 0)] if len(t6) else 0.0, np.nan)
        out["v1_days_since_m6"][starts[i]:ends[i]] = np.where(has, np.minimum(tr - last, M6_CAP_DAYS), M6_CAP_DAYS)
    for k, v in out.items():
        rows[k] = v
    if exclude_case_aftershocks:
        rows["v1_n_case_aftershocks_excluded"] = n_excl[rows.set_id]
    return rows


# ───────────────────────── E2 지자기 · E3 태양 (GFZ) ─────────────────────────
GFZ_COLS = ("Y M D days days_m Bsr dB Kp1 Kp2 Kp3 Kp4 Kp5 Kp6 Kp7 Kp8 "
            "ap1 ap2 ap3 ap4 ap5 ap6 ap7 ap8 Ap SN F107obs F107adj Dflag").split()


def load_gfz():
    g = pd.read_csv(DATA / "gfz/Kp_ap_Ap_SN_F107_since_1932.txt", comment="#", sep=r"\s+", names=GFZ_COLS)
    g["day"] = np.round(to_days(pd.to_datetime(dict(year=g.Y, month=g.M, day=g.D), utc=True))).astype(int)
    assert (np.diff(g.day) == 1).all(), "GFZ 날짜가 이어지지 않음"
    g.loc[g.F107obs < 0, "F107obs"] = np.nan                     # 결측 표시 −1 → NaN
    return g


def storm_onsets(g):
    """폭풍 시작일: 하루 최대 Kp가 기준 이상이고 직전 3일은 Kp≥5인 날이 없음 (scripts/power_check.py와 같은 정의)."""
    kpmax = g[[f"Kp{i}" for i in range(1, 9)]].max(axis=1).to_numpy()
    storm = kpmax >= 5
    quiet = np.r_[[False] * 3, [not storm[i - 3:i].any() for i in range(3, len(storm))]]
    return storm & quiet, (kpmax >= 7) & quiet


def _window_sum(x, lo, hi):
    """x[lo:hi]의 합 (lo, hi는 행마다 다름). 누적합으로 계산."""
    cs = np.r_[0.0, np.cumsum(x)]
    return cs[hi] - cs[lo]


def add_gfz(rows, g):
    t = rows.t.to_numpy()
    d0, nd = g.day.iloc[0], len(g)
    day = np.floor(t).astype(int) - d0
    blk = np.clip(np.floor((t - np.floor(t)) * 8).astype(int), 0, 7)
    ok = (day >= 30) & (day < nd)
    dd = np.where(ok, day, 30)
    kp = g[[f"Kp{i}" for i in range(1, 9)]].to_numpy(float).ravel()
    pos = dd * 8 + blk
    prior8 = np.lib.stride_tricks.sliding_window_view(kp, 8).max(axis=1)   # prior8[k] = max(kp[k:k+8])
    on5, on7 = storm_onsets(g)
    nan = np.nan
    feats = {
        "e2_kp_3h": kp[pos],
        "e2_kp_max_prior24h": prior8[pos - 8],                               # 지금 3시간 구간 직전 8구간
        "e2_ap_day": g.Ap.to_numpy(float)[dd],
        "e2_storm5_prior30": (_window_sum(on5, dd - 30, dd) > 0).astype(float),
        "e2_storm7_prior30": (_window_sum(on7, dd - 30, dd) > 0).astype(float),
    }
    post_ok = ok & (day + 30 < nd)
    hi = np.where(post_ok, dd + 31, dd + 1)
    feats["e2_storm5_post30"] = np.where(post_ok, (_window_sum(on5, dd + 1, hi) > 0), nan)   # 음성 대조
    feats["e2_storm7_post30"] = np.where(post_ok, (_window_sum(on7, dd + 1, hi) > 0), nan)   # 음성 대조
    for col, name in [("F107obs", "e3_f107"), ("SN", "e3_sn")]:
        x = g[col].to_numpy(float)
        for lag, suf in [(0, ""), (1, "_d1")]:          # _d1: 전날 값(전날 − 그 전 27일 평균) — 지진 뒤 정보가 섞이지 않음
            s = _window_sum(np.nan_to_num(x), dd - lag - 27, dd - lag)
            n = _window_sum((~np.isnan(x)).astype(float), dd - lag - 27, dd - lag)
            feats[name + suf] = x[dd - lag]
            feats[name + "_dev27" + suf] = x[dd - lag] - np.where(n > 0, s / np.maximum(n, 1), nan)
    # 전날 값(분류 모델·참고 확인용, 2026-12-07): 당일 Ap·해당 3시간 Kp·직전 24시간 Kp(당일 일부 포함) 대신
    feats["e2_kp_max_d1"] = kp.reshape(-1, 8).max(axis=1)[dd - 1]
    feats["e2_ap_d1"] = g.Ap.to_numpy(float)[dd - 1]
    for k, v in feats.items():
        rows[k] = np.where(ok, v, nan)
    return rows


# ───────────────────────── E1 기상 (NCEP 일평균) ─────────────────────────
def _nearest(grid, x, circular=False):
    diff = x[:, None] - grid[None, :]
    if circular:
        diff = (diff + 180) % 360 - 180
    return np.abs(diff).argmin(axis=1)


def load_ncep_points(var, lat, lon, with_lat=False):
    """진앙(lat, lon)에서 가장 가까운 격자점의 일평균 시계열. 반환: day0(1970년부터 일수), 값 (일수, 지점 수), 지점 번호
    (with_lat=True면 격자점 위도도)."""
    import netCDF4
    pattern = "slp.{}.nc" if var == "slp" else "prate.sfc.gauss.{}.nc"
    years = range(1972, 2027)
    with netCDF4.Dataset(DATA / "ncep" / pattern.format(1972)) as ds:
        glat, glon = ds["lat"][:].astype(float), ds["lon"][:].astype(float)
    iy, ix = _nearest(glat, np.asarray(lat, float)), _nearest(glon, np.asarray(lon, float) % 360, circular=True)
    pts, point_of = np.unique(np.c_[iy, ix], axis=0, return_inverse=True)
    vals, days = [], []
    for y in years:
        with netCDF4.Dataset(DATA / "ncep" / pattern.format(y)) as ds:
            v = ds[var][:]
            v = np.ma.filled(v.astype(np.float32), np.nan)
            vals.append(v[:, pts[:, 0], pts[:, 1]])
            tt = netCDF4.num2date(ds["time"][:], ds["time"].units, only_use_cftime_datetimes=False)
            days.append(np.round(to_days(pd.to_datetime([str(x) for x in tt], utc=True))).astype(int))
    days = np.concatenate(days)
    assert (np.diff(days) == 1).all(), f"NCEP {var} 날짜가 이어지지 않음"
    vals = np.concatenate(vals)
    vals[np.abs(vals) > 1e20] = np.nan
    if with_lat:
        return days[0], vals, point_of.ravel(), glat[pts[:, 0]]
    return days[0], vals, point_of.ravel()


# 온대 저기압 폭풍 (2026-12-07 결정, 외부 요인 결과를 보기 전 — 노트북 2-8절)
ETC_DROP_HPA = 15.0       # 주 기준: 해면기압이 직전 30일 평균보다 15hPa 이상 낮은 날
ETC_REF_PCT = 5           # 참고 기준: 격자점별 편차 하위 5% (위도 20° 이상만). 판정·결론에 쓰지 않음
ETC_REF_MIN_LAT = 20.0


def etc_storm_days(slp_hpa, d0, grid_lat):
    """격자점별 폭풍 날 표시 (일수, 지점 수) 두 가지와 편차. 편차 = 그날 - 직전 30일 평균. 앞 30일은 편차 NaN."""
    slp_hpa = np.asarray(slp_hpa, dtype=np.float64)   # float32 누적합은 2만 일 동안 약 0.03hPa 오차 → 15hPa 경계가 바뀜
    nd = len(slp_hpa)
    cs = np.vstack([np.zeros((1, slp_hpa.shape[1])), np.cumsum(slp_hpa, axis=0)])
    anom = np.full_like(slp_hpa, np.nan)
    anom[30:] = slp_hpa[30:] - (cs[30:nd] - cs[:nd - 30]) / 30
    main = anom <= -ETC_DROP_HPA
    since = int(np.floor(to_days([CASE_START])[0])) - d0        # 하위 5% 문턱은 개발 구간(1974-01-01~2020-06-30)의 날로만
    until = int(np.floor(to_days([DEV_END])[0])) - d0           # (최종 확인 구간 자료가 문턱에 섞이지 않도록, 2026-12-07)
    p5 = np.nanpercentile(anom[since:until], ETC_REF_PCT, axis=0)
    ref = (anom <= p5[None, :]) & (np.abs(grid_lat) >= ETC_REF_MIN_LAT)[None, :]
    return main, ref, anom


def _etc_feats(storm, dd, p, nd, prefix, during_name):
    """직전 3~30일·직후 3~30일 폭풍 시작, ±2일 안 폭풍 날. 창이 편차가 있는 범위(앞 30일 이후 ~ 자료 끝)를 벗어나면 NaN."""
    start = storm & ~np.vstack([np.zeros((1, storm.shape[1]), bool), storm[:-1]])   # 이어진 폭풍 날의 첫날
    oc = np.vstack([np.zeros((1, storm.shape[1])), np.cumsum(start, axis=0)])
    sc = np.vstack([np.zeros((1, storm.shape[1])), np.cumsum(storm, axis=0)])
    win = lambda c, lo, hi: c[np.clip(hi + 1, 0, nd), p] - c[np.clip(lo, 0, nd), p]     # [lo, hi] 합
    nan = np.nan
    return {f"{prefix}_prior30": np.where(dd - 31 >= 30, win(oc, dd - 30, dd - 3) > 0, nan),
            f"{prefix}_post30": np.where(dd + 30 < nd, win(oc, dd + 3, dd + 30) > 0, nan),   # 음성 대조
            during_name: np.where(dd + 2 < nd, win(sc, dd - 2, dd + 2) > 0, nan)}           # 폭풍 중 표시 (E1 제외용)


def add_ncep(rows_list, cases):
    """해면기압 편차(직전 30일 평균 대비)·전날 대비 변화, 당일·직전 2일·직전 7일 강수, 온대 저기압 폭풍. 범위 밖은 NaN.

    온대 저기압(주 기준): e1_etc_prior30(직전 3~30일 폭풍 시작), e1_etc_post30(직후 3~30일, 음성 대조), etc_during(±2일 안 폭풍 날).
    참고 기준(격자점별 하위 5%, 위도 20° 이상): ref_etc5_prior30, ref_etc5_post30, ref_etc5_during — 판정·결론에 쓰지 않음.
    """
    lat, lon = cases.latitude.to_numpy(), cases.longitude.to_numpy()
    for var in ("slp", "prate"):
        d0, vals, point_of, grid_lat = load_ncep_points(var, lat, lon, with_lat=True)
        vals = vals / 100.0 if var == "slp" else vals * 86400.0     # Pa → hPa, kg/m²/s → mm/일
        nd = len(vals)
        if var == "slp":
            etc_main, etc_ref, _ = etc_storm_days(vals, d0, grid_lat)
            for rows in rows_list:
                p = point_of[rows.set_id.to_numpy()]
                day = np.floor(rows.t.to_numpy()).astype(int) - d0
                ok = (day >= 61) & (day < nd)
                dd = np.where(ok, day, 61)
                feats = {**_etc_feats(etc_main, dd, p, nd, "e1_etc", "etc_during"),
                         **_etc_feats(etc_ref, dd, p, nd, "ref_etc5", "ref_etc5_during")}
                for k, v in feats.items():
                    rows[k] = np.where(ok, v, np.nan)
        for rows in rows_list:
            p = point_of[rows.set_id.to_numpy()]
            day = np.floor(rows.t.to_numpy()).astype(int) - d0
            ok = (day >= 32) & (day < nd)
            dd = np.where(ok, day, 32)
            if var == "slp":
                past30 = vals[dd[:, None] + np.arange(-30, 0)[None, :], p[:, None]].mean(axis=1)
                past30_d1 = vals[dd[:, None] + np.arange(-31, -1)[None, :], p[:, None]].mean(axis=1)
                feats = {"e1_slp_hpa": vals[dd, p],
                         "e1_slp_anom30": vals[dd, p] - past30,
                         "e1_slp_change1": vals[dd, p] - vals[dd - 1, p],
                         # 전날 값(분류 모델·참고 확인용): 그날 일평균에는 지진 뒤 몇 시간이 섞이므로
                         "e1_slp_hpa_d1": vals[dd - 1, p],
                         "e1_slp_anom30_d1": vals[dd - 1, p] - past30_d1,
                         "e1_slp_change1_d1": vals[dd - 1, p] - vals[dd - 2, p]}
            else:
                feats = {"e1_precip_day": vals[dd, p], "e1_precip_d1": vals[dd - 1, p],
                         "e1_precip_prior2": vals[dd[:, None] + np.arange(-2, 0)[None, :], p[:, None]].sum(axis=1),
                         "e1_precip_prior7": vals[dd[:, None] + np.arange(-7, 0)[None, :], p[:, None]].sum(axis=1)}
            for k, v in feats.items():
                rows[k] = np.where(ok, v, np.nan)
    return rows_list


# ───────────────────────── E1 태풍 (IBTrACS) ─────────────────────────
IBTRACS_CSV = DATA / "ibtracs/ibtracs_since1980.csv"          # 원본(약 145MB, 동봉 안 함)
IBTRACS_SLIM = DATA / "ibtracs_since1980_slim.parquet"         # 필요한 열만 줄인 사본(동봉)
IBTRACS_COLS = ["SID", "SEASON", "BASIN", "NAME", "ISO_TIME", "NATURE", "LAT", "LON",
                "WMO_WIND", "USA_WIND", "TRACK_TYPE"]
# 주 경로 + 잠정 경로(최근 폭풍은 아직 주 경로가 없음). 갈라진 경로(spur)는 같은 폭풍의 곁가지라 뺌
TC_TRACK_TYPES = ("main", "PROVISIONAL", "US-PROVISIONAL")


def make_ibtracs_slim():
    """원본 CSV에서 필요한 열만 줄여 parquet으로 저장. 두 번째 줄은 단위 줄, 북대서양 코드 'NA'를 결측으로 읽지 않음."""
    ib = pd.read_csv(IBTRACS_CSV, skiprows=[1], keep_default_na=False, na_values=[" ", ""],
                     low_memory=False, usecols=IBTRACS_COLS)
    for c in ["LAT", "LON", "WMO_WIND", "USA_WIND"]:
        ib[c] = pd.to_numeric(ib[c], errors="coerce")
    ib["SEASON"] = pd.to_numeric(ib.SEASON).astype(int)
    ib["ISO_TIME"] = pd.to_datetime(ib.ISO_TIME, utc=True)
    ib.to_parquet(IBTRACS_SLIM, index=False)
    return ib


def load_ibtracs():
    """태풍 경로 지점(34노트 이상, 주 경로 + 잠정 경로)과 자료 끝 시각."""
    ib = pd.read_parquet(IBTRACS_SLIM) if IBTRACS_SLIM.exists() else make_ibtracs_slim()
    ib["t"] = to_days(ib.ISO_TIME)
    end_t = ib.t.max()
    ib["wind"] = ib.WMO_WIND.fillna(ib.USA_WIND)
    ib = ib[ib.TRACK_TYPE.isin(TC_TRACK_TYPES) & (ib.wind >= TC_MIN_WIND)].reset_index(drop=True)
    return ib, end_t


def add_typhoon(rows, cases, ib, ib_end_t):
    """진앙 300km 안을 지난 태풍(34노트 이상): 직전 3~30일 여부·최소 거리·최대 풍속, 직후 3~30일 여부(음성 대조),
    ±2일 안(폭풍 중 — E1 비교에서 뺄 때 씀). 창이 IBTrACS 범위(1980-01-01~자료 끝)를 조금이라도 벗어나면 NaN.
    300km 안에 없으면 거리는 300, 풍속은 0. 최근 폭풍은 잠정 경로(2026-12-07 결정)."""
    start_t = to_days([IBTRACS_START])[0]
    tree = _tree(ib.LAT, ib.LON)
    idx, dist = tree.query_radius(np.radians(cases[["latitude", "longitude"]].to_numpy()),
                                  r=TC_RADIUS / R_EARTH, return_distance=True)
    it, iw = ib.t.to_numpy(), ib.wind.to_numpy()
    tr_all = rows.t.to_numpy()
    n = len(rows)
    prior, post, during = np.zeros(n), np.zeros(n), np.zeros(n)
    mind, maxw = np.full(n, float(TC_RADIUS)), np.zeros(n)
    starts, ends = _set_slices(rows.set_id.to_numpy())
    for i in range(len(cases)):
        j, d = idx[i], dist[i] * R_EARTH
        if len(j) == 0:
            continue
        tr = tr_all[starts[i]:ends[i], None]
        dt = it[j][None, :] - tr                                   # 태풍 지점 시각 − 행 시각
        pm = (dt >= -30) & (dt <= -3)
        sl = slice(starts[i], ends[i])
        prior[sl] = pm.any(axis=1)
        mind[sl] = np.where(pm, d[None, :], TC_RADIUS).min(axis=1)
        maxw[sl] = np.where(pm, iw[j][None, :], 0).max(axis=1)
        post[sl] = ((dt >= 3) & (dt <= 30)).any(axis=1)
        during[sl] = (np.abs(dt) <= 2).any(axis=1)
    prior_ok = (tr_all - 30 >= start_t) & (tr_all - 3 <= ib_end_t)
    post_ok = (tr_all + 3 >= start_t) & (tr_all + 30 <= ib_end_t)
    during_ok = (tr_all - 2 >= start_t) & (tr_all + 2 <= ib_end_t)
    rows["e1_tc_prior30"] = np.where(prior_ok, prior, np.nan)
    rows["e1_tc_prior30_min_km"] = np.where(prior_ok, mind, np.nan)
    rows["e1_tc_prior30_max_kt"] = np.where(prior_ok, maxw, np.nan)
    rows["e1_tc_post30"] = np.where(post_ok, post, np.nan)          # 음성 대조
    rows["tc_during"] = np.where(during_ok, during, np.nan)          # 폭풍 중 표시 (E1 비교에서 제외용)
    return rows


# ───────────────────────── E4 계절·시각, 조절 변수, 분할 ─────────────────────────
def add_e4_meta(rows):
    tm = rows.time
    doy = tm.dt.dayofyear.to_numpy() - 1
    rows["e4_doy_sin"], rows["e4_doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    lst = ((rows.t.to_numpy() % 1) * 24 + rows.longitude.to_numpy() / 15) % 24   # 현지 태양시(시)
    rows["e4_lst_sin"], rows["e4_lst_cos"] = np.sin(2 * np.pi * lst / 24), np.cos(2 * np.pi * lst / 24)
    # 조절 변수: 사례 값을 대조에 그대로 복사 (묶음 안에서 같음)
    rows["mod_depth"], rows["mod_mag"], rows["mod_abslat"] = rows.depth, rows.mag, rows.latitude.abs()
    rows["depth_class"] = np.select([rows.depth < 70, rows.depth <= 300], ["shallow<70", "mid70-300"], "deep>300")
    case_time = from_days(rows.case_t.to_numpy())
    rows["case_year"] = case_time.year
    rows["split"] = np.select([case_time < DEV_END, case_time < TEST_START], ["dev", "buffer"], "test")
    rows["era"] = np.select([(case_time >= pd.Timestamp(a, tz="UTC")) & (case_time < pd.Timestamp(b, tz="UTC"))
                             for a, b in ERAS], ["1974-1989", "1990-2009", "2010-2020H1"], "")
    return rows


# ───────────────────────── 전체 ─────────────────────────
def build_all(save=True, log=print):
    t0 = time.time()
    lap = lambda msg: log(f"[{time.time() - t0:6.1f}s] {msg}")
    m5, eq = load_catalogs()
    cases = make_cases(m5)
    data_end_t = eq.t.max()
    lap(f"사례 {len(cases):,}건, 목록 끝 {from_days([data_end_t])[0]}")
    rng = np.random.default_rng(SEED)
    main = sample_controls(cases, m5, data_end_t, rng)
    tod = sample_controls(cases, m5, data_end_t, rng, random_tod=True)
    ml = sample_controls(cases, m5, data_end_t, np.random.default_rng(SEED), prior_only=True)
    lap(f"대조 추출: 같은 시·분 {int((main.is_case == 0).sum()):,}개, 시각 무작위 {int((tod.is_case == 0).sum()):,}개, "
        f"분류 모델용(앞쪽만) {int((ml.is_case == 0).sum()):,}개")
    g = load_gfz()
    ib, ib_end_t = load_ibtracs()
    for rows, excl in ((main, True), (tod, True), (ml, False)):
        add_v1(rows, cases, eq, exclude_case_aftershocks=excl)
        add_gfz(rows, g)
        add_typhoon(rows, cases, ib, ib_end_t)
        add_e4_meta(rows)
    lap("V1·E2·E3·태풍·E4 특성")
    add_ncep([main, tod, ml], cases)
    lap("NCEP 기상 특성")
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        sig = build_signature()
        for df, name in [(main, "cc_main.parquet"), (tod, "cc_tod.parquet"), (ml, "cc_ml.parquet")]:
            _save_with_sig(df, OUT / name, sig)
        lap(f"저장: {OUT}")
    return main, tod, ml


# ───────────────────────── 결과 파일 관리 ─────────────────────────
RESULT_FILES = ("cc_main.parquet", "cc_tod.parquet", "cc_ml.parquet")


def build_signature():
    """이 스크립트 내용 + 입력 파일 크기의 지문. 결과 파일에 적어 두고, 다르면 다시 만든다."""
    import hashlib
    h = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
    inputs = [DATA / "m50_declustered_1970.parquet", DATA / "usgs_m45_1970_2026.parquet",
              DATA / "gfz/Kp_ap_Ap_SN_F107_since_1932.txt", IBTRACS_SLIM, *sorted((DATA / "ncep").glob("*.nc"))]
    for p in inputs:
        h.update(f"{p.name}:{p.stat().st_size if p.exists() else -1};".encode())
    return h.hexdigest()[:16]


def _save_with_sig(df, path, sig):
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pa.Table.from_pandas(df, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), b"casecross_sig": sig.encode()})
    pq.write_table(table, path)


def _sig_of(path):
    import pyarrow.parquet as pq
    return (pq.read_schema(path).metadata or {}).get(b"casecross_sig", b"").decode()


def load_or_build(log=print):
    """결과 파일이 있고 지문이 지금 코드·입력과 같으면 읽고, 아니면 다시 만든다(약 1분). 옛 결과를 읽는 일을 막음.

    NCEP 원본(data/ncep, 약 1GB, 동봉하지 않음)이 없으면 다시 만들 수 없으므로, 결과 파일이 있으면
    지문이 달라도 안내만 출력하고 그대로 읽는다(채점 환경). 결과 파일도 없으면 받는 방법을 알리고 멈춘다.
    """
    paths = [OUT / f for f in RESULT_FILES]
    sig = build_signature()
    if not any((DATA / "ncep").glob("*.nc")):
        if all(p.exists() for p in paths):
            if not all(_sig_of(p) == sig for p in paths):
                log("안내: NCEP 원본(data/ncep)이 없어 결과 파일을 다시 만들 수 없습니다. "
                    "동봉된 결과 파일을 그대로 읽습니다(지문이 지금 코드·입력과 다름 — 원본 크기 정보가 없어서 생기는 차이일 수 있음). "
                    "다시 만들려면 sh scripts/download_large.sh로 원본을 받으세요.")
            return tuple(pd.read_parquet(p) for p in paths)
        raise FileNotFoundError("결과 파일(data/processed/)과 NCEP 원본(data/ncep)이 모두 없습니다. "
                                "sh scripts/download_large.sh로 원본을 받은 뒤 다시 실행하세요.")
    if not all(p.exists() and _sig_of(p) == sig for p in paths):
        log("결과 파일이 없거나 코드·입력이 바뀌어 다시 만듭니다 (약 1분)")
        build_all(save=True, log=log)
    return tuple(pd.read_parquet(p) for p in paths)


# ───────────────────────── 검정력: 효과가 없을 때 예상 신뢰구간 ─────────────────────────
def null_ci(df, col, binary=True):
    """조건부 로지스틱에서 효과가 없을 때(오즈비 1) 예상되는 오즈비 95% 신뢰구간.

    묶음 i의 정보량 = 묶음 안 노출 값의 분산(1/n Σ(x - 묶음 평균)²). 어느 행이 사례인지는 쓰지 않으므로 결과를 미리 보는 것이 아니다.
    같은 묶음 안에서 노출 값이 모두 같으면 그 묶음은 정보가 0 — 묶음 안 노출이 서로 독립이라고 보는 근사식보다 넓게 나온다.
    연속 특성은 전체 표준편차 1당. 연도 단위 부트스트랩(날짜 공유 반영)은 이보다 넓을 수 있다.
    """
    d = df[["set_id", "is_case", col]].dropna()
    d = d[d.set_id.isin(d.set_id[d.is_case == 1])]                  # 사례 행이 남은 묶음만
    x = d[col].astype(float)
    if not binary:
        x = (x - x.mean()) / x.std()
    g = x.groupby(d.set_id)
    info = (((x - g.transform("mean")) ** 2) / g.transform("size")).sum()
    se = 1 / np.sqrt(info)
    n_sets = d.set_id.nunique()
    p = x.mean() if binary else np.nan
    se_naive = np.sqrt((N_CTRL + 1) / (N_CTRL * n_sets * p * (1 - p))) if binary else np.sqrt((N_CTRL + 1) / (N_CTRL * n_sets))
    return {"묶음 수": n_sets, "노출 비율": p, "값이 달라지는 묶음 비율": (g.nunique() > 1).mean() if binary else np.nan,
            "예상 CI 하한": np.exp(-1.96 * se), "예상 CI 상한": np.exp(1.96 * se),
            "근사식 CI 하한": np.exp(-1.96 * se_naive), "근사식 CI 상한": np.exp(1.96 * se_naive)}


# ───────────────────────── 연도 단위 부트스트랩용 지표 ─────────────────────────
def weighted_metrics(y, p, w=None):
    """AUC(동점은 절반), 로그 손실, PR-AUC(평균 정밀도)를 행 가중치로 계산. 부트스트랩에서 가중치 = 뽑힌 횟수.
    점수가 같은 행을 묶어 계산하므로 sklearn의 roc_auc_score·log_loss·average_precision_score와 같은 값."""
    y = np.asarray(y, bool)
    p = np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    u, inv = np.unique(p, return_inverse=True)                       # 점수 오름차순
    pos = np.bincount(inv, weights=w * y, minlength=len(u))
    neg = np.bincount(inv, weights=w * ~y, minlength=len(u))
    P, N = pos.sum(), neg.sum()
    auc = (pos * (np.cumsum(neg) - neg + 0.5 * neg)).sum() / (P * N)
    ll = -(w * np.where(y, np.log(p), np.log(1 - p))).sum() / w.sum()
    tp, fp = np.cumsum(pos[::-1]), np.cumsum(neg[::-1])              # 점수 내림차순 문턱
    ap = (pos[::-1] / P * tp / np.maximum(tp + fp, 1e-300)).sum()
    return auc, ll, ap


def year_bootstrap(y, preds, years, n_boot=1000, seed=SEED):
    """사례 연도 단위 부트스트랩(연도를 복원 추출 → 그 해의 모든 행). 같은 날을 전 세계 사례가 공유하는 비독립을 반영.
    preds: {이름: 예측 확률}. 반환: 긴 표(반복, 모델, AUC, 로그 손실, PR-AUC) — 모델끼리 같은 표본이라 차이도 구할 수 있음."""
    rng = np.random.default_rng(seed)
    uy, yi = np.unique(np.asarray(years), return_inverse=True)
    rows = []
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, len(uy), len(uy)), minlength=len(uy))[yi]
        for name, p in preds.items():
            rows.append((b, name, *weighted_metrics(y, p, w)))
    return pd.DataFrame(rows, columns=["반복", "모델", "AUC", "로그 손실", "PR-AUC"])


# ───────────────────────── 교차검증 분할 (2026-12-07 결정) ─────────────────────────
def complete_sets(df):
    """대조를 5개 모두 받은 묶음만 (모델 비교·S1 점검·최종 확인 평가용, 2026-12-07 결정).
    대조가 적은 묶음은 사례 비율이 높아, 묶음을 따로 보지 않는 분류기가 조절 변수만으로 사례를 조금 구별함(B0 AUC 0.50005)."""
    size = df.groupby("set_id").set_id.transform("size")
    return df[size == N_CTRL + 1].reset_index(drop=True)


def year_blocks(df, n_blocks=5):
    """사례 연도를 이어진 n_blocks 구간으로 나눔 (예: 1974~1983, ...)."""
    return np.array_split(np.sort(df.case_year.unique()), n_blocks)


def _overlapping_sets(df, lo, hi):
    """묶음(사례+대조)의 날짜 범위가 [lo, hi]와 겹치면 True (행 단위)."""
    g = df.groupby("set_id").t
    return ((g.transform("max") >= lo) & (g.transform("min") <= hi)).to_numpy()


def blocked_purged_splits(df, n_blocks=5):
    """개발 구간 교차검증: 이어진 연도 구간을 번갈아 시험하고, 시험 행의 날짜 범위와 겹치는 학습 묶음은 뺀다.

    사례 연도별 묶음만 쓰면 대조의 약 26%가 사례와 다른 해에 있어, 시험할 해의 날짜가 학습 자료에
    "지진 없음"으로만 들어가고 모델이 그 날짜를 외운다(지진과 무관한 날짜별 가짜 특성으로도 랜덤 포레스트 AUC 0.42).
    반환: [(학습 위치, 시험 위치), ...] — df의 행 위치 기준. 사례와 대조는 항상 같은 쪽.
    """
    cy, t = df.case_year.to_numpy(), df.t.to_numpy()
    splits = []
    for b in year_blocks(df, n_blocks):
        te = np.isin(cy, b)
        tr = ~te & ~_overlapping_sets(df, t[te].min(), t[te].max())
        splits.append((np.flatnonzero(tr), np.flatnonzero(te)))
    return splits


def purge_for_final(train_df, test_df):
    """최종 확인 구간 평가용: 최종 구간 행의 날짜 범위와 겹치는 학습 묶음을 뺀 학습 행 표시(bool).
    개발 구간 대조(~2020-12)와 최종 구간 대조(2020-07~)의 날짜가 겹치기 때문."""
    return ~_overlapping_sets(train_df, test_df.t.min(), test_df.t.max())


if __name__ == "__main__":
    build_all()
    sys.exit(0)
