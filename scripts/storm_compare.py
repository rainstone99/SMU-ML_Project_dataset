"""폭풍 전후 비교 (04 §5-4, 노트북 5-4·5-5절): 실제 폭풍 전후 지진 수의 후/전 비율과 가짜 폭풍 1,000회.

태풍 (IBTrACS, 34노트 이상 지점, 주 경로 + 잠정 경로 — cc.load_ibtracs):
  - (폭풍, 300km 안 독립 지진) 쌍마다 기준점 = 그 폭풍이 진앙에 가장 가까이 온 시각.
  - 전 = 지진이 기준점의 −30~−3일, 후 = +3~+30일 (폭풍 중 −2~+2일은 뺌). 비율 = 후 쌍 수 / 전 쌍 수.
  - 판정 구간 1980-01-01~2020-06-30: 폭풍의 첫·마지막 지점 ±30일이 구간 안인 폭풍만, 지진도 구간 안.
  - 가짜 태풍: 폭풍마다 따로 ±1~5년(정수 해 × 365.25일) 이동. 옮긴 폭풍의 ±30일이 구간 안인 이동 중에서 고름.
  - 하위 그룹: 얕음(<70km)·깊음(>300km) 지진, 기준점 풍속 64노트 이상, 최소 거리 100km 이내.
지자기 폭풍 (GFZ, cc.storm_onsets — Kp≥5·Kp≥7 각각):
  - 기준점 = 폭풍 시작일, 전 세계 독립 지진. 전 = −30~−1일, 후 = +1~+30일 (지진의 UTC 날짜).
  - 판정 구간 1974-01-01~2020-06-30: 시작일 ±30일이 구간 안인 폭풍만.
  - 가짜 폭풍: 모든 시작일을 같은 일수(365일 이상, 구간 길이 − 365일 이하)만큼 구간 안에서 순환 이동 → 간격 유지.
  - 하위 그룹: 얕음·깊음, |위도| 40° 이상·미만.
시대별 비율(1974~1989 / 1990~2009 / 2010~2020, 지진 시각 기준)도 함께 계산(판정의 시대별 방향 확인용).
구간(period)과 시대(eras)는 인자로 바꿀 수 있음 — 최종 확인 구간 평가(scripts/final_eval.py)는 typhoon()·geomagnetic()을
직접 부르고 결과를 자기 캐시에 저장함(이 파일의 캐시 storm_compare.pkl은 개발 구간 결과만).
독립 지진을 정하는 지진 목록(list_end, 2026-12-09 라벨 정의 누수 수정): 개발 구간 판정은 2021 이전 목록(cc.DEV_LIST, 기본값),
최종 확인 구간 평가는 전체 목록(cc.FULL_LIST).
전 쌍 수가 0인 그룹(작은 하위 그룹·짧은 구간)은 비율을 NaN으로 둠(0으로 나누지 않음).
결과는 data/processed/storm_compare.pkl에 캐시(지문: 이 파일 + 입력 파일 크기 + 설정).
"""
import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import casecross as cc  # noqa: E402

CACHE = cc.OUT / "storm_compare.pkl"
WIN = 30
TC_RADIUS_KM = 300.0
TC_SHIFT_YEARS = [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5]
ERAS = {"1974~1989": ("1974-01-01", "1990-01-01"), "1990~2009": ("1990-01-01", "2010-01-01"), "2010~2020": ("2010-01-01", "2020-07-01")}
LAGS = np.arange(-WIN, WIN + 1)


def _day(s):
    return cc.to_days([pd.Timestamp(s, tz="UTC")])[0]


def _quakes(lo, hi, list_end):
    """판정 구간의 독립 지진(사례 정의와 같음: Gardner-Knopoff 본진, M5.0 이상). list_end: 본진을 정한 지진 목록."""
    m5, _ = cc.load_catalogs(list_end)
    q = cc.make_cases(m5)
    return q[(q.t >= lo) & (q.t < hi)].reset_index(drop=True)


def _ratio(after, before):
    """후/전 비율. 전이 0이면 NaN (배열도 같음)."""
    a, b = np.asarray(after, float), np.asarray(before, float)
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=b > 0)[()]


def _categories(q, kind, eras=ERAS):
    """지진별 하위 그룹 표시 (열 이름 → 불리언 배열). eras: 시대 이름 → (시작, 끝) — 구간 밖 시대는 넣지 않음."""
    cats = {"전체": np.ones(len(q), bool), "얕음": q.depth.to_numpy() < 70, "깊음": q.depth.to_numpy() > 300}
    if kind == "geo":
        cats["|위도| 40° 이상"] = np.abs(q.latitude.to_numpy()) >= 40
        cats["|위도| 40° 미만"] = np.abs(q.latitude.to_numpy()) < 40
    for e, (a, b) in eras.items():
        cats[e] = (q.t.to_numpy() >= _day(a)) & (q.t.to_numpy() < _day(b))
    return cats


# ───────────────────────── 태풍 ─────────────────────────
def typhoon(period=("1980-01-01", "2020-06-30"), n_fake=1000, seed=cc.SEED, eras=ERAS, list_end=cc.DEV_LIST):
    lo, hi = _day(period[0]), _day(period[1]) + 1
    ib, _ = cc.load_ibtracs()
    q = _quakes(lo, hi, list_end)
    span = ib.groupby("SID").t.agg(["min", "max"])
    keep = span[(span["min"] - WIN >= lo) & (span["max"] + WIN < hi)]
    ib = ib[ib.SID.isin(keep.index)].reset_index(drop=True)
    sid_code, sids = pd.factorize(ib.SID)
    S = len(sids)
    # (지점, 지진) 300km 안 쌍 → (폭풍, 지진)마다 가장 가까운 지점
    tree = cc._tree(q.latitude, q.longitude)
    idx, dist = tree.query_radius(np.radians(ib[["LAT", "LON"]].to_numpy()), r=TC_RADIUS_KM / cc.R_EARTH, return_distance=True)
    n_per = np.array([len(i) for i in idx])
    pt = np.repeat(np.arange(len(ib)), n_per)
    qi = np.concatenate(idx).astype(np.int64)
    dk = np.concatenate(dist) * cc.R_EARTH
    pairs = pd.DataFrame({"s": sid_code[pt], "q": qi, "d": dk, "pt": pt})
    pairs = pairs.loc[pairs.groupby(["s", "q"]).d.idxmin()].reset_index(drop=True)
    pairs["tc"] = ib.t.to_numpy()[pairs.pt]
    pairs["wind"] = ib.wind.to_numpy()[pairs.pt]
    pairs["lag0"] = q.t.to_numpy()[pairs.q] - pairs.tc            # 지진 시각 − 기준점
    # 이동 후보 (0 = 실제) 중 어떤 경우에도 창에 들 수 없는 쌍은 버림
    shifts = np.r_[0.0, np.array(TC_SHIFT_YEARS) * 365.25]
    pairs = pairs[(pairs.lag0 >= -WIN - 5 * 365.25 - 1) & (pairs.lag0 <= WIN + 5 * 365.25 + 1)].reset_index(drop=True)
    cats = _categories(q, "tc", eras)
    pair_cats = {k: v[pairs.q.to_numpy()] for k, v in cats.items()}
    pair_cats["64노트 이상"] = pairs.wind.to_numpy() >= 64
    pair_cats["100km 이내"] = pairs.d.to_numpy() <= 100
    # 폭풍 × 이동 × 하위 그룹 × (전, 후) 집계와 전체의 날짜별 분포
    C = {k: np.zeros((S, len(shifts), 2)) for k in pair_cats}
    prof = np.zeros((S, len(shifts), len(LAGS)))
    s_arr = pairs.s.to_numpy()
    for j, sh in enumerate(shifts):
        lag = pairs.lag0.to_numpy() - sh
        before = (lag >= -WIN) & (lag <= -3)
        after = (lag >= 3) & (lag <= WIN)
        for k, m in pair_cats.items():
            C[k][:, j, 0] = np.bincount(s_arr[before & m], minlength=S)
            C[k][:, j, 1] = np.bincount(s_arr[after & m], minlength=S)
        li = np.floor(lag).astype(int)
        inwin = (li >= -WIN) & (li <= WIN)
        np.add.at(prof[:, j, :], (s_arr[inwin], li[inwin] + WIN), 1)
    # 가짜: 폭풍마다 옮긴 ±30일이 구간 안인 이동 중에서 무작위
    valid = np.array([[(keep.loc[s, "min"] + sh - WIN >= lo) and (keep.loc[s, "max"] + sh + WIN < hi) for sh in shifts[1:]] for s in sids])
    rng = np.random.default_rng(seed)
    choice = np.empty((n_fake, S), int)
    for s in range(S):
        opts = np.flatnonzero(valid[s]) + 1
        assert len(opts), f"폭풍 {sids[s]}: 구간 안으로 옮길 수 있는 이동이 없음"
        choice[:, s] = rng.choice(opts, size=n_fake)
    out = {"n_storms": S, "n_quakes": len(q), "n_pairs_window": None, "groups": {}}
    rows = np.arange(S)
    for k in C:
        obs = C[k][:, 0, :].sum(axis=0)
        fake = np.stack([C[k][rows, choice[b], :].sum(axis=0) for b in range(n_fake)])
        out["groups"][k] = {"before": obs[0], "after": obs[1], "ratio": _ratio(obs[1], obs[0]), "fake_ratio": _ratio(fake[:, 1], fake[:, 0])}
    out["profile_obs"] = prof[:, 0, :].sum(axis=0)
    out["profile_fake"] = np.stack([prof[rows, choice[b], :].sum(axis=0) for b in range(n_fake)])
    out["n_storms_with_pairs"] = int((C["전체"][:, 0, :].sum(axis=1) > 0).sum())
    return out


# ───────────────────────── 지자기 폭풍 ─────────────────────────
def geomagnetic(period=("1974-01-01", "2020-06-30"), n_fake=1000, seed=cc.SEED, eras=ERAS, list_end=cc.DEV_LIST):
    lo, hi = int(_day(period[0])), int(_day(period[1])) + 1
    N = hi - lo
    g = cc.load_gfz()
    on5, on7 = cc.storm_onsets(g)
    q = _quakes(lo, hi, list_end)
    qd = np.floor(q.t.to_numpy()).astype(int) - lo
    cats = _categories(q, "geo", eras)
    daily = {k: np.bincount(qd[m], minlength=N).astype(float) for k, m in cats.items()}
    cum = {k: np.r_[0.0, np.cumsum(v)] for k, v in daily.items()}
    rng = np.random.default_rng(seed)
    shifts = rng.integers(365, N - 365 + 1, size=n_fake)
    res = {}
    for name, on in [("Kp≥5", on5), ("Kp≥7", on7)]:
        d_all = g.day.to_numpy()[on].astype(int) - lo
        d_all = d_all[(d_all >= 0) & (d_all < N)]

        def counts(d):
            d = d[(d - WIN >= 0) & (d + WIN < N)]
            return d, {k: (c[d].sum() - c[d - WIN].sum(), c[d + WIN + 1].sum() - c[d + 1].sum()) for k, c in cum.items()}

        d_obs, obs = counts(d_all)
        gaps = np.diff(np.sort(d_obs))
        near = np.zeros(len(d_obs), bool)
        srt = np.sort(d_obs)
        near[1:] |= gaps <= WIN
        near[:-1] |= gaps <= WIN
        fakes = [counts((d_all + sh) % N) for sh in shifts]
        out = {"n_storms": len(d_obs), "n_overlap": int(near.sum()), "n_quakes": len(q), "groups": {}}
        for k in cum:
            fb = np.array([f[1][k][0] for f in fakes]); fa = np.array([f[1][k][1] for f in fakes])
            out["groups"][k] = {"before": obs[k][0], "after": obs[k][1], "ratio": _ratio(obs[k][1], obs[k][0]), "fake_ratio": _ratio(fa, fb)}
        prof = lambda d: np.array([daily["전체"][d + L].sum() for L in LAGS])
        out["profile_obs"] = prof(d_obs)
        out["profile_fake"] = np.stack([prof(f[0]) for f in fakes])
        out["fake_n_storms"] = np.array([len(f[0]) for f in fakes])
        res[name] = out
    return res


def run(n_fake=1000, rerun=False, log=print):
    files = [cc.DATA / "m50_declustered_1970.parquet", cc.GK_CUTOFFS, cc.DATA / "gfz/Kp_ap_Ap_SN_F107_since_1932.txt", cc.IBTRACS_SLIM]
    key = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n") + Path(cc.__file__).read_bytes().replace(b"\r\n", b"\n")
                         + repr([(f.name, f.stat().st_size) for f in files] + [n_fake]).encode()).hexdigest()[:16]
    if not rerun and CACHE.exists():
        cache = pickle.loads(CACHE.read_bytes())
        if cache.get("key") == key:
            return cache
    import time
    t0 = time.time()
    res = {"key": key, "태풍": typhoon(n_fake=n_fake, list_end=cc.DEV_LIST)}
    log(f"  태풍 {time.time() - t0:.0f}초")
    res.update(geomagnetic(n_fake=n_fake, list_end=cc.DEV_LIST))
    log(f"  지자기 폭풍 {time.time() - t0:.0f}초")
    CACHE.write_bytes(pickle.dumps(res))
    return res
