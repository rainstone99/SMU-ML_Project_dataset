"""기준일별 Gardner-Knopoff 디클러스터링 (2026-12-09, 라벨 정의 누수 수정).

어떤 평가에서든 학습 자료의 정답(누가 독립 지진인가)과 대조 자격은 그 시험 구간이 시작되기 전의 지진 목록만으로 정한다.
디클러스터링은 창이 앞뒤로 대칭이라(M6.0 약 500일, M8 약 1,000일), 목록 전체로 계산하면 기준일 뒤의 큰 지진이
기준일 앞 2~5년의 정답을 바꾼다. 그래서 기준일(casecross.LABEL_CUTOFFS)마다 M5.0 이상 목록을 그날 전 지진만 남기고
scripts/decluster_gk.py와 같은 계산을 다시 한다.

결과: data/processed/gk_cutoffs.parquet (list_end, id, is_mainshock, cluster_id) — casecross.load_catalogs(list_end)가 읽음.
전체 목록은 저장된 data/m50_declustered_1970.parquet를 그대로 쓰고, 여기서 다시 계산해 같은지 확인한다(assert).
지진은 저장된 파일의 순서(시각 순)를 그대로 따른다(같은 시각이 있으면 원래 계산과 같은 순서가 되도록 stable 정렬).

실행: python scripts/decluster_cutoffs.py   (약 20초)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import casecross as cc  # noqa: E402


def decluster(df):
    """scripts/decluster_gk.py와 같은 계산: 큰 지진부터, 아직 묶이지 않은 지진 중 그 창(앞뒤 T일, 거리 L) 안의 같거나 작은 지진을 묶음.
    df: M5.0 이상(시각 순). 반환: id를 색인으로 is_mainshock, cluster_id(그 군집 본진의 id)."""
    df = df.sort_values("time", kind="stable").reset_index(drop=True)
    t = (df.time - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().values / 86400.0
    lat, lon, m = np.radians(df.latitude.values), np.radians(df.longitude.values), df.mag.values
    L, T = cc.gk_window(m)
    cluster = -np.ones(len(df), int)
    for i in np.argsort(-m, kind="stable"):
        if cluster[i] >= 0:
            continue
        cluster[i] = i
        j = np.arange(np.searchsorted(t, t[i] - T[i]), np.searchsorted(t, t[i] + T[i], "right"))
        j = j[cluster[j] < 0]
        if len(j) == 0:
            continue
        d = 6371 * 2 * np.arcsin(np.sqrt(np.sin((lat[j] - lat[i]) / 2) ** 2
                                         + np.cos(lat[i]) * np.cos(lat[j]) * np.sin((lon[j] - lon[i]) / 2) ** 2))
        cluster[j[(d <= L[i]) & (m[j] <= m[i])]] = i
    ids = df.id.to_numpy()
    return pd.DataFrame({"is_mainshock": cluster == np.arange(len(df)), "cluster_id": ids[cluster]}, index=pd.Index(ids, name="id"))


def main(log=print):
    t0 = time.time()
    m5 = pd.read_parquet(cc.DATA / "m50_declustered_1970.parquet", columns=["id", "time", "latitude", "longitude", "mag", "is_mainshock", "cluster_id"])
    full = decluster(m5).reindex(m5.id)
    assert (full.is_mainshock.to_numpy() == m5.is_mainshock.to_numpy()).all() and \
           (full.cluster_id.astype(str).to_numpy() == m5.cluster_id.astype(str).to_numpy()).all(), "전체 목록으로 다시 계산한 결과가 저장된 파일과 다름"
    log(f"전체 목록 {len(m5):,}건: 다시 계산한 결과 = 저장된 결과 (is_mainshock·cluster_id)")
    stored = m5.set_index("id")
    out = []
    for c in cc.LABEL_CUTOFFS:
        sub = m5[m5.time < pd.Timestamp(c, tz="UTC")]
        r = decluster(sub).reset_index()
        out.append(r.assign(list_end=c)[["list_end", "id", "is_mainshock", "cluster_id"]])
        # 사례 후보(1974년 이후 독립 지진)가 전체 목록과 다른 수: 빠짐 = 전체 목록으로는 사례인데 이 목록으로는 여진·전진, 생김 = 반대
        old = stored.is_mainshock.reindex(r.id).to_numpy()
        after74 = (stored.time.reindex(r.id) >= cc.CASE_START).to_numpy()
        lost, new = int((old & ~r.is_mainshock.to_numpy() & after74).sum()), int((~old & r.is_mainshock.to_numpy() & after74).sum())
        log(f"  {c} 전 목록 {len(sub):,}건: 독립 지진 {int(r.is_mainshock.sum()):,}건, 전체 목록과 다른 사례 후보 {lost + new}건 (빠짐 {lost}, 생김 {new})")
    res = pd.concat(out, ignore_index=True)
    res["list_end"] = res.list_end.astype(str)
    res["cluster_id"] = res.cluster_id.astype(str)
    res.to_parquet(cc.GK_CUTOFFS, index=False)
    log(f"저장: {cc.GK_CUTOFFS} ({len(res):,}행, {cc.GK_CUTOFFS.stat().st_size / 1e6:.1f}MB), {time.time() - t0:.0f}초")
    return res


if __name__ == "__main__":
    main()
