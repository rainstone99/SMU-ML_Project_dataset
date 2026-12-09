# Gardner-Knopoff (1974) window declustering, symmetric foreshock window
import sys, numpy as np, pandas as pd
df = pd.read_parquet(sys.argv[1]); mmin = float(sys.argv[2])
df = df[df.mag >= mmin].sort_values("time").reset_index(drop=True)
t = (df.time - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().values / 86400.0
lat = np.radians(df.latitude.values); lon = np.radians(df.longitude.values); m = df.mag.values
def win(M):
    L = 10 ** (0.1238 * M + 0.983)
    T = np.where(M >= 6.5, 10 ** (0.032 * M + 2.7389), 10 ** (0.5409 * M - 0.547))
    return L, T
L, T = win(m)
cluster = -np.ones(len(df), int)
order = np.argsort(-m, kind="stable")
for i in order:
    if cluster[i] >= 0: continue
    cluster[i] = i
    lo, hi = np.searchsorted(t, t[i] - T[i]), np.searchsorted(t, t[i] + T[i], "right")
    j = np.arange(lo, hi); j = j[(cluster[j] < 0)]
    if len(j) == 0: continue
    d = 6371 * 2 * np.arcsin(np.sqrt(np.sin((lat[j]-lat[i])/2)**2 + np.cos(lat[i])*np.cos(lat[j])*np.sin((lon[j]-lon[i])/2)**2))
    j = j[(d <= L[i]) & (m[j] <= m[i])]
    cluster[j] = i

df["cluster_id"] = df.id.values[cluster]
df["is_mainshock"] = (cluster == np.arange(len(df)))
df.to_parquet(sys.argv[3])
ms = df[df.is_mainshock]
print(f"M>={mmin}: events {len(df)}, mainshocks {len(ms)} ({len(ms)/len(df):.1%})")
y = ms.time.dt.year
print("mainshocks by decade:", ms.groupby((y//10)*10).size().to_dict())
print("depth classes:", pd.cut(ms.depth, [-10,70,300,800], labels=["shallow<70","mid70-300","deep>300"]).value_counts().to_dict())
print("final holdout (2021+):", (y>=2021).sum())
big = df[(df.mag>=8.8)]
for _, r in big.iterrows():
    print(r.time.date(), r.mag, "cluster size", (df.cluster_id==r.id).sum())
