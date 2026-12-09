import sys, glob, pandas as pd, numpy as np
fs = sorted(glob.glob(sys.argv[1] + "/*.csv"))
df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
print("raw rows", len(df), "dup ids", df.id.duplicated().sum())
df = df.drop_duplicates("id")
df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")
df = df.sort_values("time").reset_index(drop=True)
print("range", df.time.min(), df.time.max())
print("types", df.type.value_counts().to_dict())
print("status", df.status.value_counts().to_dict())
print("missing depth", df.depth.isna().sum(), " missing mag", df.mag.isna().sum())
y = df.time.dt.year
print("yearly min/max:", y.value_counts().sort_index().agg(['min','max']).to_dict())
print(y.value_counts().sort_index().to_string())
mt = df.magType.str.lower()
print("magType top", mt.value_counts().head(10).to_dict())
# Mc: max curvature + 0.2, per 5y
def mc(m):
    vc = np.round(m,1).value_counts().sort_index(); return round(vc.idxmax()+0.2,1)
print(df.groupby((y//5)*5).mag.agg(['size', mc]).to_string())
# 2011 Tohoku
t = df[(df.time>'2011-03-11')&(df.time<'2011-03-12')&(df.mag>=8.5)]
print(t[['time','latitude','longitude','depth','mag','magType']].to_string())
df.to_parquet(sys.argv[2])
print("saved", len(df))
