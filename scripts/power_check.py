# Approximate precision / minimal detectable effect for the planned tests
import numpy as np, pandas as pd
from sklearn.neighbors import BallTree
eq = pd.read_parquet("data/m50_declustered_1970.parquet"); ms = eq[eq.is_mainshock].copy()
N_all = len(ms); N_dev = (ms.time.dt.year <= 2020).sum()
cols='Y M D days days_m Bsr dB Kp1 Kp2 Kp3 Kp4 Kp5 Kp6 Kp7 Kp8 ap1 ap2 ap3 ap4 ap5 ap6 ap7 ap8 Ap SN F107obs F107adj Dflag'.split()
g=pd.read_csv("data/gfz/Kp_ap_Ap_SN_F107_since_1932.txt",comment='#',sep=r'\s+',names=cols); g=g[g.Y>=1973]
kpmax=g[[f'Kp{i}' for i in range(1,9)]].max(axis=1)
p5=(kpmax>=5).mean(); p7=(kpmax>=7).mean()
storm=(kpmax>=5).values; quiet=np.r_[[False]*3,[not storm[i-3:i].any() for i in range(3,len(storm))]]
onsets5=(storm & quiet).sum(); onsets7=((kpmax>=7).values & quiet).sum()
m=5
def se_bin(N,p): return np.sqrt((m+1)/(m*N*p*(1-p)))
def se_cont(N): return np.sqrt((m+1)/(m*N))
print(f"cases: all {N_all}, development(<=2020) {N_dev}; weather sample 10000")
print(f"Kp>=5 day share {p5:.3f}, Kp>=7 {p7:.4f}; clean onsets Kp>=5 {onsets5}, Kp>=7 {onsets7}")
rows=[("continuous, per 1 SD", N_dev, None), ("Kp>=5 day (binary)", N_dev, p5), ("Kp>=7 day (binary)", N_dev, p7),
      ("weather sample, per 1 SD", 10000, None), ("weather sample, binary p=0.10", 10000, 0.10), ("weather sample, binary p=0.02", 10000, 0.02)]
print(f"{'exposure':32s} {'N':>6} {'SE(logOR)':>9} {'95%CI if OR=1':>16} {'MDE80%':>7}")
for name,N,p in rows:
    se = se_cont(N) if p is None else se_bin(N,p)
    print(f"{name:32s} {N:6d} {se:9.4f}   [{np.exp(-1.96*se):.3f},{np.exp(1.96*se):.3f}] {np.exp(2.8*se):7.3f}")
# S analysis: typhoon-quake pairs in +-30 days, 300 km (approximate count)
ib=pd.read_csv("data/ibtracs/ibtracs_since1980.csv", skiprows=[1], keep_default_na=False, na_values=[" ",""],
               usecols=["SID","ISO_TIME","LAT","LON","WMO_WIND","USA_WIND","TRACK_TYPE"], low_memory=False)
for c in ["LAT","LON","WMO_WIND","USA_WIND"]: ib[c]=pd.to_numeric(ib[c],errors="coerce")
ib=ib[(ib.TRACK_TYPE=="main") & (ib.WMO_WIND.fillna(ib.USA_WIND)>=34)].copy()
ib["t"]=pd.to_datetime(ib.ISO_TIME, utc=True)
q=ms[ms.time>="1980-01-01"]; shallow=q[q.depth<70]
tree=BallTree(np.radians(ib[["LAT","LON"]].values), metric="haversine")
def pairs(qq):
    idx=tree.query_radius(np.radians(qq[["latitude","longitude"]].values), r=300/6371)
    bef=aft=0; tq=qq.time.values
    tib=ib.t.values; sid=ib.SID.values
    for k,ii in enumerate(idx):
        if len(ii)==0: continue
        # closest-approach time per storm = time of nearest point; approximate with min |dt| per storm
        df=pd.DataFrame({"sid":sid[ii],"dt":(tq[k]-tib[ii])/np.timedelta64(1,"D")})
        d=df.loc[df.dt.abs().groupby(df.sid).idxmin(),"dt"].values
        aft+=((d>=3)&(d<=30)).sum(); bef+=((d<=-3)&(d>=-30)).sum()
    return bef,aft
for name,qq in [("all depths",q),("shallow<70km",shallow)]:
    b,a=pairs(qq); se=np.sqrt(1/a+1/b)
    print(f"S typhoon {name}: quakes 3-30 d AFTER storm {a}, BEFORE {b}; SE(log ratio)={se:.3f} -> 95%CI if ratio=1 [{np.exp(-1.96*se):.3f},{np.exp(1.96*se):.3f}], MDE80% {np.exp(2.8*se):.3f}")
