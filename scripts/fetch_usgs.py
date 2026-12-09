import sys, time, os, urllib.request, urllib.parse
from datetime import date
out = sys.argv[1]
base = "https://earthquake.usgs.gov/fdsnws/event/1/"
def url(kind, s, e):
    q = dict(starttime=s, endtime=e, minmagnitude=4.5, eventtype="earthquake", orderby="time-asc")
    if kind == "query": q["format"] = "csv"
    return base + kind + "?" + urllib.parse.urlencode(q)
def get(u, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(u, timeout=120) as r: return r.read()
        except Exception as ex:
            print("retry", i, ex, flush=True); time.sleep(5*(i+1))
    raise SystemExit("failed " + u)
chunks = []
for y in range(1970, 2027):
    chunks += [(f"{y}-01-01", f"{y}-07-01"), (f"{y}-07-01", f"{y+1}-01-01")]
total = 0
for s, e in chunks:
    if s > "2026-11-25": break
    fn = os.path.join(out, f"{s}.csv")
    n = int(get(url("count", s, e)).decode().strip())
    if n >= 20000: raise SystemExit(f"chunk too big {s} {n}")
    if not os.path.exists(fn):
        data = get(url("query", s, e))
        open(fn, "wb").write(data)
    rows = open(fn, "rb").read().count(b"\n") - 1
    total += rows
    flag = "" if rows == n else f"  MISMATCH count={n}"
    print(s, rows, flag, flush=True)
print("TOTAL", total)
