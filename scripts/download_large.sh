#!/bin/sh
# 큰 원본 자료 내려받기 (프로젝트 폴더 맨 위에서 실행: sh scripts/download_large.sh)
# NCEP/NCAR 재분석 1 일평균 110개 파일(약 1GB) + IBTrACS 태풍 경로(약 145MB)
set -e
mkdir -p data/ncep data/ibtracs

# PSL 서버는 기본 curl 사용자 에이전트를 거부하므로 -A 지정
for y in $(seq 1972 2026); do
  for f in "surface/slp.$y.nc" "surface_gauss/prate.sfc.gauss.$y.nc"; do
    out="data/ncep/$(basename "$f")"
    if [ ! -s "$out" ]; then
      echo "NCEP $f"
      curl -s --retry 3 -A "Mozilla/5.0" -o "$out" \
        "https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis.dailyavgs/$f"
    fi
  done
done

if [ ! -s data/ibtracs/ibtracs_since1980.csv ]; then
  echo "IBTrACS"
  curl -s --retry 3 -o data/ibtracs/ibtracs_since1980.csv \
    "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.since1980.list.v04r01.csv"
fi

echo "NCEP 파일 수: $(ls data/ncep/*.nc | wc -l) (110개여야 함)"
ls -lh data/ibtracs/
