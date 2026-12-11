# 외부 요인과 지진 발생의 상관관계 분석

코드와 데이터: https://github.com/rainstone99/SMU-ML_Project_dataset

**노트북과 이 저장소를 함께 쓰는 방법**: 보고서 노트북(`earthquake_external_factors.ipynb`)은 LMS에 따로 냈고, 코드·데이터는 이 저장소에 있습니다. 노트북은 실행하는 현재 폴더에서 `data/`·`scripts/`·`requirements.txt`를 찾습니다. 그래서 어느 경우든 노트북을 저장소 폴더 맨 위(이 README.md와 같은 곳)에 두고, 그 폴더에서 실행합니다.

- **저장소 파일을 받은 경우**(ZIP 등): 압축을 푼 폴더(GitHub에서 받은 ZIP이면 `SMU-ML_Project_dataset-main/`) 맨 위에 노트북을 넣고 실행합니다. `.git` 폴더가 없어도 됩니다.
- **저장소 링크만 있는 경우**: `git clone https://github.com/rainstone99/SMU-ML_Project_dataset.git project`로 받거나, ZIP(https://github.com/rainstone99/SMU-ML_Project_dataset/archive/refs/heads/main.zip)을 받아 푼 뒤 위와 같이 합니다. 실행하지 않고 읽기만 한다면, 노트북이 쓰는 코드는 `scripts/`, 저장된 결과는 `data/processed/`에 있습니다(5절 폴더 구조).

머신러닝 기말 과제입니다. 기상·지자기·태양 활동 같은 외부 요인이 전 세계 M5.0 이상 독립 지진의 발생과 관련이 있는지를, 사례-교차 설계(같은 장소의 다른 시점과 비교)와 분류 모델(로지스틱 회귀, 랜덤 포레스트, 그래디언트 부스팅)로 판정합니다. 보고서는 노트북 `earthquake_external_factors.ipynb`이며, LMS에 따로 제출했고 이 저장소에는 없습니다.

## 1. 결과 요약

판정은 1974~2020년 상반기의 전 세계 M5.0 이상 독립 지진으로 내렸고, 2021년 이후는 재확인만 했습니다. 관련성은 인과를 뜻하지 않습니다.

- **관련 있음**: 최근 지진 활동(오즈비 1.465). 외부 요인이 아니라 방법이 실제로 있는 관련성을 잡아내는지 보는 양성 대조입니다.
- **관련 없음 — ±5%를 넘는 효과는 확인되지 않음**: 기압·강수, Kp, Kp≥7 폭풍, 태양 활동(F10.7·흑점 수), 하루 중 시각.
- **판단 불가 — 약 −10~+7%의 효과를 배제하지 못함**: 직전 온대 저기압, 직전 태풍, 태풍 전후, Kp≥5 폭풍, 계절. 이유는 요인마다 다릅니다. 직전 태풍은 드문 노출(전체의 10% 미만), 직전 온대 저기압은 노출이 10%를 넘지만 같은 묶음 안에서 값이 갈리는 묶음이 적음, 태풍 전후는 지진-태풍 쌍이 적음, Kp≥5는 노출이 너무 흔함(약 86%), 계절은 신뢰구간 상한(1.054)이 기준 1.05에 걸쳤습니다.
- **분류 모델**: 최종 모델(그래디언트 부스팅)의 AUC는 개발 구간 0.559, 최종 확인 구간 0.582입니다. 구별력은 대부분 최근 지진 활동에서 나오며, 지진 예측에 쓸 수준은 아닙니다.
- **최종 확인 구간 재확인**: 17개 중 2개(기압 변화, 흑점 수 편차)가 개발 구간 값과 어긋났습니다. 판정은 미리 정한 대로 바꾸지 않았습니다. 최종 확인 구간 값은 누수를 두 번(라벨 정의, 계절 흔적) 고친 뒤 다시 평가한 3차 결과입니다(노트북 5-8절).

## 2. 환경 준비

**Python 3.12 이상**이 필요합니다(3.11에서는 고정한 버전이 설치되지 않습니다). Python 3.12(리눅스)와 3.13(Windows)에서 실행을 확인했습니다. **`requirements.txt`에 적힌 버전 그대로 설치하세요.** `data/processed/`의 결과 파일(`.pkl`)은 이 버전(특히 pandas·scikit-learn)으로 저장되어, 다른 버전에서는 열리지 않거나 숫자가 달라질 수 있습니다. 노트북 첫 코드 셀이 pandas·scikit-learn 버전을 확인하고, 다르면 설치 방법을 알려 주고 멈춥니다.

```bash
git clone https://github.com/rainstone99/SMU-ML_Project_dataset.git project
cd project
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Google Colab**에서는 LMS에서 받은 노트북(`earthquake_external_factors.ipynb`)을 Colab에 업로드해 연 뒤, 맨 위에 새 셀을 만들어 아래를 실행하세요. 저장소 전체(코드·자료)를 `/content/project`로 받습니다.

```python
!git clone https://github.com/rainstone99/SMU-ML_Project_dataset.git /content/project
%cd /content/project
!pip install -r requirements.txt
!apt-get -qq install -y fonts-nanum      # 그림의 한글 글꼴
!rm -rf ~/.cache/matplotlib              # 글꼴 목록을 새로 읽게 함
```

그다음 **런타임을 다시 시작**(메뉴 런타임 → 세션 다시 시작)하세요. 다시 시작하지 않으면 이미 불러온 옛 버전의 pandas와 옛 글꼴 목록이 그대로 쓰입니다. 다시 시작한 뒤에는 `%cd /content/project`만 다시 실행하고, 그 아래의 노트북 셀을 처음부터 실행하세요. 노트북은 `/content/project` 아래의 `data/`·`scripts/`를 찾아 씁니다.

## 3. 실행

1. (선택) 큰 원본 자료를 받습니다: `sh scripts/download_large.sh` (NCEP 일평균 약 1GB, IBTrACS 원본 약 145MB). Windows라면 Git Bash나 WSL에서 실행하세요. 받지 않아도 노트북은 끝까지 실행됩니다(아래 4절).
2. LMS에서 받은 `earthquake_external_factors.ipynb`를 이 저장소 폴더 맨 위(`README.md`·`requirements.txt`와 같은 곳)에 넣고, 그 폴더에서 처음부터 끝까지 실행합니다. 노트북은 실행하는 폴더에서 `data/`·`scripts/`·`requirements.txt`를 찾습니다.
   GitHub에서 ZIP으로 받은 폴더(`.git` 없음)에서도 그대로 실행됩니다.

- **걸리는 시간** (이 컴퓨터에서 잰 값, Windows, 동시에 쓰는 코어 2개):
  - 기상 원본이 없을 때: 노트북 약 6분, 패키지 설치 약 5분(새 폴더에 clone해 새 가상환경에서 실행).
  - 기상 원본이 있을 때: 노트북 약 6분. 기상 원본으로 2-7·2-8절 표와 3-5절 E1 누수 점검을 다시 계산합니다. 다른 작업과 함께 돌렸을 때는 30분 넘게 걸린 적도 있습니다.
- **난수 시드**: 42 (노트북과 스크립트 모두).
- **`RUN_HEAVY`** (노트북 첫 코드 셀): 기본값 `False`는 오래 걸리는 계산(부트스트랩·순열·가짜 폭풍 1,000회 등)을 `data/processed/`의 저장된 결과에서 읽습니다. `True`로 바꾸면 이 계산들을 다시 합니다(이번 제출용 실행에서는 시간을 재지 않았습니다).
- **최종 확인 구간 평가(5-8절)는 저장된 결과만 읽습니다.** 모든 선택을 마친 뒤 `scripts/final_eval.py`로 계산해 `data/processed/final_eval_run3.pkl`에 저장했고, 노트북은 어떤 경우에도 다시 계산하지 않습니다. 이 결과는 라벨 정의 누수와 계절 흔적 누수를 고친 뒤 다시 평가한 것(3차)이고, 고치기 전 결과(`final_eval_run1.pkl`·`final_eval_run2.pkl`)는 5-8절에서 비교에만 씁니다. 평가 계획(특성·설정·검정·자료 등)이 저장된 것과 다르면 멈추고, 코드 파일만 다르면 안내만 출력하고 읽습니다.
- 5-7절 설계 실수 비교도 메모리를 아끼려고 노트북 밖에서 계산했습니다(`python scripts/wrong_designs.py`, 기상 원본 필요, 약 40분). 노트북은 저장된 결과만 읽습니다.
- 가짜 사례 세트로 하는 참고 확인 두 가지도 노트북 밖에서 계산했습니다. 4-2절 누수 점검 (6) 뒤의 로지스틱 확인(`scripts/fake_logit_check.py`)과 4-3절의 E1 확인(`scripts/fake_e1_check.py`)이며, 기상 원본이 필요하고 각각 약 3~4분 걸립니다. 노트북은 저장된 결과만 읽습니다.

## 4. 데이터

**원본 데이터 4종**

| 자료 | 내려받는 주소 | 받은 범위·날짜 | 저장소 포함 여부 | 이용 조건 |
|---|---|---|---|---|
| USGS ANSS ComCat 지진 목록 (M4.5 이상) | https://earthquake.usgs.gov/fdsnws/event/1/ (검색 페이지 https://earthquake.usgs.gov/earthquakes/search/) | 1970-01-01~2026-11-24, 296,930건. 2026-11-24·12-02 수집 | 포함 (`data/usgs_m45_1970_2026.parquet`) | 미국 정부(USGS) 자료, 공개. 출처 표기 |
| GFZ 지자기·태양 지수 (Kp·ap·Ap·흑점 수·F10.7) | https://kp.gfz.de/en/data ("Kp, ap, Ap, SN and F10.7 since 1932") | 1932-01-01~2026-11-23. 2026-12-06 저장소에 넣음 | 포함 (`data/gfz/Kp_ap_Ap_SN_F107_since_1932.txt`) | CC BY 4.0. 흑점 수만 CC BY-NC 4.0(SILSO) — 파일 머리에 적힌 조건 |
| NCEP/NCAR 재분석 1 일평균 (해면기압·강수율) | https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis.dailyavgs/ (안내 https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html) | 1972-01-01~2026-03-17(생산 종료), 110개 파일 약 1GB. 2026-12-06 받음 | 포함하지 않음 — `sh scripts/download_large.sh`. 진앙별 기상 값과 노트북이 쓰는 표는 `data/processed/`에 포함 | NOAA PSL 제공, 출처 표기 요청(아래 6절 문구) |
| IBTrACS v04r01 태풍 경로 (1980년 이후) | https://www.ncei.noaa.gov/products/international-best-track-archive (원본 CSV는 `scripts/download_large.sh`의 주소) | 자료 끝 2026-11-24 06:00 UTC, 원본 약 145MB. 2026-12-06 12:26(한국 시간) 받음 | 원본은 포함하지 않음. 필요한 열만 줄인 `data/ibtracs_since1980_slim.parquet`(312,498행) 포함 | NOAA NCEI 제공, 인용 요청(Knapp et al. 2010) |

**저장소에 든 파생 파일**

| 파일 | 내용 |
|---|---|
| `data/m50_declustered_1970.parquet` | M5.0 이상 92,123건 + Gardner-Knopoff 결과(`cluster_id`, `is_mainshock`) |
| `data/ibtracs_since1980_slim.parquet` | IBTrACS 원본에서 필요한 열만 |
| `data/processed/` | 사례·대조 자료(`cc_*.parquet`)와 노트북이 읽는 결과·캐시 36개(최종 평가 `final_eval_run3.pkl`과 고치기 전 결과 `final_eval_run1.pkl`·`final_eval_run2.pkl` 포함, 합계 약 120MB) |

**원본이 없을 때 노트북의 동작**

| 없는 원본 | 노트북의 동작 |
|---|---|
| NCEP (`data/ncep/`) | 2-1·2-7·2-8절의 기상 표는 저장본을 읽습니다. 3-5절 누수 점검 중 E1(기상) 부분은 저장된 점검 결과를 읽고, 정답 미사용 점검은 E1을 빼고 합니다. 가짜 사례 시험도 저장된 결과를 읽습니다. 나머지 숫자는 원본이 있을 때와 같습니다. |
| IBTrACS 원본 (`data/ibtracs/`) | 쓰지 않습니다(`ibtracs_since1980_slim.parquet`를 씀). |

USGS 목록을 처음부터 다시 만들려면:

```bash
mkdir -p data/usgs_chunks
python scripts/fetch_usgs.py data/usgs_chunks
python scripts/merge_usgs.py data/usgs_chunks data/usgs_m45_1970_2026.parquet
python scripts/decluster_gk.py data/usgs_m45_1970_2026.parquet 5.0 data/m50_declustered_1970.parquet
```

## 5. 폴더 구조

```
README.md          이 파일 (LMS에 함께 제출한 README.md와 같은 내용)
requirements.txt   패키지 버전 (이 버전 그대로 설치)
(노트북)           earthquake_external_factors.ipynb — LMS에 별도 제출(이 저장소에는 없음), 실행할 때 이 폴더 맨 위에 넣음
scripts/           노트북이 쓰는 코드: 사례·대조와 특성(casecross.py), 판정 계산(analysis.py),
                   폭풍 전후 비교(storm_compare.py), 가짜 사례 시험(fake_case_test.py, fake_e1_check.py,
                   fake_logit_check.py),
                   설계 실수 비교(wrong_designs.py), 최종 평가(final_eval.py)
                   자료 받기·다시 만들기: download_large.sh, fetch_usgs.py, merge_usgs.py, decluster_gk.py,
                   decluster_cutoffs.py(기준일별 지진 목록의 디클러스터링)
                   power_check.py: 설계 단계의 검정력 어림 스크립트, 1-5절 태풍 전후 집계(후 1,255 / 전 1,263)의 출처,
                   실행하려면 IBTrACS 원본 필요(download_large.sh)
data/              지진 목록·지자기 지수·태풍 경로(줄인 사본)와 결과(data/processed/)
```

스크립트 주석의 "04 §…"는 설계 문서(`docs/04_모델계획서.md`)의 절 번호입니다. 제출용 저장소에는 `docs/`를 넣지 않았고, 설계 내용은 노트북 1~5절에 있습니다.

노트북과 커밋 메시지에 나오는 메인·개발 저장소의 커밋 번호(예: a3f100e)는 비공개 개발용 저장소의 번호입니다. 1·2차 최종 평가 때의 제출본은 이 저장소의 커밋 33587e4(1차)·223c676(2차)에 있습니다. 두 커밋에는 그때의 노트북(`notebook/earthquake_external_factors.ipynb`)이 들어 있으며, 노트북 4-2·5-6절의 옛 값(비교 열)은 이 노트북들에서 옮겨 적었습니다.

## 6. 데이터 출처

- U.S. Geological Survey, ANSS Comprehensive Earthquake Catalog (ComCat)
- Matzka, J. et al. (2021). *Space Weather*. doi:10.1029/2020sw002641 (GFZ Kp, CC BY 4.0; 흑점 수 SILSO, CC BY-NC 4.0)
- Kalnay, E. et al. (1996). *BAMS*. doi:10.1175/1520-0477(1996)077<0437:TNYRP>2.0.CO;2 — NCEP-NCAR Reanalysis 1 data provided by the NOAA PSL, Boulder, Colorado, USA
- Knapp, K. R. et al. (2010). *BAMS*. doi:10.1175/2009bams2755.1 (IBTrACS v04r01)
