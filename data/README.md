# Datasets

> ⚠️ **Content warning**: HateXplain과 HateCheck에는 혐오 표현과 모욕적인 표현이 포함되어 있습니다. 결과 파일, figure, 발표 자료에 원문을 그대로 노출하지 마세요.

이 문서는 데이터 출처, 라이선스, 다운로드 방법, 그리고 원시 데이터를 직접 점검한 결과(2026-11-28)를 정리합니다. 데이터 처리 계획은 [docs/PHASE_A.md §3](../docs/PHASE_A.md#3-dataset-preparation)을 참고하세요.

## 1. 다운로드

```bash
uv run python scripts/download_data.py              # 전체
uv run python scripts/download_data.py hatexplain   # 일부만
```

- 모든 파일은 **고정 revision**에서 내려받으며, SHA-256 checksum이 일치하지 않으면 중단합니다. 따라서 팀원 모두가 같은 바이트의 데이터를 사용합니다.
- 결과는 `data/raw/<dataset>/`에 저장되며, `data/raw/`는 git에 커밋하지 않습니다.
- 전체 용량은 약 19 MB입니다. `hurtlex`는 벤치마크가 아니라 feature 추출용 사전입니다.

## 2. 출처와 라이선스

| Dataset | 출처 (고정 revision) | 라이선스 | 받는 파일 |
| --- | --- | --- | --- |
| OneStopEnglish | [nishkalavallabhi/OneStopEnglishCorpus](https://github.com/nishkalavallabhi/OneStopEnglishCorpus) @ `37f8db3` | CC BY-SA 4.0 | `Texts-SeparatedByReadingLevel/`, README, LICENSE |
| HateXplain | [hate-alert/HateXplain](https://github.com/hate-alert/HateXplain) @ `01d7422` | 저장소: MIT / HF dataset card: CC BY 4.0 (불일치, 아래 참고) | `Data/dataset.json`, `Data/post_id_divisions.json`, `Data/README.md` |
| HateCheck | [paul-rottger/hatecheck-data](https://github.com/paul-rottger/hatecheck-data) @ `3490854` | CC BY 4.0 | `test_suite_cases.csv`, README |
| UNFAIR-ToS | HF [coastalcph/lex_glue](https://huggingface.co/datasets/coastalcph/lex_glue) `unfair_tos` @ `c23fdff` | CC BY 4.0 | `train/validation/test.parquet` |
| *(사전)* HurtLex v1.2 영어 | [valeriobasile/hurtlex](https://github.com/valeriobasile/hurtlex) @ `d4d5cf1` | **CC BY-NC-SA 4.0** (비상업적 연구 용도) | `lexica/EN/1.2/hurtlex_EN.tsv` — HateXplain feature용 ([PHASE_A §4.10](../docs/PHASE_A.md#410-feature-spec-v0-선정-결과)) |

**출처 선택 이유**

- **OneStopEnglish**: HF에 올라온 버전(`SetFit/onestop_english` 등)에는 기사 ID가 없어 같은 기사의 세 버전을 묶는 그룹 split을 만들 수 없습니다. 따라서 원 저장소를 사용합니다.
- **HateXplain**: HF 버전(`Hate-speech-CNERG/hatexplain`)은 loading script(`hatexplain.py`)만 제공하므로 `datasets` 5.x로 읽을 수 없습니다. 또한 원 저장소에는 공식 split 파일이 함께 들어 있습니다.

**라이선스 메모**: 모든 데이터는 연구 목적으로만 사용하며, 이 저장소를 통해 재배포하지 않습니다. HateXplain의 라이선스 표기는 GitHub 저장소(MIT)와 HF dataset card(CC BY 4.0)가 서로 다르므로, 논문에서 인용할 때 확인이 필요합니다. (`TODO`)

## 3. 점검 결과

### 3.1 OneStopEnglish

| 항목 | 확인 결과 |
| --- | --- |
| 규모 | 기사 189개 × 3수준(Elementary, Intermediate, Advanced) = 텍스트 567개 |
| 파일명 규칙 | `<기사명>-ele.txt`, `-int.txt`, `-adv.txt`. 기사명이 세 수준에서 모두 일치하므로 **기사명을 `group_id`로 사용**할 수 있음 |
| 공식 split | 없음 → 기사 단위 그룹 split 필요 |
| 인코딩 | 대부분 UTF-8 (BOM 포함). `Int-Txt/Int-Txt/WNL Ships noise-int.txt` 1개만 cp1252 → UTF-8 실패 시 cp1252로 읽어야 함 |

> ⚠️ **Intermediate 파일이 두 벌 존재합니다. 반드시 `Int-Txt/Int-Txt/`(중첩 폴더)를 사용하세요.**
>
> | 버전 | 첫 줄 | 곡선 따옴표·대시·아포스트로피 | Ele·Adv와 형식 일치 |
> | --- | --- | --- | --- |
> | `Int-Txt/*.txt` (바깥) | 189개 모두 `"Intermediate"` | 전부 제거됨 | ❌ |
> | `Int-Txt/Int-Txt/*.txt` (중첩) | 본문 | 유지됨 | ✅ |
>
> 바깥 버전을 쓰면 수준 표기 줄이나 문장부호 비율만으로 Intermediate를 구분할 수 있게 되어, feature가 텍스트 난이도가 아니라 **파일 포맷 차이를 학습하는 label leakage**가 발생합니다.

### 3.2 HateXplain

| 항목 | 확인 결과 |
| --- | --- |
| 규모 | 게시글 20,148개 (Gab 11,093 / Twitter 9,027 / 기타 28) |
| 라벨 | 게시글마다 annotator 3명이 `hatespeech` / `offensive` / `normal` 중 하나를 부여. Target community도 annotator별로 제공 |
| 다수결 | normal 7,814 / hatespeech 5,935 / offensive 5,480 / **다수결 없음 919** |
| 공식 split | `post_id_divisions.json`: train 15,383 / val 1,922 / test 1,924. **다수결이 없는 919개는 공식 split에 포함되어 있지 않음** |
| Split별 분포 (다수결) | train: normal 6,251, hatespeech 4,748, offensive 4,384 / val: 781, 593, 548 / test: 782, 594, 548 |
| Rationale | 다수결이 hatespeech 또는 offensive인 게시글에만 존재 (annotator별 token 단위 0/1 mask) |
| 텍스트 형식 | **원문 문자열이 아닌 token 리스트**. 길이는 중앙값 21, 95백분위 49, 최댓값 165 tokens |
| 전처리 상태 | **모든 token이 소문자**이고, 대부분의 문장부호가 제거되어 있음. `<user>`, `<number>`, `<censored>` 등 placeholder로 치환된 token과 emoji가 남아 있음 |
| 원저자 제공 이진 라벨 | `classes_two.npy`: toxic / non-toxic (이 저장소에서는 내려받지 않음) |

**Feature 설계 영향**

- 대문자 비율, 감탄부호 수처럼 대소문자나 문장부호에 의존하는 feature는 계산할 수 없습니다.
- 문장부호가 없으므로 spaCy의 문장 분리와 dependency parse 품질이 낮아집니다. 따라서 구문 feature의 신뢰도를 별도로 점검해야 합니다.

### 3.3 HateCheck

| 항목 | 확인 결과 |
| --- | --- |
| 규모 | 테스트 케이스 3,728개, functionality 29개 |
| 라벨 | `label_gold`: hateful 2,563 / non-hateful 1,165. 같은 functionality 안의 케이스는 모두 같은 라벨 |
| Target | 7개 보호 집단 (women, trans people, gay people, black people, disabled people, Muslims, immigrants), 해당 없음 292 |
| 텍스트 형식 | 원문 문자열. 길이 중앙값 9 단어. **대소문자와 문장부호를 유지함** (대문자 포함 99.8%, 문장부호 포함 98.8%) |

> ⚠️ HateXplain(소문자, 문장부호 제거)과 텍스트 형식이 다릅니다. HateXplain으로 학습한 모델을 HateCheck로 평가하려면, **HateCheck 텍스트를 HateXplain과 같은 형식으로 정규화**한 뒤 feature를 추출해야 합니다. 그렇지 않으면 형식 차이 자체가 distribution shift로 작용합니다. 정규화 규칙은 `TODO`입니다.

### 3.4 UNFAIR-ToS

| 항목 | 확인 결과 |
| --- | --- |
| 규모 | train 5,532 / validation 2,275 / test 1,607 문장 (공식 split) |
| 형식 | `text`(문장), `labels`(정수 리스트) |
| 라벨 (lex_glue README 기준) | 0 Limitation of liability, 1 Unilateral termination, 2 Unilateral change, 3 Content removal, 4 Contract by using, 5 Choice of law, 6 Jurisdiction, 7 Arbitration |
| 라벨 개수 분포 (train) | 라벨 없음 4,902 (88.6%) / 1개 567 / 2개 이상 63 |
| 라벨별 빈도 (train) | 0: 191, 1: 139, 2: 122, 3: 73, 4: 76, 5: 39, 6: 34, 7: 28 |
| 문서 ID | **제공되지 않음** → 같은 약관 문서 단위로 묶을 수 없으므로 공식 split을 그대로 사용 |

다중 라벨 샘플이 적고(train 1.1%) 라벨 없는 문장이 대부분입니다. **결정**: 8-label multi-label로 유지합니다 ([§5](#5-labels)).

### 3.5 Split 간 중복 텍스트

공백과 대소문자를 정규화한 뒤 완전히 같은 텍스트를 검사했습니다.

| Dataset | val ∩ train | test ∩ train | 비고 |
| --- | --- | --- | --- |
| UNFAIR-ToS | 18 / 2,275 | 33 / 1,607 | train 내부 중복 105개. 약관의 상용 문구로 추정 |
| HateXplain | 3 / 1,922 | 6 / 1,924 | |

비율은 작지만 test 성능을 약간 부풀릴 수 있습니다. **결정**: 공식 split을 유지하고 `dup_of_train` 플래그를 붙입니다 ([§4](#4-split)).

## 4. Split

```bash
uv run python scripts/make_splits.py   # data/raw/ → data/splits/*.csv (결정적: 다시 실행해도 같은 파일)
```

`data/splits/`는 **git으로 관리**합니다. 모든 모델과 Phase B는 이 파일만 읽어 split을 결정하며, 파일을 손으로 수정하지 않습니다. 정책을 바꿀 때는 스크립트를 수정한 뒤 다시 생성하고, 이전 결과와 비교할 수 없다는 점을 PR에 명시합니다.

| 파일 | 행 수 | Columns | 내용 |
| --- | --- | --- | --- |
| `onestop_cv.csv` | 567 | `sample_id`, `dataset`, `group_id`, `source_path`, `cv_fold`, `split_f0`–`split_f4` | 기사 단위 grouped 5-fold CV |
| `hatexplain.csv` | 19,229 | `sample_id`, `dataset`, `split`, `dup_of_train` | 공식 split (다수결 없는 919개 제외 상태) |
| `unfair_tos.csv` | 9,414 | `sample_id`, `dataset`, `split`, `dup_of_train` | 공식 split |
| `hatecheck.csv` | 3,728 | `sample_id`, `dataset`, `split` | 전체 test |

**ID 규칙**

| Dataset | `sample_id` |
| --- | --- |
| OneStopEnglish | `<기사명>__<ele\|int\|adv>` (예: `Amazon__int`). `group_id`는 기사명 |
| HateXplain | 원본 `post_id` |
| UNFAIR-ToS | `<split>-<행 번호 5자리>` (예: `test-00042`). 원본에 ID가 없으므로, checksum으로 고정된 parquet의 행 순서를 사용 |
| HateCheck | 원본 `case_id` |

**OneStopEnglish CV 규칙**

- 기사 189개를 고정 seed(`20261128`)로 섞은 뒤 5개 fold에 순서대로 배정합니다 (기사 38/38/38/38/37개).
- Fold $k$ 실험에서는 `split_f{k}` 열을 사용합니다. 이 열의 값은 test = fold $k$, val = fold $(k+1) \bmod 5$, train = 나머지입니다.
- 각 기사의 세 수준은 항상 같은 split에 들어가며, 모든 split에서 세 수준의 텍스트 수가 같습니다 (스크립트 실행 후 검증함).
- `source_path`는 사용할 원문 파일 경로입니다. Intermediate는 `Int-Txt/Int-Txt/`를 가리키므로, 전처리 코드는 경로를 직접 조립하지 말고 이 열을 사용하세요.
- 기사 간 근접 중복 여부를 확인했습니다. Advanced 수준 5-gram Jaccard가 0.05를 넘는 기사 쌍은 없었습니다.

## 5. Labels

```bash
uv run python scripts/make_labels.py   # data/raw/ + data/splits/ → data/labels/ (결정적)
```

`data/labels/`도 split 파일과 같이 **git으로 관리**하며, 손으로 수정하지 않습니다. 클래스 index의 순서는 `label_maps.json`이 유일한 기준입니다. 학습·평가 코드는 클래스 순서를 하드코딩하지 말고 이 파일을 읽어야 합니다.

| 파일 | 라벨 형식 | 클래스 (index 순서) | 추가 열 |
| --- | --- | --- | --- |
| `onestop.csv` | `label`, `label_name` | 0 `ele`, 1 `int`, 2 `adv` (순서형) | — |
| `hatexplain.csv` | `label`, `label_name` | 0 `normal`, 1 `offensive`, 2 `hatespeech` | `n_agree` (다수결에 동의한 annotator 수: 2 또는 3) |
| `hatecheck.csv` | `label`, `label_name` | 0 `non-hateful`, 1 `hateful` | `functionality`, `target_ident` (기능별 분석용) |
| `unfair_tos.csv` | `label__<class>` 8개 (multi-hot) | 0 `limitation_of_liability` … 7 `arbitration` (lex_glue 순서) | `n_labels` (0이면 공정 조항) |

**결정 사항 (2026-11-28)**

| Dataset | 결정 | 근거 |
| --- | --- | --- |
| HateXplain | 3-class 다수결 | 원 task와 같아 선행 연구와 비교할 수 있고, `offensive`를 따로 두어야 HateCheck 매핑이 자연스러움 |
| HateCheck | HateXplain 예측 `hatespeech` → hateful, `offensive`·`normal` → non-hateful | HateCheck는 비속어나 보호 집단이 아닌 대상에 대한 욕설을 non-hateful로 분류하므로 `offensive`와 대응됨 |
| UNFAIR-ToS | 8-label multi-label | 제안서의 micro-F1 설정 및 LexGLUE와 일치. 유형별 키워드를 lexicon feature로 포착할 수 있어 해석 분석에 유리 |

**라벨 분포**

| Dataset | train | val | test |
| --- | --- | --- | --- |
| HateXplain (normal / offensive / hatespeech) | 6,251 / 4,384 / 4,748 | 781 / 548 / 593 | 782 / 548 / 594 |
| UNFAIR-ToS 라벨 1개 이상 비율 | 11.4% | 10.1% | 10.7% |

UNFAIR-ToS 라벨별 양성 수는 다음과 같습니다. Test의 Arbitration(7개), Content removal·Choice of law(각 13개)는 표본이 매우 작아 라벨별 F1의 분산이 큽니다.

| Label | train | val | test |
| --- | --- | --- | --- |
| limitation_of_liability | 191 | 67 | 38 |
| unilateral_termination | 139 | 59 | 38 |
| unilateral_change | 122 | 28 | 38 |
| content_removal | 73 | 32 | 13 |
| contract_by_using | 76 | 18 | 23 |
| choice_of_law | 39 | 18 | 13 |
| jurisdiction | 34 | 18 | 16 |
| arbitration | 28 | 9 | 7 |
