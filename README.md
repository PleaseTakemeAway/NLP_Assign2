# Do Kolmogorov–Arnold Networks Give Faithful Linguistic Explanations?

**An Empirical Study of KAN Interpretability for NLP Classification**

UNIST NLP/NLU Final Project (2026 Fall) · Team of 4 - SeHyun Myung, Se Eun Lee, Jun Hwa Jeon, Yechan Hwang

> 이 문서는 프로젝트 전체 개요를 정리합니다.
>
> - Phase A의 구현·실험·평가 명세는 [docs/PHASE_A.md](docs/PHASE_A.md)를,
> - Phase B 설계는 [docs/PHASE_B.md](docs/PHASE_B.md)를,
> - 실험 환경 설치는 [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md)를
>
> 참고하세요.
>
> **표기 규칙**: `[확정]`은 제안서(`proposal/proposal.pdf`) 또는 발표 자료(`proposal/KAN.md`)에 명시된 내용이고, `[제안]`은 문서 작성 시점에 제시한 구현 관행으로 팀 합의가 필요합니다. `TODO`/`미정`은 아직 결정되지 않은 사항입니다.

---

## 0. 결과 바로가기

| 내용                                                    | 문서                                                                                                                                                    | 원자료                                             |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| **최종 결과 요약 (Phase A vs B, RQ1–RQ3)**       | [RESULTS.md](RESULTS.md)                                                                                                                                 | 각 절 끝의 원자료 표                               |
| Phase A 예측 성능                                       | [PHASE_A §9.3](docs/PHASE_A.md#93-예측-성능-결과-v0-2026-11-28)                                                                                         | `results/phase_a/summary/`                       |
| Phase A RQ1·RQ3                                        | [PHASE_A §9.4](docs/PHASE_A.md#94-rq1-결과-linguistic-alignment-v0-2026-11-28), [§9.6](docs/PHASE_A.md#96-rq3-결과-faithfulnessstability-v0-2026-11-30) | `results/phase_a/{rq1, rq3}/`                    |
| Phase B concept 품질·예측 성능 (ψ · ĉ · hpca · h) | [PHASE_B §12.1–12.3](docs/PHASE_B.md#12-results-2026-12-02)                                                                                            | `results/phase_b/{stage1, stage2}/summary/`      |
| Concept leakage                                         | [PHASE_B §12.4](docs/PHASE_B.md#124-concept-leakage)                                                                                                    | `results/phase_b/leakage/`                       |
| RQ1 (Phase B, Phase A와 비교)                           | [PHASE_B §12.6](docs/PHASE_B.md#126-rq1-linguistic-alignment)                                                                                           | `results/phase_b/rq1/`                           |
| RQ3 (Phase B, encoder 고정 대조 포함)                   | [PHASE_B §12.7](docs/PHASE_B.md#127-rq3-faithfulness--stability)                                                                                        | `results/phase_b/{rq3, rq3_encfixed}/`           |
| RQ2 (두 Phase, parameter-matched MLP 포함)              | [PHASE_B §12.8](docs/PHASE_B.md#128-rq2-nonlinear-interaction)                                                                                          | `results/phase_b/rq2/`                           |
| Cross-fitting ablation                                  | [PHASE_B §12.9](docs/PHASE_B.md#129-cross-fitting-ablation-in-sample-train-ĉ)                                                                          | `results/phase_b/stage2/summary/metrics_all.csv` |

---

## 1. Project Overview

### 1.1 요약

본 프로젝트는 **Kolmogorov–Arnold Network(KAN)** 가 NLP 분류 문제에서 **faithful하고 stable하며 언어학적으로 의미 있는 설명**을 제공하는지를 실증적으로 검증합니다. KAN을 Linear, GAM, MLP baseline과 비교하되, 예측 성능뿐 아니라 설명의 품질을 **정량적으로** 평가합니다.

### 1.2 연구 동기

- 혐오 표현 탐지, 불공정 약관 탐지, 가독성 평가처럼 **설명이 중요한 분류 문제**에서는 정확한 예측만으로 충분하지 않습니다.
- MLP나 Transformer 같은 black-box 모델에 LIME, SHAP, Integrated Gradients 같은 **post-hoc 설명 기법**을 적용하는 방식이 일반적입니다. 그러나 이러한 설명은 실제 의사결정 과정을 반영하지 못하거나 작은 입력 변화에 민감할 수 있습니다.
- Linear 모델과 GAM은 계수나 shape function으로 설명을 직접 제공하지만, 순수 additive 구조이므로 feature 간 상호작용을 포착하지 못합니다. 예를 들어 문장 길이가 가독성에 미치는 영향은 어휘 난이도에 따라 달라질 수 있습니다.
- KAN은 노드의 고정 activation 대신 **edge마다 학습 가능한 단변수 함수**를 둡니다. 따라서 층을 쌓으면 상호작용을 학습하면서도 edge 함수를 시각적으로 확인할 수 있습니다.
- 그러나 원 KAN 연구(Liu et al., 2025)는 주로 저차원 과학 문제에서 **정성적으로** 해석 가능성을 보였으며, 언어 분류 문제에서의 효용은 검증되지 않았습니다.

### 1.3 네 가지 평가 관점의 구분

본 프로젝트는 아래 네 개념을 서로 다른 축으로 측정합니다.

| 관점                               | 질문                                                | 측정 대상                                                            |
| ---------------------------------- | --------------------------------------------------- | -------------------------------------------------------------------- |
| **Predictive Performance**   | 모델이 정답을 잘 맞히는가?                          | Accuracy, Macro-F1, AUROC, Micro-F1                                  |
| **Interpretability**         | 사람이 모델 구조나 설명을 읽고 이해할 수 있는가?    | Edge function·shape function의 언어학적 의미 (Linguistic Alignment) |
| **Explanation Faithfulness** | 설명이 실제로 모델 예측을 좌우한 요인을 가리키는가? | Comprehensiveness, Sufficiency                                       |
| **Explanation Stability**    | 반복 학습이나 작은 입력 변화에도 설명이 일관되는가? | Spearman, Jaccard, Perturbation Sensitivity                          |

> **핵심 전제**: KAN의 edge function을 시각화할 수 있다는 사실이 그 설명의 faithfulness를 보장하지는 않습니다. 본 연구는 해석 가능성을 아키텍처로부터 가정하지 않고 정량적으로 평가합니다. `[확정]` (발표 자료: *"Interpretability is evaluated quantitatively, not assumed from the KAN architecture."*)

### 1.4 연구 목표와 기대 기여

- 세 가지 텍스트 분류 벤치마크에서 KAN과 baseline의 **예측 성능 및 설명 품질을 체계적·정량적으로 비교**합니다.
- 학습된 edge function이 **언어학적 지식과 일치하는지** 검토합니다.
- KAN이 기존의 해석 가능한 모델과 black-box 모델보다 **어떤 조건에서 유리한지** 확인합니다.

---

## 2. Research Questions

아래 가설은 검증 대상이며, 확인된 결과가 아닙니다.

| RQ                                     | 연구 질문 `[확정]`                                                                                                        | 기대(가설)                                                                                                      | 평가 방법                                                                     |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| **RQ1** Feature Interpretability | 학습된 KAN edge function은 언어학적으로 의미 있는가?                                                                        | 주요 feature의 shape function이 전문가 기대와 대체로 일치할 것이다. (예: 의존 거리가 길수록 난이도가 높아진다.) | Edge function 시각화 및 expert-defined expectation과의 일치도 측정            |
| **RQ2** Nonlinear Interaction    | KAN이 GAM보다 추가로 갖는 표현력이 정확도를 높이는가? 그 이득은 읽을 수 있는 비선형성 때문인가, 불투명한 상호작용 때문인가? | Deeper KAN이 1-layer KAN과 GAM보다 높은 성능을 보일 수 있으나, 그 이득이 해석 가능한 형태라는 보장은 없다.      | 1-layer vs deeper KAN, parameter-matched baseline, Accuracy·Macro-F1         |
| **RQ3** Faithfulness & Stability | KAN에서 읽어낸 설명이 Linear·GAM의 native 설명보다 더 faithful하고 stable한가?                                             | 미정. 깊은 KAN에서는 first-layer 기반 attribution의 faithfulness가 낮아질 가능성이 있다.                        | Comprehensiveness·Sufficiency, seed 및 perturbation에 대한 Spearman·Jaccard |

---

## 3. Overall Architecture

두 Phase는 **분류기 입력이 어디서 오는지만 다릅니다.** `[확정]`

### 3.1 Phase A — Handcrafted Linguistic Features + KAN

```mermaid
flowchart LR
    T["Text t"] --> P["Fixed Linguistic Feature Extractor ψ<br/>(LFTK 등, 규칙 기반)"]
    P --> X["Feature vector x ∈ R^d"]
    X --> L["Linear"]
    X --> G["GAM"]
    X --> M["MLP"]
    X --> K["KAN"]
    L & G & M & K --> Y["Prediction ŷ"]
```

- 각 task 안에서 **네 분류기가 동일한 feature vector를 입력으로 사용**합니다. `[확정]`
- Feature는 LFTK(약 200개 handcrafted feature)에서 고른 task별 부분집합입니다. 최종 feature 목록은 `configs/phase_a/features/`(spec v0)에 있습니다.

### 3.2 Phase B — Learned Linguistic Concepts + KAN

```mermaid
flowchart LR
    T["Text t"] --> E["Pretrained Encoder Enc_θ"]
    E --> H["h ∈ R^m"]
    H --> C["Concept Heads g_1 … g_K"]
    C --> CH["Predicted concepts ĉ"]
    CH --> F["MLP / KAN head f"]
    F --> Y["Prediction ŷ"]
    H -. "Reference (no concepts)" .-> F2["MLP / KAN head"]
    F2 -.-> Y2["ŷ_ref"]
```

- **Stage 1**: Encoder와 concept head를 fine-tuning하여 Phase A feature $c=\psi(t)$를 예측하도록 학습합니다. 손실은 concept별 squared L2 오차입니다.
- **Stage 2**: Encoder와 concept head를 고정(freeze)한 뒤, $\hat{c}$ 위에서 MLP 또는 KAN head를 Phase A와 같은 objective로 학습합니다.
- **Reference**: Concept bottleneck 없이 $h$에 직접 head를 학습하여, bottleneck이 유발하는 정확도 비용을 측정합니다.

### 3.3 Phase A와 Phase B의 관계

Phase A의 feature extractor $\psi$는 Phase B에서 **concept 학습의 정답(target)** 이 됩니다. 따라서 Phase A가 정의한 feature 이름, 순서, 정규화 방식, 데이터 split이 Phase B와 일치해야 두 Phase의 결과를 비교할 수 있습니다. 인계 항목은 [docs/PHASE_A.md §11](docs/PHASE_A.md#11-integration-with-phase-b)에 정리되어 있습니다.

| 구분              | Phase A                               | Phase B                              |
| ----------------- | ------------------------------------- | ------------------------------------ |
| 분류기 입력       | 규칙으로 추출한 feature $x=\psi(t)$ | Encoder가 예측한 concept $\hat{c}$ |
| Feature 생성 방식 | 고정(학습 없음)                       | 학습됨 (Stage 1)                     |
| 비교 모델         | Linear, GAM, MLP, KAN                 | MLP, KAN (+ concept 없는 reference)  |

---

## 4. Datasets

| Dataset                                                | NLP Task                      | 목적                                         | 예상 분류 출력                                                                             | 준비 상태       |
| ------------------------------------------------------ | ----------------------------- | -------------------------------------------- | ------------------------------------------------------------------------------------------ | --------------- |
| **OneStopEnglish** (Vajjala & Lučić, 2018)     | Readability Assessment        | 어휘·구문 feature로 언어적 난이도 해석      | Elementary / Intermediate / Advanced 3-class (기사 189개 × 3수준)                         | 확보·라벨 확정 |
| **HateXplain** (Mathew et al., 2021)             | Hate Speech Detection         | 민감한 언어 분류에서의 설명 품질             | normal / offensive / hatespeech 3-class (annotator 3명 다수결)                             | 확보·라벨 확정 |
| **HateCheck** (Röttger et al., 2021)            | Hate Speech (Behavioral Test) | HateXplain 학습 모델의 기능 단위 행동 테스트 | hateful / non-hateful. HateXplain 예측 `hatespeech`→hateful, 나머지→non-hateful로 매핑 | 확보·라벨 확정 |
| **UNFAIR-ToS** (LexGLUE; Chalkidis et al., 2022) | Unfair-Clause Detection       | 고위험 법률 텍스트에서의 해석 가능성         | 8개 불공정 유형 multi-label (88.6%는 라벨 없음)                                            | 확보·라벨 확정 |

출처, 라이선스, 다운로드 방법(`scripts/download_data.py`)과 데이터 점검 결과는 [data/README.md](data/README.md)에 정리되어 있습니다. 특히 OneStopEnglish의 Intermediate 파일 중복과 HateXplain·HateCheck의 텍스트 형식 차이는 feature 추출 전에 반드시 확인하세요.

데이터셋별 상세 계획, 미결정 사항, 데이터 leakage 대응은 [docs/PHASE_A.md §3](docs/PHASE_A.md#3-dataset-preparation)을 참고하세요.

---

## 5. Compared Models

| Model            | Feature 효과                         | Feature 상호작용                                       | 설명 방식                          | 연구 내 역할                       |
| ---------------- | ------------------------------------ | ------------------------------------------------------ | ---------------------------------- | ---------------------------------- |
| **Linear** | Feature마다 계수 하나                | 없음                                                   | Native (계수)                      | 해석 가능한 baseline               |
| **GAM**    | Feature마다 shape function 하나      | 순수 additive 기준 없음 (명시적 pairwise 항 추가 가능) | Native (shape function)            | 1-layer KAN과 가장 가까운 baseline |
| **MLP**    | Hidden unit 전체에 분산              | 제약 없이 학습                                         | Post-hoc (LIME, SHAP, IG)          | Black-box baseline                 |
| **KAN**    | Edge마다 학습 가능한 spline $\phi$ | Hidden layer를 통해 학습                               | Native (first-layer edge에서 읽음) | 연구 대상 모델                     |

### Intrinsic Structure vs Post-hoc Explanation

- **Intrinsic structure**: Linear의 계수, GAM의 shape function, KAN의 edge function은 **모델 자체의 파라미터**입니다. 따라서 별도 추정 없이 바로 읽을 수 있습니다.
- **Post-hoc explanation**: MLP는 내부 구조를 직접 읽기 어려우므로, 학습이 끝난 모델에 대해 외부 기법으로 설명을 **추정**합니다.
- **주의**: 구조를 읽을 수 있다는 점과 그 설명이 faithful하다는 점은 다릅니다. 특히 deeper KAN에서 first-layer edge만 읽는 attribution은 이후 층의 상호작용을 반영하지 않으므로 faithfulness가 보장되지 않습니다. 이 점은 RQ3에서 검증합니다.

---

## 6. Evaluation Framework

| 평가 축                | 연결 RQ | 지표                                              | 핵심 질문                                                    |
| ---------------------- | ------- | ------------------------------------------------- | ------------------------------------------------------------ |
| Predictive Performance | RQ2     | Accuracy, Macro-F1, AUROC, Micro-F1 (multi-label) | 같은 feature에서 KAN이 MLP·GAM 수준의 정확도를 내는가?      |
| Faithfulness           | RQ3     | Comprehensiveness (↑), Sufficiency (↓)          | 중요하다고 표시된 feature를 제거하면 예측이 실제로 바뀌는가? |
| Stability              | RQ3     | Spearman, Jaccard, Perturbation Sensitivity       | 반복 학습과 유사 입력에서 설명이 일관되는가?                 |
| Linguistic Alignment   | RQ1     | Expert-defined expectation과의 일치도             | 학습된 feature 효과가 언어학적으로 타당한가?                 |

**통제 조건** `[확정]`

- **1-layer KAN vs deeper KAN**: Feature 상호작용으로 얻는 정확도 이득을 분리합니다.
- **Parameter-matched baselines**: Linear, GAM, MLP를 비슷한 모델 크기로 맞춥니다 (Yu et al., 2024).

Phase A의 세부 평가 프로토콜은 [docs/PHASE_A.md §8](docs/PHASE_A.md#8-evaluation-methodology)에 있습니다.

---

## 7. Repository Structure

### 7.1 디렉토리 구조 (2026-12-02)

Phase A와 Phase B의 구현, 실험 결과, 문서가 모두 포함되어 있습니다. 대용량 산출물(원본 데이터, 추출된 feature, 모델 checkpoint)은 git에서 제외하며, 아래 스크립트로 재생성할 수 있습니다.

```
.
├── README.md            # 본 문서 (프로젝트 개요)
├── pyproject.toml       # 의존성 선언 (uv)
├── uv.lock              # 의존성 정확한 버전 고정
├── requirements.txt     # pip 사용자용 (uv.lock에서 export)
├── docs/
│   ├── PHASE_A.md       # Phase A 명세와 결과 (§9)
│   ├── PHASE_B.md       # Phase B 설계, 구현(§11), 결과(§12)
│   └── ENVIRONMENT.md   # 실험 환경 설치 및 주의사항
├── configs/
│   ├── phase_a/         # lexicon, feature spec v0, baseline·KAN grid
│   └── phase_b/         # Stage 1·Stage 2 설정
├── src/
│   ├── common/          # 데이터 로딩 (텍스트, split, 라벨) — Phase A·B 공용
│   ├── phase_a/         # feature 추출·정규화, 분류기 5종, 지표, RQ1 해석, RQ3 faithfulness
│   └── phase_b/         # encoder·concept head(Stage 1), cross-fitting, Stage 2, leakage, RQ1·RQ3
├── scripts/             # 실행 진입점 (아래 7.2 참고)
├── tests/               # 단위 테스트 (uv run pytest)
├── data/
│   ├── README.md        # 데이터 출처, 라이선스, 점검 결과
│   ├── splits/          # 고정 split (git 관리)
│   ├── labels/          # 고정 라벨 (git 관리)
│   ├── raw/             # download_data.py로 생성 (git 제외)
│   └── processed/       # 추출된 feature (git 제외, 재생성 가능)
├── results/
│   ├── phase_a/         # feature_selection, tuning, runs, summary, rq1, rq3
│   └── phase_b/         # stage1, stage2, leakage, rq1, rq2, rq3, rq3_encfixed
└── proposal/
    ├── proposal.pdf     # 제출된 프로젝트 제안서 (원본)
    ├── proposal.md      # 제안서 Markdown 변환본 (수식 일부 누락)
    └── KAN.md           # 발표 자료 Markdown 변환본 (이미지가 base64로 포함됨)
```

- `results/*/runs/<exp_id>/`에는 실험별 `config.yaml`, `metrics.json`, `meta.json`(코드 해시 포함)이 있습니다. 보고서와 발표의 모든 수치는 이 파일과 `summary/` 집계에서 추적할 수 있습니다.
- `proposal/proposal.md`는 자동 변환 과정에서 수식이 누락되었습니다. 수식은 `proposal/proposal.pdf`를 기준으로 확인하세요.

### 7.2 Quick Start

```bash
git clone <repo-url> && cd <repo-dir>
uv sync                                # Python 3.12 + uv.lock 기준 설치
uv run python scripts/check_env.py     # "Environment check passed." 확인
uv run pytest                          # 단위 테스트
```

결과 파일은 저장소에 포함되어 있으므로, 수치를 확인하거나 발표 자료를 만들 때는 재실행이 필요 없습니다. 처음부터 재현하려면 아래 순서로 실행합니다. 세부 옵션은 각 문서를 참고하세요.

| 단계    | 명령                                                                                                                                                                         | 문서                                                 |
| ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| 데이터  | `download_data.py` → `extract_features.py` → `build_feature_tables.py`                                                                                               | [PHASE_A](docs/PHASE_A.md)                            |
| Phase A | `run_baselines.py` → `run_rq1.py` → `run_rq3.py`                                                                                                                     | [PHASE_A §9](docs/PHASE_A.md#9-experimental-design)  |
| Phase B | `run_stage1.py` → `run_crossfit.py` → `run_stage2.py` → `run_leakage.py`, `compare_phase_ab.py`, `run_rq1_phase_b.py`, `run_rq3_phase_b.py`, `run_rq2.py` | [PHASE_B §11.1](docs/PHASE_B.md#111-실행-파이프라인) |

Phase B Stage 1은 GPU가 필요합니다(roberta-base fine-tuning). pip 사용 방법, 의존성 변경 규칙, pykan 사용 시 주의사항은 [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md)에 정리되어 있습니다.

---

## 8. Progress Tracking

상태는 **저장소 내 근거만을 기준으로** 표시합니다.

| 작업                                                                                | Phase | 상태        | 근거                                                                                                          |
| ----------------------------------------------------------------------------------- | ----- | ----------- | ------------------------------------------------------------------------------------------------------------- |
| 프로젝트 제안서 및 발표 자료                                                        | 공통  | Completed   | `proposal/proposal.pdf`, `proposal/KAN.md`                                                                |
| 프로젝트 문서 (README, PHASE_A, PHASE_B)                                            | 공통  | Completed   | 본 문서, `docs/`                                                                                            |
| 공유 저장소                                                                         | 공통  | Completed   | 최종 코드·결과만 담은 저장소로 재구성 (2026-12-02)                                                           |
| 실험 환경 정의                                                                      | 공통  | Completed   | `pyproject.toml`, `uv.lock`, `scripts/check_env.py` 통과                                                |
| 데이터셋 수집 및 검증                                                               | 공통  | Completed   | `scripts/download_data.py`, `data/README.md`                                                              |
| Train/val/test split 확정                                                           | 공통  | Completed   | `data/splits/`, `scripts/make_splits.py`                                                                  |
| 라벨 정의 확정                                                                      | 공통  | Completed   | `data/labels/`, `scripts/make_labels.py`                                                                  |
| Linguistic feature 선정 (spec v0)                                                   | A     | Completed   | `configs/phase_a/features/`, `results/phase_a/feature_selection/`                                         |
| Feature 정규화 및 학습용 table 생성                                                 | A     | Completed   | `scripts/build_feature_tables.py`, quantile → [-1, 1]                                                      |
| Linear / GAM / MLP baseline                                                         | A     | Completed   | `results/phase_a/summary/baselines_v0.csv`, [PHASE_A §9.3](docs/PHASE_A.md#93-예측-성능-결과-v0-2026-11-28) |
| KAN 학습                                                                            | A     | Completed   | [PHASE_A §9.3](docs/PHASE_A.md#93-예측-성능-결과-v0-2026-11-28)                                               |
| KAN 시각화 및 RQ1 alignment                                                         | A     | Completed   | `results/phase_a/rq1/`, [PHASE_A §9.4](docs/PHASE_A.md#94-rq1-결과-linguistic-alignment-v0-2026-11-28)      |
| Faithfulness / Stability 평가 (RQ3)                                                 | A     | Completed   | `results/phase_a/rq3/`, [PHASE_A §9.6](docs/PHASE_A.md#96-rq3-결과-faithfulnessstability-v0-2026-11-30)     |
| Phase B 설계                                                                        | B     | Completed   | [docs/PHASE_B.md](docs/PHASE_B.md)                                                                             |
| Phase B 구현 (Stage 1·2, Reference, leakage 점검)                                  | B     | Completed   | [docs/PHASE_B.md §11–12](docs/PHASE_B.md#11-implementation)                                                  |
| RQ1·RQ2·RQ3 (Phase B, Phase A와 비교)                                             | B     | Completed   | [docs/PHASE_B.md §12.6–12.8](docs/PHASE_B.md#126-rq1-linguistic-alignment)                                   |
| 보조 실험 (parameter-matched MLP, encoder 고정 seed 안정성, cross-fitting ablation) | B     | Completed   | [docs/PHASE_B.md §12.7–12.9](docs/PHASE_B.md#127-rq3-faithfulness--stability)                                |
| 최종 발표 자료                                                                      | 공통  | Not Started | —                                                                                                            |

**일정**

| 날짜       | 내용                | 상태                                                                                                        |
| ---------- | ------------------- | ----------------------------------------------------------------------------------------------------------- |
| 2026-12-06 | 최종 발표 자료 제출 | 확정                                                                                                        |
| 2026-12-07 | 최종 발표           | 확정                                                                                                        |
| 미정       | 최종 보고서 제출    | **미확인** (제안서 일정표에는 11/30–12/4 "Final report writing"만 기재됨. 마감일은 공지로 확인 필요) |

---

## 9. References

제안서 참고문헌 목록을 그대로 옮겼습니다.

- David Alvarez-Melis and Tommi S. Jaakkola. 2018. On the robustness of interpretability methods. *Computing Research Repository*, arXiv:1806.08049.
- Ilias Chalkidis, Abhik Jana, Dirk Hartung, Michael Bommarito, Ion Androutsopoulos, Daniel Katz, and Nikolaos Aletras. 2022. LexGLUE: A benchmark dataset for legal language understanding in English. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 4310–4330.
- Jay DeYoung, Sarthak Jain, Nazneen Fatema Rajani, Eric Lehman, Caiming Xiong, Richard Socher, and Byron C. Wallace. 2020. ERASER: A benchmark to evaluate rationalized NLP models. In *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, pages 4443–4458.
- Alon Jacovi and Yoav Goldberg. 2020. Towards faithfully interpretable NLP systems: How should we define and evaluate faithfulness? In *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, pages 4198–4205.
- Pang Wei Koh, Thao Nguyen, Yew Siang Tang, Stephen Mussmann, Emma Pierson, Been Kim, and Percy Liang. 2020. Concept bottleneck models. In *Proceedings of the 37th International Conference on Machine Learning*, pages 5338–5348.
- Bruce W. Lee and Jason Lee. 2023. LFTK: Handcrafted features in computational linguistics. In *Proceedings of the 18th Workshop on Innovative Use of NLP for Building Educational Applications (BEA 2023)*, pages 1–19.
- Ziming Liu, Yixuan Wang, Sachin Vaidya, Fabian Ruehle, James Halverson, Marin Soljačić, Thomas Y. Hou, and Max Tegmark. 2025. KAN: Kolmogorov-Arnold networks. In *The Thirteenth International Conference on Learning Representations (ICLR)*.
- Scott M. Lundberg and Su-In Lee. 2017. A unified approach to interpreting model predictions. In *Advances in Neural Information Processing Systems 30 (NeurIPS)*, pages 4765–4774.
- Binny Mathew, Punyajoy Saha, Seid Muhie Yimam, Chris Biemann, Pawan Goyal, and Animesh Mukherjee. 2021. HateXplain: A benchmark dataset for explainable hate speech detection. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 35, pages 14867–14875.
- Harsha Nori, Samuel Jenkins, Paul Koch, and Rich Caruana. 2019. InterpretML: A unified framework for machine learning interpretability. *Computing Research Repository*, arXiv:1909.09223.
- Paul Röttger, Bertie Vidgen, Dong Nguyen, Zeerak Waseem, Helen Margetts, and Janet Pierrehumbert. 2021. HateCheck: Functional tests for hate speech detection models. In *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)*, pages 41–58. — *제안서 참고문헌에는 누락되어 있어 추가함.*
- Cynthia Rudin. 2019. Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. *Nature Machine Intelligence*, 1(5):206–215. https://doi.org/10.1038/s42256-019-0048-x
- Sowmya Vajjala and Ivana Lučić. 2018. OneStopEnglish corpus: A new corpus for automatic readability assessment and text simplification. In *Proceedings of the Thirteenth Workshop on Innovative Use of NLP for Building Educational Applications*, pages 297–304.
- Runpeng Yu, Weihao Yu, and Xinchao Wang. 2024. KAN or MLP: A fairer comparison. *Computing Research Repository*, arXiv:2407.16674.
