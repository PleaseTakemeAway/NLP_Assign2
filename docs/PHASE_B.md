# Phase B — Learned Linguistic Concepts + KAN

> 이 문서는 Phase B의 연구 질문, 모델 구조, 학습 절차, 평가 방법을 정리한 설계 명세입니다. Phase A의 데이터, feature, 평가 프로토콜은 [PHASE_A.md](PHASE_A.md)를 기준으로 합니다.
>
> **표기 규칙**: `[확정]`은 제안서(`proposal/proposal.pdf`) 또는 발표 자료(`proposal/KAN.md`)에 명시된 내용이고, `[제안]`은 이 문서에서 제시한 구현 결정으로 팀 확인이 필요합니다. `TODO`는 아직 결정되지 않은 사항입니다.
>
> **상태** (2026-12-04, 리뷰 수정 후 재실행): Stage 1, cross-fitting, Stage 2, Reference(h, hpca), concept leakage 점검, RQ1, RQ2, RQ3과 보조 실험(parameter-matched MLP, encoder 고정 seed 안정성, cross-fitting ablation)까지 구현과 실험을 마쳤습니다. 구현은 [§11](#11-implementation), 결과는 [§12](#12-results-2026-12-02)에 정리했습니다.

---

## 목차

1. [Phase B Overview](#1-phase-b-overview)
2. [Research Questions](#2-research-questions)
3. [Model Architecture](#3-model-architecture)
4. [Training Procedure](#4-training-procedure)
5. [Phase A에서 재사용하는 항목](#5-phase-a에서-재사용하는-항목)
6. [Design Decisions](#6-design-decisions)
7. [Evaluation](#7-evaluation)
8. [Risks and Mitigations](#8-risks-and-mitigations)
9. [Schedule](#9-schedule)
10. [Optional Ablation](#10-optional-ablation)
11. [Implementation](#11-implementation)
12. [Results (2026-12-02)](#12-results-2026-12-02)

---

## 1. Phase B Overview

Phase A는 고정된 규칙 ψ로 텍스트에서 linguistic feature를 추출하고, 그 feature를 분류기의 입력으로 사용했습니다. 이 방식은 feature의 의미가 명확하지만, 규칙이 포착하지 못한 정보는 분류기에 전달되지 않습니다. 실제로 Phase A의 lexicon 기반 feature는 HateCheck로 거의 일반화되지 않았습니다 ([PHASE_A.md §9.3](PHASE_A.md#93-예측-성능-결과-v0-2026-11-28) 관찰 3).

Phase B는 고정 추출기를 **학습된 concept 예측기**로 바꿉니다 `[확정]`. 사전학습 encoder가 텍스트를 읽고 Phase A feature를 예측하도록 학습한 뒤, 최종 분류기는 이 예측값 ĉ만 입력으로 받습니다. 이 구조는 concept bottleneck model(Koh et al., 2020)을 따르며, 일반적인 linear concept-to-label 층을 MLP 또는 KAN으로 바꾼 것입니다 `[확정]`.

ĉ의 각 좌표는 Phase A feature와 같은 이름과 의미를 가집니다. 따라서 ĉ에 대한 attribution도 언어학적 설명으로 읽을 수 있습니다 `[확정: "Because every input of f is a named concept, attributions over ĉ remain linguistic explanations."]`.

| 구분              | Phase A                               | Phase B                              |
| ----------------- | ------------------------------------- | ------------------------------------ |
| 분류기 입력       | 규칙으로 추출한 feature $x=\psi(t)$ | Encoder가 예측한 concept $\hat{c}$ |
| Feature 생성 방식 | 고정 (학습 없음)                      | 학습됨 (Stage 1)                     |
| 입력의 오차       | 추출 규칙의 오차                      | 추출 규칙의 오차 + concept 예측 오차 |
| 학습 단계         | 분류기 1단계                          | Stage 1 (concept) + Stage 2 (분류기) |

---

## 2. Research Questions

### 2.1 RQ는 두 Phase에 공통으로 적용됩니다

제안서는 RQ1–RQ3를 Phase 설명보다 먼저 한 번만 정의하고, 두 Phase를 다음과 같이 설명합니다 `[확정]`.

> *"We study KANs in two phases that differ only in where the classifier's input comes from."*

즉 두 Phase는 **같은 질문을 분류기 입력만 바꿔 검증하는 두 실험 조건**입니다. Phase별 RQ는 따로 정의되어 있지 않습니다. 보고서에서는 RQ마다 Phase A와 Phase B의 결과를 나란히 제시합니다.

| RQ `[확정]`                          | 질문                                                                                                                        | Phase B에서의 비교                                                                         |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| **RQ1** Feature Interpretability | 학습된 KAN edge function은 언어학적으로 의미 있는가?                                                                        | ĉ 위에서 학습한 KAN의 edge function을 Phase A와 같은 기대 방향·데이터 방향 기준으로 평가 |
| **RQ2** Nonlinear Interaction    | KAN이 GAM보다 추가로 갖는 표현력이 정확도를 높이는가? 그 이득은 읽을 수 있는 비선형성 때문인가, 불투명한 상호작용 때문인가? | ĉ 위에서 GAM, KAN-1, KAN-deep, MLP 비교                                                   |
| **RQ3** Faithfulness & Stability | KAN에서 읽어낸 설명이 Linear·GAM의 native 설명보다 더 faithful하고 stable한가?                                             | ĉ 위에서 학습한 Linear·GAM·KAN의 설명 비교                                              |

### 2.2 제안서 구성에서 보완한 점 `[제안]`

제안서는 Phase B의 최종 분류기를 MLP와 KAN으로만 정의합니다. 그러나 RQ2는 **GAM**과의 비교를, RQ3는 **Linear·GAM**의 native 설명과의 비교를 요구합니다. 따라서 Phase B의 RQ2·RQ3에 답하려면 Linear와 GAM이 반드시 필요합니다.

**Stage 2 분류기에 Linear와 GAM을 추가합니다.** 두 모델은 ĉ(24–30차원) 위에서 학습하므로 추가 비용이 작고, Phase A와 같은 결과 표 형식을 유지할 수 있습니다. 이 변경은 보고서에 명시합니다.

### 2.3 Phase B 보조 분석

아래 분석은 제안서의 RQ가 아니라, **Phase B의 RQ 결과를 해석하기 위해 필요한 보조 분석**입니다 `[제안]`.

| 보조 분석                      | 질문                                                  | 비교                          | RQ와의 관계                                                                                                 |
| ------------------------------ | ----------------------------------------------------- | ----------------------------- | ----------------------------------------------------------------------------------------------------------- |
| **S1** Concept 예측 품질 | Encoder가 Phase A feature를 얼마나 정확히 예측하는가? | ĉ vs c (test)                | 예측이 부정확한 concept의 attribution은 언어학적 설명으로 해석할 수 없으므로, RQ1·RQ3 해석의 전제가 됩니다 |
| **S2** Bottleneck 비용   | Concept을 거치면 정확도를 얼마나 잃는가?              | ĉ 입력 vs h 입력 (Reference) | 해석 가능성을 얻는 대가를 정량화합니다. 제안서의 Reference 정의에 대응합니다 `[확정]`                     |
| **S3** Phase A 대비 변화 | 학습된 concept이 고정 feature보다 예측에 유리한가?    | Phase B (ĉ) vs Phase A (ψ)  | 제안서의 Phase B 동기("information loss를 줄인다")를 검증합니다                                             |

---

## 3. Model Architecture

```mermaid
flowchart LR
    T["Text t"] --> E["Pretrained Encoder Enc_θ<br/>(roberta-base)"]
    E --> H["h ∈ R^768"]
    H --> G["Concept heads g_1 … g_K"]
    G --> C["ĉ = [ĉ⁽¹⁾; …; ĉ⁽ᴷ⁾]<br/>(Phase A feature와 같은 이름·순서)"]
    C --> F["Stage 2 분류기 f<br/>Linear · GAM · MLP · KAN-1 · KAN-deep"]
    F --> Y["ŷ"]
    H -. "Reference (concept 없음)" .-> R["같은 분류기를 h에 직접 학습"]
    R -.-> Y2["ŷ_ref"]
```

| 구성 요소             | 역할                                                    | 비고                                                                    |
| --------------------- | ------------------------------------------------------- | ----------------------------------------------------------------------- |
| Encoder               | 텍스트를 문서 표현 $h$로 변환합니다                   | `[확정]` 사전학습 encoder. 모델 선택은 §6 `[제안]`                 |
| Concept heads $g_k$ | $h$에서 Phase A feature group $k$의 값을 예측합니다 | `[확정]` K개 head가 feature group을 예측. Group 구성은 §6 `[제안]` |
| Stage 2 분류기 $f$  | ĉ만 입력으로 받아 라벨을 예측합니다                    | `[확정]` MLP, KAN. `[제안]` Linear, GAM 추가 (§2.2)                |
| Reference             | 같은 분류기를 $h$에 직접 학습합니다                   | `[확정]` $h$의 차원에는 언어학적 의미가 없음                        |

---

## 4. Training Procedure

| 단계                | 학습 대상                                 | 입력 → target                         | 손실                                 | 라벨 사용     |
| ------------------- | ----------------------------------------- | -------------------------------------- | ------------------------------------ | ------------- |
| **Stage 1**   | Encoder + concept heads                   | 텍스트 → Phase A 정규화 feature $c$ | Concept별 squared L2 오차 `[확정]` | 사용하지 않음 |
| **Stage 2**   | 최종 분류기 $f$ (encoder와 head는 고정) | ĉ → 라벨                             | Phase A와 같은 objective `[확정]`  | 사용          |
| **Reference** | 최종 분류기 $f$ (encoder는 고정)        | $h$ → 라벨                          | Phase A와 같은 objective             | 사용          |

**Stage 1에서 라벨을 사용하지 않는 것이 핵심입니다.** 이 조건이 있어야 ĉ가 라벨 정보를 몰래 담지 않고, 이름이 붙은 언어학적 값만 분류기에 전달한다고 주장할 수 있습니다 `[확정: "The concepts therefore carry no label information"]`. 또 encoder와 head를 고정하므로, 같은 ĉ 위에서 **분류기 $f$만 바뀌는 통제된 비교**가 됩니다 `[확정]`.

> **실험 결과에 따른 수정**: 라벨을 쓰지 않아도 ĉ에는 ψ에 없는 라벨 정보가 일부 들어 있었습니다(concept leakage, [§12.4](#124-concept-leakage)). Encoder는 텍스트 전체를 보기 때문에, concept 예측 오차가 라벨과 상관될 수 있습니다. 따라서 제안서의 "concept는 라벨 정보를 담지 않는다"는 주장은 "**Stage 1 학습에 라벨을 사용하지 않는다**"로 좁혀서 서술해야 합니다.

**Reference encoder** `[제안]`: 제안서는 Reference의 encoder 설정을 명시하지 않았습니다. Stage 1에서 학습한 encoder를 그대로 고정해 사용하는 안을 제안합니다. 이렇게 하면 Phase B와 Reference의 차이가 concept bottleneck 하나로 한정됩니다. 대안으로 라벨로 end-to-end fine-tuning한 encoder를 상한선으로 추가할 수 있으나, 일정상 `TODO`로 둡니다.

**Stage 2 학습 규칙**: 각 분류기의 hyperparameter tuning grid, early stopping, KAN pruning 채택 규칙은 Phase A와 동일하게 적용합니다 ([PHASE_A.md §6](PHASE_A.md#6-kan-training-procedure)). 입력만 ψ에서 ĉ로 바뀝니다.

**Train 입력은 cross-fitting으로 만듭니다** (구현됨, §8). Stage 1 encoder는 train 텍스트를 학습 중에 보았기 때문에 train ĉ가 test ĉ보다 지나치게 정확합니다. 그래서 Stage 2의 train 입력 ĉ는 train을 3개 inner fold로 나눠, 해당 fold를 보지 않은 encoder가 예측한 값을 사용합니다. Inner fold는 정규화한 텍스트가 같은 행(중복 문서)을 한 fold에 묶어 나눕니다. 중복 문서가 fold 경계를 넘으면 "보지 않은" 텍스트를 이미 본 encoder가 예측하게 되기 때문입니다(OSE는 기사 단위 CV fold를 그대로 씁니다). Val·test·HateCheck 입력은 main Stage 1 모델의 예측값입니다.

**Reference 입력은 cross-fitting하지 않습니다** (2026-12-04 수정). $h$와 hpca는 모든 split에서 main Stage 1 encoder의 표현을 쓰고, $h$도 train으로 fit한 quantile 정규화로 [−1, 1]에 맞춥니다. 이전 구현은 train $h$만 inner encoder들에서 가져왔는데, inner encoder마다 표현 공간(좌표축)이 달라 train과 test의 $h$가 서로 다른 공간에 놓였습니다. ĉ는 좌표의 의미가 concept target으로 고정되어 있어 이 문제가 없습니다. 또 정규화하지 않은 $h$는 grid가 [−1, 1]로 고정된 KAN·GAM 입력 범위와 맞지 않았습니다.

**Reference 입력 두 가지** (구현됨):

| 입력  | 정의                                                                                          | 목적                                                                                                                                                             |
| ----- | --------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| $h$ | Stage 1 encoder의 문서 표현 (768차원)                                                         | 제안서의 Reference. Bottleneck 비용(S2)의 상한 비교 대상                                                                                                         |
| hpca  | $h$를 train으로 fit한 PCA로 concept 수(d)만큼 축소한 뒤 Phase A와 같은 quantile 정규화 적용 | **차원은 ĉ와 같고 이름만 없는** 대조군. 비용이 차원 축소에서 오는지, concept 이름의 제약에서 오는지 분리합니다. 768차원 KAN이 너무 느린 문제도 보완합니다 |

---

## 5. Phase A에서 재사용하는 항목

| 항목                                                        | 위치                                                 | 재사용 이유                                                                                           |
| ----------------------------------------------------------- | ---------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| Train/val/test split (OneStopEnglish는 기사 단위 5-fold CV) | `data/splits/`                                     | 두 Phase를 같은 test set에서 비교하기 위해                                                            |
| 라벨 정의, HateCheck 매핑                                   | `data/labels/`                                     | 평가 조건을 일치시키기 위해                                                                           |
| HateCheck 텍스트 정규화 (HateXplain 형식)                   | Phase A 코드                                         | Encoder 입력의 분포를 학습 데이터와 맞추기 위해                                                       |
| Concept 정의와 순서                                         | `configs/phase_a/features/*_v0.yaml`               | ĉ의 각 좌표가 Phase A feature와 같은 의미를 갖도록                                                   |
| Concept target                                              | `data/processed/phase_a/*/features_v0*.parquet`    | Quantile 정규화로 모든 concept의 범위가 [-1, 1]이므로, MSE를 concept 간에 공정하게 합산할 수 있습니다 |
| 정규화 파라미터                                             | `normalizer_v0*.json`                              | ĉ를 원시값 축으로 되돌려 shape function을 그릴 때 사용                                               |
| Stage 2 모델, tuning grid                                   | `src/phase_a/models/`, `configs/phase_a/models/` | 분류기 조건을 Phase A와 동일하게 유지                                                                 |
| RQ1·RQ3 평가 코드                                          | `scripts/run_rq1.py`, `scripts/run_rq3.py`       | 입력 행렬만 교체해 같은 지표를 계산                                                                   |

> **Leakage 주의**: Stage 1은 train split의 concept target만 학습에 사용합니다. Validation은 early stopping에만, test는 최종 평가에만 사용합니다. OneStopEnglish는 fold마다 Stage 1을 따로 학습합니다.

---

## 6. Design Decisions

모두 `[제안]`이며 팀 확인이 필요합니다.

| 결정                               | 제안                                                                                                   | 근거                                                                                                                  |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------- |
| **Encoder**                  | `roberta-base` (125M)를 세 task에 공통으로 사용                                                      | RTX 4080 SUPER(16GB)에서 충분히 빠르게 학습할 수 있습니다. Task마다 encoder가 다르면 task 간 결과 비교가 어려워집니다 |
| **문서 표현 $h$**          | Token 표현의 평균 pooling                                                                              | `[CLS]` 하나보다 문서 전체 통계(비율형 feature)를 예측하기에 적합합니다                                             |
| **긴 문서 (OneStopEnglish)** | 512 token 단위로 나눠 encoding한 뒤, chunk 표현을 평균 pooling                                         | 기사가 512 token을 넘는 경우가 많습니다. 텍스트를 자르면 `text_length` 같은 문서 전체 concept를 예측할 수 없습니다  |
| **Concept head 구성**        | Phase A의 feature group(task-specific / lexical·surface / syntactic·discourse)별 linear head, K=2–3 | 제안서의 "K개 head가 feature group을 예측"과 일치합니다. Head를 단순하게 두면 표현력이 encoder에 집중됩니다           |
| **Stage 2 분류기**           | Linear, GAM, MLP, KAN-1, KAN-deep                                                                      | RQ2·RQ3의 비교 대상을 모두 포함합니다 (§2.2)                                                                        |
| **Seed**                     | Stage 1 encoder seed 3개. Stage 2는 encoder마다 seed 하나를 짝지어 학습                                | 일정 안에 끝내기 위한 선택입니다. Phase A(seed 5개)와 다르다는 점을 보고서에 명시합니다                               |
| **의존성**                   | `transformers` 추가 (`uv add transformers`)                                                        | 현재 환경에 없습니다. `uv.lock`과 `requirements.txt`를 함께 갱신합니다                                            |

---

## 7. Evaluation

| 평가                               | 지표                                                         | 대상                                                    | 비고                                                                                                                                    |
| ---------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| **S1** Concept 예측 품질     | Concept별 test $R^2$, Spearman ρ                          | ĉ vs $c$                                             | 가장 먼저 확인합니다. Train과 test의 $R^2$ 차이도 기록합니다 (§8)                                                                    |
| 예측 성능 (RQ2, S2, S3)            | Accuracy, Macro-F1, AUROC, Micro-F1 (multi-label), HateCheck | 5개 분류기 × {ĉ, $h$}                               | Phase A 결과와 같은 표에 정리합니다                                                                                                     |
| **RQ1** Linguistic alignment | 기대 방향·데이터 방향 일치율                                | ĉ 위의 Linear·GAM·KAN-1 (native), MLP·KAN-deep (PD) | Phase A와 같은 기대 방향 목록과 임계값을 사용합니다                                                                                     |
| **RQ3** Faithfulness         | 비율 AOPC 기반 comprehensiveness ↑, sufficiency ↓          | ĉ 위의 5개 분류기                                      | 기준값 $b$는 Phase A의 train median을 그대로 사용해 비교 가능성을 확보합니다. UNFAIR-ToS는 gold-positive (문장, 라벨) 쌍을 사용합니다 |
| **RQ3** Stability            | Seed 간 Spearman·top-5 Jaccard, perturbation top-5 Jaccard  | ĉ 위의 5개 분류기                                      | Seed 변동에는 encoder 변동이 포함됩니다. Perturbation은 Phase A와 같이 concept 공간에서 σ=0.05 노이즈를 적용합니다                     |

**해석 원칙**: S1에서 $R^2$가 낮은 concept는 RQ1·RQ3 결과를 보고할 때 별도로 표시합니다. 이런 concept에 attribution이 크게 나오더라도, 그 값이 해당 언어학적 의미를 반영한다고 해석할 수 없기 때문입니다.

---

## 8. Risks and Mitigations

| 위험                         | 영향                                                                                                                                                                | 대응                                                                                                                                                                                                                                                                                                                |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Train ĉ 과적합**    | Encoder가 train target을 외우면, Stage 2는 실제보다 정확한 train ĉ로 학습하고 test에서는 오차가 큰 ĉ를 받습니다. 이 분포 차이로 Stage 2 성능이 낮아질 수 있습니다 | Stage 1을 validation concept loss로 early stopping합니다. Train과 test의 $R^2$ 차이를 기록하고, 차이가 크면 train ĉ를 cross-fitting(다른 fold로 학습한 encoder의 예측값 사용)으로 생성합니다. **→ 발생함**: OSE에서 train $R^2$ 0.94, test 0.43. 세 데이터셋 모두 cross-fitting을 적용했습니다 (§12.1) |
| Zero-inflated concept        | 대부분의 값이 −1인 lexicon 계열 feature는 회귀 예측이 평균 근처로 뭉개질 수 있습니다                                                                               | S1에서 concept별로 점검하고, 결과 해석에 함께 보고합니다                                                                                                                                                                                                                                                            |
| OneStopEnglish의 작은 데이터 | Fold당 train이 약 340개라 encoder fine-tuning이 불안정할 수 있습니다                                                                                                | 학습률을 낮게 잡고 epoch 수를 제한합니다. Fold 간 분산을 함께 보고합니다                                                                                                                                                                                                                                            |
| HateXplain 입력 형식         | 텍스트가 소문자 token 리스트이고 문장부호가 거의 없어 사전학습 분포와 다릅니다                                                                                      | Phase A와 같은 형식을 유지합니다. HateCheck도 같은 형식으로 정규화합니다                                                                                                                                                                                                                                            |
| Reference의 $h$ 위 KAN     | 768차원 입력의 KAN은 학습이 느리고 불안정할 수 있습니다                                                                                                             | Phase A의 Adam·minibatch 설정과 early stopping을 적용합니다. 실패하면 MLP만 Reference로 보고합니다. **→ 발생함**: HX의 KAN-1은 1회 학습에 10분 이상 걸렸습니다. HX의 KAN-1·KAN-deep, UT의 KAN-deep은 $h$에서 생략하고 hpca 결과로 대신합니다 (§4, §12.3)                                               |

---

## 9. Schedule

발표 자료 제출 마감(2026-12-06) 기준입니다.

| 날짜       | 작업                                                                       | 산출물                                                    |
| ---------- | -------------------------------------------------------------------------- | --------------------------------------------------------- |
| 12/1–2 ✅ | Stage 1 구현과 학습, S1 concept 품질 평가, cross-fitting                   | `results/phase_b/stage1/`                               |
| 12/2 ✅    | Stage 2와 Reference 학습, 예측 성능 표 (RQ2, S2, S3), concept leakage 점검 | `results/phase_b/stage2/`, `results/phase_b/leakage/` |
| 12/2–3 ✅ | ĉ에 RQ1·RQ3 평가 적용                                                     | `results/phase_b/rq1/`, `results/phase_b/rq3/`        |
| 12/2-5     | 발표 자료 작성. 시간이 남으면 §10 ablation                                | —                                                        |

---

## 10. Optional Ablation

**Concept 구성 비교**: Phase A 단계에서 팀원이 별도로 구현한 버전은 LFTK feature 약 220개를 그대로 사용했습니다. 이 방식을 Phase B의 concept 구성으로 가져와 비교하면, concept bottleneck 연구에서 다루는 trade-off를 확인할 수 있습니다.

| 조건     | Concept                     | 나머지 조건                   |
| -------- | --------------------------- | ----------------------------- |
| 본 실험  | Phase A에서 선정한 24–30개 | 본 문서의 split, 라벨, 정규화 |
| Ablation | LFTK 약 220개               | 동일                          |

> **질문**: Concept을 적게, 의미가 분명하게 고르는 것과 많이 넣는 것 중 무엇이 정확도와 해석 가능성 면에서 유리한가?

OneStopEnglish는 데이터가 작아 분산이 크므로 제외하고, HateXplain과 UNFAIR-ToS에서만 실행합니다. 팀원 버전의 OneStopEnglish split과 원본 데이터에는 leakage가 있으므로 재사용하지 않습니다.

---

## 11. Implementation

### 11.1 실행 파이프라인

```mermaid
flowchart LR
    S1["run_stage1.py<br/>encoder + heads 학습"] --> CF["run_crossfit.py<br/>train ĉ를 out-of-sample로 재생성"]
    CF --> S2["run_stage2.py --input chat<br/>Stage 2"]
    CF --> R["run_stage2.py --input h / hpca<br/>Reference"]
    CF --> LK["run_leakage.py<br/>concept leakage 점검"]
    S2 --> CMP["compare_phase_ab.py<br/>ψ · ĉ · hpca · h 비교"]
    R --> CMP
```

```bash
uv run python scripts/run_stage1.py                       # 21 runs (OSE 5 folds × 3 seeds, HX·UT 3 seeds)
uv run python scripts/run_crossfit.py --datasets onestop unfair_tos hatexplain
uv run python scripts/run_stage2.py                       # Stage 2 (ĉ)
uv run python scripts/run_stage2.py --input hpca          # Reference, PCA-축소 h
uv run python scripts/run_stage2.py --train-input main --datasets onestop unfair_tos hatexplain  # ablation: in-sample train ĉ (§12.9)
uv run python scripts/run_stage2.py --input h --datasets onestop      # Reference, h (5종 전체)
uv run python scripts/run_stage2.py --input h --datasets hatexplain --models linear mlp gam
uv run python scripts/run_stage2.py --input h --datasets unfair_tos --models linear mlp gam kan1
uv run python scripts/run_leakage.py
uv run python scripts/compare_phase_ab.py
uv run python scripts/run_rq1_phase_b.py               # RQ1 (Phase A RQ1 결과가 먼저 필요)
uv run python scripts/run_rq3_phase_b.py               # RQ3 (Phase A RQ3 결과가 먼저 필요)
```

### 11.2 모듈

| 모듈                        | 역할                                                                                                                                                              |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/phase_b/concepts.py` | Phase A feature table에서 concept target을 읽고, head별 concept 분할과 concept 품질 지표($R^2$, Spearman, MAE)를 계산합니다                                     |
| `src/phase_b/encoder.py`  | 510-token chunking, 문서 단위 token 평균 pooling, group별 linear head를 가진 `ConceptModel`을 정의합니다                                                        |
| `src/phase_b/stage1.py`   | Stage 1 학습(MSE, bf16, AdamW, validation MSE early stopping)과 ĉ·h 저장, provenance 기록을 담당합니다                                                          |
| `src/phase_b/crossfit.py` | Train을 3개 inner fold로 나눠 out-of-sample train ĉ를 만듭니다(Reference $h$는 main encoder 것을 씁니다, §4). OSE는 기사 단위 CV fold를 inner fold로 써서 같은 기사의 세 난이도 버전이 갈라지지 않게 하고, HX·UT는 중복 텍스트를 한 fold에 묶습니다 |
| `src/phase_b/stage2.py`   | Phase A table의 X를 ĉ / h / hpca로 바꿔 끼우고, Phase A의 분류기·grid·지표로 tuning과 최종 학습을 수행합니다                                                   |
| `src/phase_b/leakage.py`  | ψ 대비 ĉ의 증분 정보와 잔차 probe로 concept leakage를 측정합니다                                                                                                |
| `src/phase_b/rq1.py`      | Phase A의 RQ1 정의(native·PD shape function, 방향 판정)를 ĉ 위의 Stage 2 모델에 적용하고, 신뢰 concept 표시와 Phase A 비교를 수행합니다                         |
| `src/phase_b/rq3.py` | Phase A의 RQ3 정의(attribution, AOPC faithfulness, seed·perturbation 안정성)를 test ĉ에 적용합니다. 집계는 Phase A와 같은 `phase_a.faithfulness.summarize`를 사용합니다 |

### 11.3 실험 설정 요약

| 항목                    | 설정                                                                                                                |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------- |
| Encoder                 | `roberta-base` (revision 고정, `configs/phase_b/stage1.yaml`)                                                   |
| Stage 1 seed            | 0, 1, 2 (OSE는 fold마다 별도 학습)                                                                                  |
| Stage 2·Reference seed | Encoder seed $s$와 분류기 seed $s$를 짝지어 3회. Phase A(seed 5개)와 비교할 때는 Phase A seed 0–2만 사용합니다 |
| Tuning                  | Encoder seed 0 + 분류기 seed 0으로 grid 전체를 학습하고 validation 점수로 선택합니다 (Phase A와 같은 grid)          |
| Provenance              | Git tree가 커밋 전이므로, 각 run의 `meta.json`에 `src/`·`configs/`의 `code_sha256`을 기록합니다            |

---

## 12. Results (2026-12-02)

수치는 seed(와 OSE fold) 평균입니다. 표기는 OSE·HX가 macro-F1, UT가 micro-F1입니다. 원자료는 `results/phase_b/` 아래에 있습니다.

> **2026-12-04 재실행**: 코드 리뷰에서 찾은 세 문제를 고친 뒤 Stage 1부터 모든 Phase B 결과를 다시 만들었습니다. (1) Reference $h$의 train 입력이 inner encoder 표현이라 test와 다른 공간에 있었고 정규화도 없었습니다(§4). (2) HX·UT의 inner fold가 중복 텍스트를 갈라 놓았습니다(UT 138행, HX 36행). (3) Stage 1 early stopping의 기록 epoch과 복원 epoch이 어긋날 수 있었습니다. ĉ 기반 결과는 대부분 seed 변동 범위 안에서 유지됐습니다. **Reference($h$, hpca) 결과는 크게 올랐고, 그래서 S2(bottleneck 비용)와 차원 통제(ĉ vs hpca)의 결론이 바뀌었습니다**(§12.2). Phase A 결과는 바뀌지 않았습니다.

### 12.1 S1: Concept 예측 품질

| Dataset        | Test $R^2$ 평균 | Test $R^2$ 중앙값 | $R^2 \ge 0.5$ 비율 | Train $R^2$ (in-sample) | Train $R^2$ (cross-fitted) |
| -------------- | ----------------- | ------------------- | -------------------- | ------------------------- | ---------------------------- |
| HateXplain     | 0.914             | 0.947               | 100%                 | 0.977                     | 0.889                        |
| UNFAIR-ToS     | 0.909             | 0.952               | 100%                 | 0.976                     | 0.907                        |
| OneStopEnglish | **0.426**   | 0.407               | **42%**        | 0.939                     | 0.376                        |

- **HX·UT**: 모든 concept을 잘 예측합니다. 가장 낮은 concept도 `propn_ratio`(HX 0.61, UT 0.64)입니다. HateCheck에서도 $R^2$ 0.882를 유지합니다.
- **OSE**: 24개 중 14개 concept의 $R^2$가 0.5 미만입니다. `cconj_ratio`(−0.04), `adv_ratio`(0.02), `mean_dep_length`(0.18)가 가장 낮습니다. Fold당 train 기사가 약 340개뿐이라는 데이터 한계로 보며, 선형 probe도 비슷한 수준(0.38–0.50)이었습니다.
- **Cross-fitting**: In-sample train ĉ의 과적합(OSE 차이 0.52)을 제거했습니다. Cross-fitted train $R^2$는 test보다 약간 낮습니다. Inner model이 train의 2/3만 보기 때문이며, Stage 2 성능을 부풀리지 않는 보수적인 방향입니다.

원자료: `results/phase_b/stage1/summary/{stage1_summary.csv, concept_quality.csv}`

### 12.2 예측 성능: ψ · ĉ · hpca · h (S2, S3)

| 분류기   | OSE ψ / ĉ / hpca / h              | HX ψ / ĉ / hpca / h               | UT ψ / ĉ / hpca / h               |
| -------- | ----------------------------------- | ----------------------------------- | ----------------------------------- |
| Linear   | .785 / .804 / .830 / **.862** | .536 / .546 / .554 / **.604** | .555 / .584 / .573 / .634           |
| GAM      | .790 / .809 / .819 / **.862** | .536 / .540 / .557 / .590           | .565 / .589 / .606 / .657           |
| MLP      | .798 / .799 / .812 / .828           | .560 / .554 / .555 / .595           | .599 / .612 / .620 / .622           |
| KAN-1    | .764 / .801 / .817 / .841           | .530 / .535 / .555 / —             | .589 / .580 / .596 / **.668** |
| KAN-deep | .785 / .778 / .712 / .840           | .550 / .548 / .552 / —             | .551 / .519 / .543 / —             |

"—"는 계산 비용 때문에 생략한 칸입니다(§8). OSE의 fold 간 표준편차는 대부분 ±0.02–0.06입니다. 예외로 hpca + KAN-deep은 ±0.157로, 일부 run에서 학습이 붕괴했습니다.

**S3 (ĉ vs ψ)**: 15개 (데이터셋, 분류기) 조합 중 10개에서 ĉ가 ψ 이상입니다. 일관된 개선은 UT의 Linear·GAM(+0.02–0.03)뿐이고, OSE의 차이는 fold 간 편차 안에 있습니다. KAN-deep은 세 데이터셋 모두에서 ψ보다 낮거나 같습니다(HX −0.002, OSE −0.007, UT −0.033). 단, ĉ의 우위 일부는 concept leakage로 설명됩니다(§12.4). 그래서 "학습된 concept이 고정 feature보다 낫다"로 해석하지 않습니다.

**S2 (ĉ vs h, bottleneck 비용)**: 비용은 **작지 않습니다**. MLP를 제외하면 세 데이터셋 모두에서 $h$가 ĉ보다 0.04–0.09 높습니다(OSE Linear·GAM +0.05, HX Linear +0.06, UT GAM +0.07·KAN-1 +0.09). MLP에서만 비용이 0.01–0.04로 작습니다. AUROC 기준으로는 HX 0.03–0.06, OSE 0.02–0.03, UT 0.00–0.01입니다. 이전 결과(비용 0.01–0.03)는 Reference 입력 버그(§4)로 $h$가 과소평가된 값이었습니다.

**차원 통제 (ĉ vs hpca)**: 같은 차원에서 hpca가 15개 조합 중 13개에서 ĉ 이상입니다(+0.00–0.03, 최대 OSE Linear +0.026·UT KAN-deep +0.024). ĉ가 앞선 것은 UT Linear(+0.011), OSE KAN-deep(+0.066, hpca 쪽 학습 붕괴)뿐입니다. 따라서 S2의 비용은 차원 축소에서 일부(hpca − h), concept 이름의 제약에서 일부(ĉ − hpca) 옵니다. **언어학적 concept으로 요약하는 것이 같은 차원의 비지도 PCA보다 라벨 정보를 더 잘 보존한다는 이전 결론은 철회합니다.** 다만 그 대가(hpca − ĉ)는 0.03 이하로 작고, 그 대신 각 입력 차원에 이름이 붙습니다.

원자료: `results/phase_b/stage2/summary/{phase_a_vs_b.csv, stage2_summary.csv, metrics_all.csv}`

### 12.3 HateCheck (분포 밖 일반화)

| 분류기   | ψ   | ĉ             | hpca           | h    |
| -------- | ---- | -------------- | -------------- | ---- |
| Linear   | .376 | **.412** | .361           | .364 |
| GAM      | .359 | **.409** | .368           | .343 |
| MLP      | .349 | **.364** | .356           | .333 |
| KAN-1    | .365 | **.409** | .367           | —   |
| KAN-deep | .364 | **.404** | .365           | —   |

(HateCheck macro-F1, hateful / non-hateful로 매핑한 결과)

In-distribution에서 가장 좋았던 $h$가 HateCheck에서는 가장 낮거나 그에 가깝습니다. **ĉ는 모든 분류기에서 가장 높습니다**(ψ보다 +0.015–0.05, hpca보다 +0.01–0.05). 이전 결과에서는 hpca가 ĉ와 비슷했지만, 재실행 후에는 hpca가 ψ 수준으로 내려와 ĉ만 앞섭니다. S2에서 잃은 in-distribution 정확도의 일부를 분포 밖 일반화로 돌려받는다는 해석과 일치하지만, HateCheck 한 데이터셋 결과이며 아직 검증하지 않은 가설입니다.

### 12.4 Concept leakage

**질문**: 라벨 없이 학습한 ĉ에 ψ에 없는 라벨 정보가 들어 있는가?

| 검정       | 방법                                                              | 판단 기준                                                                                                               |
| ---------- | ----------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| 증분 정보  | [ψ]와 [ψ, ĉ]를 입력으로 같은 분류기(Linear, MLP)를 학습해 비교 | ĉ를 추가해 성능이 오르면 ĉ에 추가 정보가 있습니다. MLP는 ψ의 단순한 비선형 재표현을 leakage로 오인하는 것을 막습니다 |
| 잔차 probe | ĉ에서 ψ로 선형 설명되는 부분을 뺀 잔차 r⊥만으로 라벨을 예측    | AUROC가 chance(0.5)보다 높으면 leakage가 있습니다                                                                       |

| Dataset | AUROC 이득 ψ → ψ+ĉ (Linear / MLP)         | 잔차만의 AUROC (Linear / MLP) | 잔차 AUROC ≥ 0.55인 concept                                                                             |
| ------- | --------------------------------------------- | ----------------------------- | -------------------------------------------------------------------------------------------------------- |
| OSE     | **+0.016 / +0.017** (MLP 14/15 쌍 양수) | 0.615 / 0.614                 | 4 / 24: `mean_sentence_length`, `mean_dep_length`, `lexical_diversity`, `text_length`            |
| HX      | +0.008 / +0.005                               | 0.598 / 0.650                 | 2 / 30: `rare_word_ratio`, `hurtlex_ethnic_slur`                                                     |
| UT      | +0.009 / +0.003                               | 0.749 / 0.785                 | 10 / 29: `kw_jurisdiction`, `kw_contract_by_using`, `kw_discretion`, `kw_limitation_of_liability`, … |

**결론**: 세 데이터셋 모두에서 leakage가 존재합니다. 다만 분류 성능에 실질적인 영향을 주는 곳은 OSE뿐이고, HX·UT의 증분 이득은 0.01 미만입니다.

**가능한 메커니즘** (가설):

- **UT·HX**: 키워드·lexicon concept의 의미적 일반화입니다. ψ는 정확한 키워드만 세지만, ĉ는 같은 의미의 다른 표현에도 값을 줍니다.
- **OSE**: Encoder가 파악한 전반적인 난이도 신호가 길이·복잡도 concept 여러 개에 조금씩 분산되어 실립니다. 이 때문에 $R^2$ 0.43으로도 분류 성능이 유지된 것으로 보입니다.

원자료: `results/phase_b/leakage/{summary.csv, per_concept.csv, runs.csv}`

### 12.5 RQ1·RQ3 해석 지침

1. **ĉ의 attribution 의미를 명시합니다.** ĉ 위의 "concept k의 기여"는 "encoder가 추정한 concept k의 기여"이며, 언어학적 정의 밖의 정보가 섞여 있을 수 있습니다.
2. **해석에 주의할 concept을 표시합니다.** Test $R^2$ < 0.5(S1)이거나 잔차 AUROC ≥ 0.55(§12.4)인 concept은 RQ1·RQ3 결과에서 표시합니다. 이 기준에 따르면 OSE는 24개 중 절반 이상이 해당하므로, OSE의 Phase B 해석 결과는 보조적으로만 보고합니다.
3. **S3의 OSE 결과를 bottleneck의 이점으로 해석하지 않습니다.** OSE에서 ĉ가 ψ와 비슷하거나 나은 이유는 leakage로 설명됩니다.

### 12.6 RQ1: Linguistic alignment

**방법**: Phase A와 같은 정의를 사용합니다 ([PHASE_A.md §8.1](PHASE_A.md)). Linear·GAM·KAN-1은 native shape function, MLP·KAN-deep은 PD를 사용하고, 방향은 training quantile grid 위의 Spearman ρ(|ρ| ≥ 0.3)로 판정합니다. 달라진 점은 세 가지입니다.

- Grid와 PD 기준 샘플은 각 모델이 실제로 학습한 cross-fitted train ĉ에서 뽑습니다.
- Phase A도 seed 0–2만 사용해 run 집합을 맞춥니다.
- §12.5의 기준으로 신뢰하기 어려운 concept을 제외한 **신뢰 쌍** 결과를 따로 보고합니다. 신뢰 쌍은 OSE 32쌍 중 12쌍, HX 17쌍 중 16쌍, UT 18쌍 중 9쌍입니다.

**정합률 (기대 방향과 일치하는 쌍의 비율), Phase A → Phase B**

| 분류기        | OSE 전체 / 신뢰         | HX 전체 / 신뢰          | UT 전체 / 신뢰            |
| ------------- | ----------------------- | ----------------------- | ------------------------- |
| Linear        | .69 → .71 / .60 → .55 | .65 → .67 / .62 → .65 | .94 → 1.00 / .89 → 1.00 |
| GAM           | .68 → .70 / .50 → .53 | .65 → .55 / .62 → .52 | .91 → .98 / .81 → .96   |
| MLP (PD)      | .69 → .72 / .52 → .56 | .59 → .59 / .56 → .56 | .96 → 1.00 / .93 → 1.00 |
| KAN-1         | .69 → .66 / .52 → .44 | .37 → .47 / .33 → .44 | .89 → .91 / .78 → 1.00  |
| KAN-deep (PD) | .65 → .52 / .50 → .28 | .39 → .49 / .35 → .46 | .91 → .94 / .81 → .89   |

쌍이 적어 1쌍이 0.06–0.10에 해당하므로, ±0.1 이내의 차이는 해석하지 않습니다.

**관찰**

1. **전반적인 정합률은 Phase A와 비슷합니다.** UT는 Phase B에서 같거나 높고(신뢰 쌍 기준 0.89–1.00), HX는 KAN 계열이 약 0.1 높고 GAM이 약 0.1 낮으며 나머지는 같습니다.
2. **OSE의 KAN 계열만 낮아졌고, KAN-deep이 가장 크게 낮아졌습니다** (신뢰 쌍 KAN-1 .52 → .44, KAN-deep .50 → .28). 원인은 반대 방향(opposite)이 아니라 flat 판정의 증가입니다(전체 쌍 기준 flat 비율 KAN-1 0.09 → 0.17, KAN-deep 0.13 → 0.35). 일부 encoder seed에서 edge function의 크기가 매우 작아집니다.
3. **Phase B의 shape function은 더 매끄럽지만 seed 간 변동이 큽니다** (`results/phase_b/rq1/figures/kan1_*.png`). Phase A는 입력 ψ가 고정이어서 세 seed의 곡선이 거의 겹치지만 출렁임이 많습니다. Phase B는 대부분 단조로운 sigmoid 형태인 대신, encoder seed마다 입력 ĉ가 달라 곡선의 크기와 위치가 달라집니다. 이 변동은 RQ3 stability에서 정량화합니다.
4. **두 Phase가 학습한 방향은 대체로 일치합니다.** 같은 (concept, class)에서 방향이 일치하는 비율(신뢰 쌍)은 Linear·GAM·MLP가 0.77–0.98, KAN-1이 0.58–0.81, KAN-deep이 0.48–0.78입니다. 방향이 정반대로 뒤집힌 비율은 대부분 11% 이하이며, OSE Linear(23%)만 예외입니다.

원자료: `results/phase_b/rq1/{phase_ab_rates.csv, phase_ab_direction.csv, alignment_summary.csv, alignment_detail.csv, concept_flags.csv}`

### 12.7 RQ3: Faithfulness & Stability

**방법**: Phase A의 정의를 그대로 사용합니다 ([PHASE_A.md §8.3](PHASE_A.md), `src/phase_a/faithfulness.py`). 달라진 점은 다음과 같습니다.

- 평가 입력은 각 run의 encoder seed가 예측한 test ĉ입니다.
- 기준점 $b$는 Phase A의 train median을 그대로 사용합니다(§7). "concept 제거"가 두 Phase에서 같은 값을 뜻하도록 하기 위해서입니다.
- Phase B의 seed는 encoder와 분류기를 함께 바꿉니다. 그래서 Phase A에서 결정적이라 제외했던 Linear도 seed 안정성에 포함합니다. **Linear 행은 encoder 변동만의 영향**을 보여 줍니다.
- Phase A는 seed 0–2와 그 안의 seed 쌍만 사용해 비교합니다.

**Faithfulness** (comprehensiveness AOPC를 전체 효과 $p(x) - p(b)$에 대한 비율로 나타낸 값, 높을수록 faithful)

| 데이터셋 | native·IG (A → B) | eq3 (A → B) | 무작위 순위 (B) |
| --- | --- | --- | --- |
| HX | .91–.98 → .92–.97 | .70–.75 → .74–.80 | .15–.19 |
| UT | .96–.98 → .96–.99 | .92–.94 → .84–.93 | .25–.29 |
| OSE | .71–.79 → .68–.79 | .69–.76 → .76–.79 | .15–.19 |

**Seed 안정성** (seed 쌍 간 전역 중요도의 Spearman, A → B)

| 분류기 | OSE | HX | UT |
| --- | --- | --- | --- |
| Linear | — → .82 | — → .99 | — → .99 |
| GAM | .99 → .87 | 1.00 → .98 | .99 → .96 |
| MLP (IG) | .93 → .80 | .95 → .90 | .98 → .95 |
| KAN-1 (native) | .95 → .77 | .90 → .94 | 1.00 → .97 |
| KAN-deep (IG) | .88 → .67 | .91 → .87 | .88 → .88 |

**Perturbation 안정성** (σ = 0.05 노이즈 전후 attribution 순위의 Spearman): 두 Phase 모두 .93–1.00으로 차이가 없습니다.

**관찰**

1. **Faithfulness는 Phase A 수준으로 유지됩니다.** Phase 간 차이는 대부분 ±0.05 이내이고(예외: UT KAN-deep eq3 .89 → .84), 모든 방식이 무작위 순위보다 훨씬 높습니다. 제안서의 eq3는 native·IG보다 덜 faithful하며, 이 결과는 Phase A와 같습니다.
2. **Encoder seed가 새로운 불안정 요인입니다.** HX·UT에서는 seed 안정성이 Phase A와 비슷합니다(대부분 0.9 이상). OSE에서는 모든 분류기에서 떨어졌고, KAN-deep은 0.67까지 낮아졌습니다. HX MLP(.95 → .90)도 다소 낮아졌습니다.
3. **OSE의 불안정은 두 요인이 겹친 결과입니다.** Encoder 변동만의 영향(Linear .82)에 비선형 분류기의 변동이 더해집니다. S1에서 concept 예측이 약했던 것($R^2$ 0.43)과 RQ1 그림의 seed 간 흔들림(§12.6 관찰 3)이 함께 반영된 결과입니다.
4. **Encoder를 고정하면 안정성이 Phase A 수준으로 돌아옵니다** (`scripts/run_rq3_encfixed.py`). Encoder를 seed 0으로 고정하고 분류기 seed(0, 1, 2)만 바꿔 같은 지표를 다시 계산했습니다. Tuning된 hyperparameter는 main run과 같습니다.

   | 분류기 (방법) | OSE: A / B 고정 / B main | HX: A / B 고정 / B main | UT: A / B 고정 / B main |
   | --- | --- | --- | --- |
   | GAM | .99 / .99 / .87 | 1.00 / 1.00 / .98 | .99 / .99 / .96 |
   | MLP (IG) | .93 / .92 / .80 | .95 / .96 / .90 | .98 / .98 / .95 |
   | KAN-1 (native) | .95 / .93 / .77 | .91 / .96 / .94 | 1.00 / 1.00 / .97 |
   | KAN-deep (IG) | .88 / .80 / .67 | .91 / .89 / .87 | .88 / .84 / .88 |

   (값: seed 쌍 간 전역 중요도의 Spearman. "B 고정"은 분류기 seed만, "B main"은 encoder와 분류기 seed를 함께 바꾼 결과입니다.)

   - **OSE의 안정성 하락은 대부분 encoder 변동에서 옵니다.** 분류기 seed만 바꾸면 GAM·MLP·KAN-1이 Phase A와 비슷한 수준(.92–.99)입니다. Encoder까지 바꾸면 .77–.87로 떨어집니다. HX·UT에서도 대부분의 칸에서 B 고정 ≥ B main입니다.
   - **KAN-deep은 encoder를 고정해도 OSE·UT에서 덜 안정적입니다.** OSE .80, UT .84로, 같은 조건의 Phase A(.88, .88)보다 낮습니다. HX는 .89로 Phase A(.91)와 비슷합니다. 이전 결과의 HX .71은 재실행 후 재현되지 않았습니다(HX의 tuning이 hidden 4 → 16을 선택, §12.8). ĉ 위에서 KAN-deep은 분류기 자체의 불안정성이 남아 있으며, 이는 §12.8의 최적화 문제와 일치합니다.

원자료: `results/phase_b/rq3/{phase_ab_faithfulness.csv, phase_ab_stability.csv, faithfulness_summary.csv, stability_summary.csv, *_detail.csv}`, `results/phase_b/rq3_encfixed/{comparison.csv, seed_detail.csv}`

### 12.8 RQ2: Nonlinear Interaction

**방법**: Phase A §8.2의 비교 구성을 그대로 사용합니다. 같은 (fold, seed) run끼리 짝지어 차이를 구하고 평균합니다. Phase B에서는 한 쌍이 같은 Stage 1 encoder seed를 공유하므로, encoder 변동은 차이에서 상쇄됩니다. 두 Phase 모두 seed 0–2를 사용합니다 (`scripts/run_rq2.py`).

**짝지은 차이** (OSE·HX macro-F1, UT micro-F1, 괄호는 양수인 쌍의 비율)

| 비교 | 분리하려는 요인 | OSE A / B | HX A / B | UT A / B |
| --- | --- | --- | --- | --- |
| GAM − Linear | 단변수 비선형성 | +.005 / +.004 | −.001 / −.006 | +.010 / +.006 |
| KAN-1 − GAM | 같은 additive 구조에서 함수족 차이 | −.025 / −.008 | −.005 / −.005 | **+.024 (3/3)** / −.009 |
| KAN-deep − KAN-1 | **Feature 상호작용** `[확정]` | +.021 / −.023 | **+.020 (3/3)** / **+.013 (3/3)** | **−.038** / **−.061** |
| KAN-deep − MLP | 상호작용 학습 구조 차이 | −.013 / −.021 | −.010 / −.006 (0/3) | **−.048** / **−.093** |
| MLP − GAM | 상호작용 일반 (black-box) | +.008 / −.010 | **+.025 (3/3)** / **+.015 (3/3)** | **+.034 (3/3)** / **+.023 (3/3)** |

OSE는 fold 간 표준편차가 0.03–0.05여서 모든 차이가 잡음 범위 안에 있습니다.

**KAN의 희소성** (seed 0–2 평균)

| 데이터셋 | 모델 | Pruning 채택률 A / B | 최종 active edge A / B |
| --- | --- | --- | --- |
| HX | KAN-1 | 100% / 100% | 43 / 45 (90개 중) |
| HX | KAN-deep | 100% / 100% | 98 / 107 (528개 중) |
| OSE | KAN-1 | 0% / 13% | 72 / 65 (72개 중) |
| OSE | KAN-deep | 7% / 40% | 312 (324개 중) / 132 (238개 중) |
| UT | KAN-1 | 0% / 0% | 232 / 232 (232개 중) |
| UT | KAN-deep | 0% / 67% | 592 / 257 (592개 중) |

**관찰**

1. **상호작용 자체는 HX·UT에서 두 Phase 모두 도움이 됩니다.** MLP가 GAM보다 일관되게 높습니다(+0.015–0.034, 모든 쌍 양수). 단변수 비선형성(GAM − Linear)의 이득은 거의 없습니다.
2. **KAN-deep이 상호작용을 활용하는지는 데이터셋에 따라 다릅니다.** HX에서는 두 Phase 모두 KAN-deep이 KAN-1보다 높습니다(A +0.020, B +0.013, 모든 쌍 양수). 이전 결과(Phase B −0.001)와 달라진 점입니다. UT에서는 두 Phase 모두 KAN-deep이 KAN-1보다 낮고, Phase B에서 격차가 더 큽니다(−0.061). OSE는 잡음 범위 안입니다.
3. **UT에서의 열세는 pruning이 아니라 최적화·탐색 문제로 보입니다.** Pruning 전 성능도 낮습니다(UT Phase B: pruning 전 0.534, 후 0.519). 재실행 전 Phase B HX에서는 tuning이 hidden 4를 선택했지만, 재실행 후에는 Phase A와 같은 16을 선택했고 HX의 KAN-deep − KAN-1 차이도 양수로 돌아왔습니다. HX KAN-deep의 tuning 결과가 Stage 1 재학습만으로 바뀔 만큼 불안정하다는 뜻이기도 합니다.
4. **UT에서 KAN-1의 우위가 사라졌습니다.** Phase A에서는 KAN-1이 GAM보다 +0.024 높아 "가장 좋은 해석 가능 모델"이었지만, Phase B에서는 GAM보다 약간 낮습니다(−0.009, 잡음 범위). ĉ가 ψ보다 매끄러운 분포를 가지므로(§12.6 관찰 3), GAM의 계단형 함수만으로도 충분해진 것으로 해석할 수 있습니다(가설).
5. **RQ2에 대한 답**: 두 Phase 모두에서 "KAN이 GAM보다 추가로 갖는 표현력"의 이득은 일관되지 않습니다. 상호작용의 이득은 존재하지만(MLP − GAM), 현재 KAN-deep 학습 설정은 그 이득을 HX에서만 얻고 UT에서는 얻지 못합니다. 따라서 "읽을 수 있는 비선형성 vs 불투명한 상호작용"이라는 질문에는 **읽을 수 있는 KAN-deep이 불투명한 MLP의 상호작용 이득을 따라잡지 못한다**는 것이 현재 결과입니다.

**Parameter-matched MLP** `[확정]` (`scripts/run_param_matched.py`): 각 (Phase, 데이터셋, fold)에서 KAN-deep의 최종 파라미터 수에 맞춰 1층 MLP의 폭을 정하고, 학습률·weight decay는 tuning된 MLP 값을 그대로 쓴 뒤 seed 0–2로 학습했습니다.

| Phase | 데이터셋 | 파라미터 수 (matched MLP / KAN-deep) | Matched MLP | Tuned MLP | KAN-deep | Matched − KAN-deep (양수 비율) |
| --- | --- | --- | --- | --- | --- | --- |
| A | OSE | 4,819 / 4,817 | .793 | .798 | .785 | +.008 (60%) |
| A | HX | 5,375 / 5,390 | .554 | .560 | .550 | +.004 (33%) |
| A | UT | 8,292 / 8,288 | .598 | .599 | .551 | **+.046 (100%)** |
| B | OSE | 3,150 / 3,154 | .798 | .799 | .778 | +.021 (60%) |
| B | HX | 5,715 / 5,698 | .561 | .554 | .548 | **+.013 (100%)** |
| B | UT | 6,202 / 6,216 | .603 | .612 | .519 | **+.085 (100%)** |

6. **KAN-deep이 MLP보다 낮은 이유는 모델 크기가 아닙니다.** 파라미터 수를 KAN-deep과 같게 줄여도 MLP 성능은 tuning된 MLP와 거의 같습니다(차이 ±0.009). 따라서 KAN-deep의 열세는 같은 크기에서도 유지되며, Phase B에서 더 큽니다(HX +.013, UT +.085, 모든 쌍에서 MLP 우세). 이 결과는 관찰 3의 "최적화·탐색 문제" 해석을 뒷받침합니다.

원자료: `results/phase_b/rq2/{pairwise.csv, kan_sparsity.csv, param_matched.csv, param_matched_runs.csv}`

### 12.9 Cross-fitting ablation: In-sample train ĉ

`[확정]` Cross-fitting이 Stage 2 성능에 실제로 영향을 주는지 확인하기 위해, train 입력만 in-sample ĉ(main Stage 1 모델이 학습 중에 본 train 텍스트에 대한 예측값)로 바꿔 Stage 2 전체(5종 분류기, tuning 포함)를 다시 학습했습니다. Val·test·HateCheck 입력은 두 조건이 같습니다. 아래 값은 같은 (fold, seed) 쌍에서 계산한 in-sample − cross-fitted 차이의 평균이며, 괄호는 in-sample이 더 높은 쌍의 비율입니다.

| 분류기 | OSE macro-F1 (n=15) | HX macro-F1 (n=3) | UT micro-F1 (n=3) | HX HateCheck macro-F1 |
| --- | --- | --- | --- | --- |
| Linear | +.023 (73%) | −.002 (0%) | +.003 (67%) | −.010 |
| GAM | −.009 (40%) | +.004 (67%) | **+.027 (100%)** | −.007 |
| MLP | +.020 (73%) | +.002 (67%) | +.003 (33%) | +.005 |
| KAN-1 | **−.029 (33%)** | +.006 (67%) | +.009 (100%) | −.009 |
| KAN-deep | +.018 (67%) | +.002 (67%) | +.004 (67%) | −.030 |

AUROC 차이는 OSE를 제외하면 모두 ±0.007 이내입니다(OSE: KAN-1 −.012, KAN-deep +.015, Linear +.013).

**관찰**

1. **§8에서 우려한 "분포 차이로 인한 성능 하락"은 대부분의 분류기에서 나타나지 않았습니다.** OSE는 in-sample train $R^2$(0.94)와 test $R^2$(0.43)의 차이가 가장 큰 데이터셋인데도, Linear·MLP·KAN-deep은 in-sample ĉ로 학습했을 때 오히려 약간 높습니다(+.018–.023). 깨끗한 train ĉ가 label과의 관계를 더 선명하게 보여 주고, test의 잡음은 정규화된 분류기가 어느 정도 흡수하는 것으로 보입니다(가설).
2. **KAN-1만 OSE에서 in-sample ĉ에 일관되게 민감합니다**(−.029, in-sample이 높은 쌍 33%). 이전 결과에서 보였던 "UT의 KAN은 모든 쌍에서 in-sample이 낮다"는 재실행 후 재현되지 않았습니다(UT KAN-1 +.009, KAN-deep +.004). n=3인 HX·UT의 차이는 대부분 ±0.01 이내이며, UT GAM(+.027, 3/3)만 예외입니다.
3. **HateCheck에서는 in-sample이 대체로 약간 낮습니다**(−.007 – −.030, MLP 제외). 분포 밖 일반화에는 cross-fitting이 미세하게 유리합니다.
4. **결론**: Cross-fitting은 Stage 2 정확도를 체계적으로 올리지도 내리지도 않으며, 차이는 대부분 seed 간 변동 수준(±0.03)이고 방향도 분류기·데이터셋마다 다릅니다. 따라서 §12.2의 ψ 대비 ĉ 결과는 cross-fitting 선택에 크게 좌우되지 않습니다. Cross-fitting은 train과 test 입력의 생성 과정을 일치시키는 원칙적인 설정이므로 주 결과는 cross-fitted 설정을 유지합니다.

원자료: `results/phase_b/stage2/summary/metrics_all.csv` (`input = chat` vs `chat_insample`), runs: `results/phase_b/stage2/runs/B-*-chat_insample-*`
