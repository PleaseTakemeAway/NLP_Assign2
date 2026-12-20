# Phase A — Handcrafted Linguistic Features + KAN

> 이 문서는 Phase A의 **기술 명세, 실험 가이드, 재현성 기준**입니다. 프로젝트 전체 개요와 협업 규칙은 [README.md](../README.md)를 참고하세요.

**표기 규칙**

| 표기 | 의미 |
| --- | --- |
| `[확정]` | 제안서(`proposal/proposal.pdf`) 또는 발표 자료(`proposal/KAN.md`)에 명시된 내용 |
| `[제안]` | 문서 작성 시점에 제시한 구현 방안이며, 팀 합의가 필요함 |
| `[예시]` | 이해를 돕기 위한 가상의 값이며, 데이터에서 관측한 값이 아님 |
| `TODO` / `미정` | 아직 결정되지 않은 사항 |

**문서 상태**: 2026-11-25 작성. 현재 저장소에는 구현 코드, 데이터, 실험 결과가 **없습니다.** 따라서 이 문서의 모든 실험 항목은 계획입니다.

---

## 목차

1. [Phase A Overview](#1-phase-a-overview)
2. [Mathematical Problem Definition](#2-mathematical-problem-definition)
3. [Dataset Preparation](#3-dataset-preparation)
4. [Linguistic Feature Extraction](#4-linguistic-feature-extraction)
5. [Baseline Models](#5-baseline-models)
6. [KAN Training Procedure](#6-kan-training-procedure)
7. [Feature Attribution and Interpretability](#7-feature-attribution-and-interpretability)
8. [Evaluation Methodology](#8-evaluation-methodology)
9. [Experimental Design](#9-experimental-design)
10. [Experiment Results Management](#10-experiment-results-management)
11. [Integration with Phase B](#11-integration-with-phase-b)
12. [Implementation Checklist](#12-implementation-checklist)
13. [Open Questions and Risks](#13-open-questions-and-risks)

---

## 1. Phase A Overview

### 1.1 Phase A란 무엇인가

Phase A는 텍스트를 **규칙 기반으로 추출한 linguistic feature vector**로 변환한 뒤, 같은 vector 위에서 Linear, GAM, MLP, KAN 네 분류기를 학습하고 비교하는 단계입니다. `[확정]`

```mermaid
flowchart LR
    subgraph DATA["1. Data"]
        T["Raw text t_n"] --> S["Fixed split<br/>train / val / test"]
    end
    subgraph FEAT["2. Fixed Feature Extraction ψ"]
        S --> NLP["Tokenize / POS / Dependency parse"]
        NLP --> F["LFTK + task-specific features"]
        F --> N["Normalization<br/>(fit on train only)"]
        N --> X["x ∈ R^d + feature_spec"]
    end
    subgraph CLF["3. Classifiers (same x)"]
        X --> L["Linear"]
        X --> G["GAM"]
        X --> M["MLP"]
        X --> K["KAN (1-layer / deeper)"]
    end
    subgraph EVAL["4. Evaluation"]
        L & G & M & K --> P["Predictive metrics"]
        L & G & M & K --> E["Attributions e, g, s"]
        E --> FA["Faithfulness"]
        E --> ST["Stability"]
        E --> LA["Linguistic Alignment"]
    end
    X -. "concept targets" .-> PB["Phase B"]
```

### 1.2 왜 handcrafted linguistic feature를 사용하는가

- **설명 단위가 의미를 가집니다.** 각 feature는 "평균 의존 거리", "희귀어 비율"처럼 이미 알려진 언어학적 의미를 가지므로, 학습된 edge function이 전문가의 기대와 일치하는지 직접 확인할 수 있습니다. `[확정]`
- **차원이 낮습니다.** LFTK는 약 200개 feature를 제공하며, task별로 그 일부만 사용합니다. 따라서 원 KAN 연구가 다룬 저차원 설정과 비슷한 조건에서 KAN을 평가할 수 있습니다.
- **입력이 고정되어 있습니다.** Feature extractor $\psi$는 학습되지 않으므로, 모델 간 차이를 **분류기 구조의 차이만으로** 해석할 수 있습니다.
- **선행 근거가 있습니다.** Handcrafted feature는 가독성 평가에서 여전히 경쟁력 있는 성능을 보입니다 (Vajjala & Lučić, 2018).

### 1.3 Phase A가 검증하려는 것

| RQ | Phase A에서의 역할 |
| --- | --- |
| **RQ1** Feature Interpretability | KAN의 first-layer edge function을 각 feature의 shape function으로 보고, 언어학적 기대와 비교합니다. |
| **RQ2** Nonlinear Interaction | 1-layer KAN, deeper KAN, GAM, MLP의 성능을 비교하여 상호작용 학습이 정확도를 높이는지 확인합니다. |
| **RQ3** Faithfulness & Stability | KAN attribution과 Linear·GAM의 native 설명(그리고 MLP의 post-hoc 설명)의 faithfulness와 stability를 비교합니다. |

### 1.4 왜 네 분류기를 비교하는가

네 모델은 **상호작용 표현력**과 **설명 방식**이라는 두 축에서 서로 다른 위치를 차지합니다.

| | 설명이 구조에 내장됨 (native) | 설명을 사후 추정함 (post-hoc) |
| --- | --- | --- |
| **상호작용 없음 (additive)** | Linear, GAM, 1-layer KAN | — |
| **상호작용 학습** | Deeper KAN (연구 대상) | MLP |

Deeper KAN이 "상호작용을 학습하면서도 native 설명을 제공한다"는 주장이 성립하려면, MLP 수준의 성능과 GAM 수준의 설명 품질을 **동시에** 보여야 합니다.

### 1.5 Phase B와의 연결

Phase B는 Phase A의 feature extractor $\psi$를 학습된 concept predictor로 대체합니다. Phase B의 Stage 1은 $c=\psi(t)$를 정답으로 사용하므로, **Phase A의 feature 정의가 Phase B의 concept 정의가 됩니다.** 인계 항목은 [§11](#11-integration-with-phase-b)에 정리했습니다.

---

## 2. Mathematical Problem Definition

### 2.1 목적

Phase A의 문제는 "텍스트를 의미가 명확한 수치 vector로 바꾼 뒤, 그 vector에서 라벨을 예측하고, 예측 근거를 feature 단위로 설명하는 것"입니다.

### 2.2 정의 `[확정]`

라벨이 있는 corpus는 다음과 같습니다.

```math
\mathcal{D} = \{(t_n, y_n)\}_{n=1}^{N}
```

고정된 linguistic feature extractor는 텍스트를 $d$차원 vector로 변환합니다.

```math
\mathbf{x} = \psi(t) \in \mathbb{R}^{d}
```

분류기 $f$는 feature vector를 클래스 확률로 변환합니다.

```math
f(\mathbf{x}) = \hat{\mathbf{p}} \in \Delta^{C-1}, \qquad \hat{y} = \arg\max_c \hat{p}_c
```

| 기호 | 의미 |
| --- | --- |
| $t$ ($t_n$) | 입력 텍스트 (문장, 게시글, 문서 등 데이터셋에 따라 단위가 다름) |
| $y$ ($y_n$) | 정답 라벨. Multi-label task에서는 라벨 집합 $y_n \subseteq \{1,\dots,C\}$ |
| $N$ | 샘플 수 |
| $\psi$ | 학습되지 않는 고정 feature extractor (규칙, 사전, 파서 기반) |
| $d$ | Feature 차원 (task별로 다르며 `TODO`) |
| $\mathbf{x}$ | Linguistic feature vector. 각 좌표 $x_i$는 알려진 언어학적 의미를 가짐 |
| $f$ | 분류기 (Linear, GAM, MLP, KAN 중 하나) |
| $C$ | 클래스 수 |
| $\Delta^{C-1}$ | $C$개 클래스 확률의 simplex (합이 1인 확률 vector 집합) |

> UNFAIR-ToS는 **8-label multi-label로 확정**되었으므로, softmax 대신 라벨별 sigmoid 확률 $\hat{p}_c \in [0,1]$을 사용합니다 ([§3.3](#33-unfair-tos)). 이 경우 $\hat{\mathbf{p}}$는 simplex 위의 확률 vector가 아니며, 라벨별로 독립적인 확률입니다.

### 2.3 설명 객체 `[확정]`

각 모델은 예측과 함께 세 종류의 설명을 제공합니다.

| 기호 | 이름 | 의미 |
| --- | --- | --- |
| $e(f,\mathbf{x}) \in \mathbb{R}^d$ | Local attribution | 하나의 입력에서 각 feature가 예측에 기여한 정도 |
| $g(f) \in \mathbb{R}^d$ | Global importance | 데이터 전체에서의 feature 중요도 순위 |
| $s_i(x_i)$ | Shape function | Feature $i$ 하나가 출력을 어떻게 움직이는지 나타내는 함수 |

KAN은 이 세 가지를 edge function에서 직접 얻고, MLP는 post-hoc으로 추정해야 합니다.

### 2.4 예시: 문장에서 예측까지 `[예시]`

아래 값은 모두 설명을 위한 가상의 값입니다.

**입력 문장**

> "The committee, which had been debating the proposal for several hours, finally reached a decision."

**Step 1 — Feature 추출** ($\psi$)

| $i$ | Feature | 원시값 `[예시]` | 표준화 값 `[예시]` |
| --- | --- | --- | --- |
| 1 | Sentence length (words) | 15 | +0.8 |
| 2 | Mean dependency length | 3.1 | +1.2 |
| 3 | Rare-word ratio | 0.13 | +0.4 |
| 4 | Hate-lexicon count | 0 | −0.3 |

```math
\mathbf{x} = [0.8,\ 1.2,\ 0.4,\ -0.3]^\top \in \mathbb{R}^4
```

**Step 2 — 분류** ($f$). 예를 들어 3단계 가독성 분류에서 KAN `[4, 3, 3]`이 다음 확률을 출력할 수 있습니다.

```math
f(\mathbf{x}) = [0.10,\ 0.25,\ 0.65] \;\Rightarrow\; \hat{y} = \text{Advanced}
```

**Step 3 — 설명**. Attribution이 $e(\mathbf{x}) = [0.9, 1.4, 0.3, 0.0]$이라면, 이 예측의 주요 근거는 "의존 거리가 긴 구문"과 "긴 문장"이라고 해석합니다. 이 해석이 실제 예측 메커니즘과 일치하는지는 [§8.3](#83-rq3-faithfulness-and-stability)에서 검증합니다.

---

## 3. Dataset Preparation

### 3.0 공통 원칙

**모든 모델이 같은 split을 사용해야 합니다.** Split이 다르면 모델 간 성능 차이가 모델 구조 때문인지 데이터 차이 때문인지 구분할 수 없습니다. 따라서 split은 한 번 생성하여 파일(`sample_id → split`)로 고정하고, 네 모델과 Phase B가 모두 이 파일을 읽도록 합니다.

**확정된 split 정책 (2026-11-28)** — `scripts/make_splits.py`가 `data/splits/*.csv`를 생성하며, 이 파일은 git으로 관리합니다. 상세 형식은 [data/README.md §4](../data/README.md#4-split)를 참고하세요.

| Dataset | Split 방식 | 크기 (train / val / test) |
| --- | --- | --- |
| OneStopEnglish | **기사 단위 grouped 5-fold CV**. Fold $k$에서 test = fold $k$, val = fold $(k+1) \bmod 5$, train = 나머지 3개 fold | 339–342 / 111–114 / 111–114 (fold별) |
| HateXplain | 공식 split (`post_id_divisions.json`) | 15,383 / 1,922 / 1,924 |
| UNFAIR-ToS | 공식 split (LexGLUE) | 5,532 / 2,275 / 1,607 |
| HateCheck | 전체를 test로만 사용 | — / — / 3,728 |

- **CV를 선택한 이유**: 텍스트가 567개뿐이라 단일 split의 test(약 84–114개)로는 추정 분산이 큽니다. CV를 쓰면 모든 텍스트가 정확히 한 번씩 test에 들어갑니다. Feature 기반 모델이라 실험 수가 5배가 되어도 비용 부담이 작습니다.
- **중복 샘플 처리**: HateXplain·UNFAIR-ToS의 val/test 중 train과 정규화 텍스트가 같은 샘플(각각 9개, 51개)은 공식 split에 그대로 두고 `dup_of_train=1` 플래그만 붙입니다. 주 결과는 공식 split 기준으로 보고하고, 중복을 제외한 test 결과는 민감도 분석으로 함께 보고합니다.

**Data leakage 방지** `[제안]`

| Leakage 경로 | 위험 | 대응 |
| --- | --- | --- |
| 정규화 통계 | Test 분포 정보가 학습에 유입됨 | Scaler를 **train split에서만** fit하고 val/test에는 transform만 적용 |
| Feature selection | Test 라벨 정보로 feature를 고름 | Feature 선택은 train(또는 train 내부 CV)에서만 수행 |
| Lexicon 구축 | 데이터 라벨에서 만든 사전이 test 정보를 포함함 | 외부 사전을 사용하거나, train split에서만 구축 |
| 결측값 대체 | Test 통계로 대체값을 계산함 | Train 통계로만 계산 |
| 그룹 중복 | 같은 원문의 변형이 train과 test에 동시에 존재함 | 그룹 단위 split (OneStopEnglish에서 특히 중요) |
| Hyperparameter tuning | Test 성능으로 설정을 고름 | Validation으로만 선택하고, test는 최종 1회 평가 |

### 3.1 OneStopEnglish

| 항목 | 내용 |
| --- | --- |
| Task | Readability Assessment `[확정]` |
| 라벨 | Elementary / Intermediate / Advanced 3클래스. 기사 189개 × 3수준 = 텍스트 567개 (확인됨) |
| 입력 단위 | 문서(기사) 단위로 분류할지, 문장 단위로 분류할지 `TODO` |
| 후보 feature `[예시]` | 평균 문장 길이, 평균 의존 거리, 희귀어 비율, type-token ratio, 음절 수 기반 지표, 품사 비율 |
| 평가 요구사항 | Accuracy, Macro-F1. 5개 fold 결과의 평균 ± 표준편차로 보고. 라벨이 순서형이므로 인접 수준 혼동을 확인하는 confusion matrix 분석을 권장 `[제안]` |
| 알려진 한계 | 텍스트 567개의 소규모 corpus이므로 test 추정 분산이 큼 → grouped 5-fold CV로 결정. **같은 기사의 세 버전이 서로 다른 split에 들어가면 leakage가 발생**하므로 기사 단위 그룹 split이 필요. 공식 split 없음 (확인됨). **Intermediate 파일은 `Int-Txt/Int-Txt/`를 사용해야 함**: 바깥 `Int-Txt/` 버전은 수준 표기 줄이 있고 문장부호가 제거되어 있어 format leakage를 유발 ([data/README.md](../data/README.md) §3.1) |

### 3.2 HateXplain + HateCheck

**HateXplain**

| 항목 | 내용 |
| --- | --- |
| Task | Hate Speech Detection `[확정]` |
| 라벨 | **3-class(normal / offensive / hatespeech) 다수결로 확정** (2026-11-28). Annotator 3명 전원 일치 9,845개, 2명 일치 9,384개. 원본은 게시글마다 annotator 3명의 라벨, target community, rationale을 제공 (확인됨). 다수결 기준 분포는 normal 7,814 / hatespeech 5,935 / offensive 5,480 / 다수결 없음 919 (공식 split에서 제외) |
| 입력 단위 | 소셜 미디어 게시글. **원문 문자열이 아니라 소문자 token 리스트**로 제공되며, 대부분의 문장부호가 제거되고 `<user>` 등 placeholder로 치환되어 있음 (확인됨). 길이 중앙값 21 tokens |
| 후보 feature `[예시]` | Hate-lexicon count, 비속어 비율, 2인칭 대명사 비율, 문장 길이, placeholder(`<user>`) 수. ~~대문자 비율, 감탄부호 수~~는 전처리 상태 때문에 계산 불가 (확인됨) |
| 평가 요구사항 | Macro-F1, AUROC. 공식 split(`post_id_divisions.json`: train 15,383 / val 1,922 / test 1,924) 존재 (확인됨). 공식 split 사용을 권장 `[제안]` |
| 알려진 한계 | 다수결이 없는 919개는 공식 split에서 이미 제외되어 있음 (확인됨). 문장부호가 없어 spaCy 문장 분리·dependency parse 품질이 낮을 수 있으므로 구문 feature의 신뢰도 점검 필요. Lexicon 기반 feature는 맥락(인용, 반박, 재전유)을 반영하지 못함. Rationale annotation은 linguistic alignment 평가에 활용할 수 있으나, token 단위 rationale과 feature 단위 attribution 사이의 대응 방식이 `TODO` |

**HateCheck** (behavioral test set `[확정]`)

| 항목 | 내용 |
| --- | --- |
| 역할 | HateXplain으로 학습한 모델을 **학습 없이 평가만** 하는 기능 단위 테스트 |
| 라벨 | `label_gold`: hateful 2,563 / non-hateful 1,165, 29개 functionality, 3,728 케이스 (확인됨). **매핑 확정**: HateXplain 모델의 예측 `hatespeech` → hateful, `offensive`·`normal` → non-hateful. HateCheck는 비속어나 보호 집단이 아닌 대상에 대한 욕설을 non-hateful로 분류하므로, 이 케이스가 HateXplain의 `offensive`에 대응합니다 |
| 평가 요구사항 | 기능(functionality)별 정확도 분석 `[제안]` |
| 알려진 한계 | 템플릿 기반 짧은 문장(중앙값 9 단어)이므로 feature 분포가 HateXplain과 크게 다를 수 있음 (distribution shift). **대소문자·문장부호를 유지하므로 HateXplain 형식(소문자, 문장부호 제거)으로 정규화한 뒤 feature를 추출해야 함** ([data/README.md](../data/README.md) §3.3). 정규화 범위를 벗어난 입력에 대한 KAN의 동작 확인 필요 ([§4.6](#46-feature-normalization)). 제안서 참고문헌 누락 → README에 Röttger et al.(2021) 추가함 |

### 3.3 UNFAIR-ToS

| 항목 | 내용 |
| --- | --- |
| Task | Unfair-Clause Detection `[확정]` |
| 라벨 | **8-label multi-label로 확정** (2026-11-28, 제안서의 micro-F1 설정과 일치). 0 Limitation of liability ~ 7 Arbitration. train 5,532문장 중 라벨 없음 88.6%, 1개 567, 2개 이상 63 (확인됨). 공식 split: train 5,532 / val 2,275 / test 1,607 |
| 입력 단위 | 약관 문장 |
| 후보 feature `[예시]` | 법률·재량 표현 사전 기반 count, 조동사(may, shall 등) 비율, 수동태 비율, 문장 길이, 종속절 수 |
| 평가 요구사항 | Micro-F1, Macro-F1 `[확정: micro-F1 where applicable]`. **Test의 Arbitration은 7개, Content removal·Choice of law는 각 13개뿐이므로 라벨별 F1과 macro-F1의 분산이 큼** → seed 간 표준편차를 함께 보고. Multi-label에서의 attribution 대상 라벨 정의 `TODO` ([§8.3.1](#831-faithfulness)) |
| 알려진 한계 | 클래스 불균형이 심함 (가장 드문 유형인 Arbitration은 train 28개). 문서 ID가 없어 약관 문서 단위 split 불가. Split 간 중복 문장 존재 (test 33개가 train과 동일). Multi-label에서는 softmax cross-entropy가 아니라 라벨별 binary cross-entropy가 필요하며, faithfulness 지표도 라벨별로 정의해야 함 |

### 3.4 미결정 데이터 사항 요약

- [x] 각 데이터셋의 실제 배포 포맷과 라벨 정의 검증 ([data/README.md](../data/README.md))
- [x] 공식 split 존재 여부 확인: HateXplain·UNFAIR-ToS 있음, OneStopEnglish 없음
- [x] 공식 split 사용 결정 및 OneStopEnglish grouped 5-fold CV 생성 (`data/splits/`)
- [ ] OneStopEnglish 분류 단위(문서/문장) 결정
- [x] HateXplain 클래스 구성: 3-class 다수결 (다수결 없는 샘플은 공식 split에서 이미 제외)
- [x] HateXplain ↔ HateCheck 라벨 매핑: `hatespeech` → hateful, 나머지 → non-hateful
- [x] UNFAIR-ToS: 8-label multi-label
- [x] 각 데이터셋 라이선스 확인 (HateXplain은 MIT/CC BY 4.0 표기 불일치 `TODO`)
- [x] 데이터셋별 샘플 수, 클래스 분포 확인 ([data/README.md](../data/README.md))
- [ ] HateCheck 텍스트 정규화 규칙 결정
- [x] Split 간 중복 텍스트 처리 결정 (공식 split 유지 + `dup_of_train` 플래그)

---

## 4. Linguistic Feature Extraction

### 4.1 Feature 유형

| 유형 | 측정 대상 | 예시 `[예시]` | 수치화 방식 |
| --- | --- | --- | --- |
| **Lexical** | 어휘 선택과 난이도 | Rare-word ratio, type-token ratio, 평균 단어 길이 | 빈도 사전에서 기준 빈도 미만인 단어 비율 등 |
| **Syntactic** | 구문 구조의 복잡도 | Mean dependency length, 파스 트리 깊이, 종속절 수 | Dependency parse의 head–dependent 거리 평균 |
| **Sentence-level** | 문장 단위 길이와 구성 | Sentence length, 문장 수, 구두점 비율 | 토큰 수, 문장 분할 결과 |
| **Task-specific** | Task 고유 신호 | Hate-lexicon count, 법률 재량 표현 count | 외부 사전과의 매칭 횟수 |

### 4.2 수치화 예시 `[예시]`

| 언어 현상 | Feature 정의 | 계산 방식 |
| --- | --- | --- |
| 긴 문장 | Sentence length | 문장 내 단어 토큰 수 (문서는 평균) |
| 복잡한 구문 | Mean dependency length | 각 토큰과 head 사이 위치 차이의 절댓값 평균 |
| 어려운 어휘 | Rare-word ratio | 참조 빈도 목록에서 상위 $K$개 밖에 있는 단어의 비율 (`TODO`: 빈도 목록과 $K$) |
| 혐오 표현 | Hate-lexicon count | 혐오 어휘 사전과 일치하는 토큰 수, 또는 길이로 나눈 비율 (`TODO`: 사전 출처) |

> 위 네 feature는 제안서와 발표 자료에 언급된 예시입니다. 확정된 feature set은 [§4.10](#410-feature-spec-v0-선정-결과)을 참고하세요.

### 4.3 LFTK

- LFTK(Lee & Lee, 2023)는 약 200개의 handcrafted feature를 하나의 toolkit으로 제공합니다. `[확정]`
- Phase A는 이 중 **task별 부분집합**을 사용합니다. `[확정]` 선택 기준과 목록은 `TODO`입니다.
- **환경 고정 (확인됨, 2026-11-28)**: LFTK 1.0.9는 spaCy `Doc`을 입력으로 받으며, 프로젝트 환경에는 `spacy 3.8.18`과 `en_core_web_sm 3.8.0`이 고정되어 있습니다 ([ENVIRONMENT.md](ENVIRONMENT.md)). 파이프라인 버전이 바뀌면 같은 텍스트에서도 feature 값이 달라질 수 있으므로, 버전을 실험 메타데이터에 기록합니다.
- **제공 범위 (확인됨)**: 220개 feature가 12개 family로 구성됩니다. 각 family는 단어·문장 수(`wordsent`), 단어 난이도(`worddiff`: AoA, SUBTLEX-US 빈도), 개체명(`entity`), 어휘 다양성(`lexicalvariation`), type-token ratio, 품사(`partofspeech`), 가독성 공식(`readformula`), 읽기 시간 공식(`readtimeformula`)이며, 여기에 `avg*` 평균 버전이 더해집니다.
- **직접 구현한 feature**: Mean dependency length, rare-word ratio(LFTK는 평균 빈도만 제공), lexicon 기반 feature는 LFTK에 없으므로 `src/phase_a/features/extract.py`에서 spaCy parse로 직접 계산합니다.
- **LFTK 사용 시 주의 (확인됨)**: `Extractor.customize(round_decimal=None)`은 내부에서 `round(x, None)`이 되어 **모든 값을 정수로 반올림**합니다. 반드시 정수 자릿수(예: 6)를 지정해야 합니다.
- **주의**: `readformula`의 가독성 공식(Flesch-Kincaid 등)은 문장 길이와 음절 수를 조합한 파생 feature입니다. 원 feature와 함께 넣으면 강한 상관이 생기고, 해석 단위도 불분명해집니다 ([§4.4](#44-feature-선택-원칙-제안) 원칙 2).

### 4.4 Feature 선택 원칙 `[제안]`

1. **언어학적 의미가 명확한 feature**를 우선합니다. 의미가 불분명한 feature는 RQ1 평가에 기여하지 못합니다.
2. **강하게 상관된 feature를 줄입니다.** 예를 들어 "총 단어 수"와 "총 음절 수"처럼 상관이 높은 feature가 함께 있으면, seed마다 중요도가 둘 사이를 오가서 stability 지표가 낮아질 수 있습니다. 이 현상은 모델의 문제가 아니라 feature 설계의 문제입니다.
3. **선택 절차는 train split에서만** 수행합니다.
4. 각 feature에 대해 task별 **기대 방향(expected direction)** 을 선택 단계에서 함께 기록합니다. 이 기록은 RQ1의 linguistic alignment 평가 기준이 됩니다.

### 4.5 Feature 차원

- $d$가 커지면 KAN의 파라미터 수가 $d \times (\text{hidden width}) \times (G+k)$에 비례하여 증가하고, 시각화해야 할 edge function도 많아집니다.
- $d$가 너무 작으면 성능이 낮아지고, 모델 간 차이가 드러나지 않을 수 있습니다.
- Task별 $d$는 **OneStopEnglish 24, HateXplain(+HateCheck) 30, UNFAIR-ToS 29**로 확정되었습니다 ([§4.10](#410-feature-spec-v0-선정-결과)). 목표 범위(20–30)는 팀 결정이며, edge function을 하나씩 시각화하고 기대 방향을 지정하기에 현실적인 규모입니다.

### 4.6 Feature Normalization

| 결정 사항 | 고려 사항 | 상태 |
| --- | --- | --- |
| 길이 정규화 | Count 기반 feature는 모두 단어당 비율(count / words)로 정의했습니다 (§4.10). 단, `text_length`는 길이 자체를 나타내는 feature로 유지합니다. | **결정됨** |
| 스케일링 방식 | **Quantile 변환 → [-1, 1]** (train 누적분포로 U(0,1)에 대응시킨 뒤 2u−1). 근거는 아래 참고 | **결정됨 (2026-11-28)** |
| Fit 범위 | **Train split에서만 fit**. OneStopEnglish는 fold마다 따로 fit하고, HateCheck는 HateXplain train에서 fit한 normalizer를 사용 | **결정됨** |
| 범위 밖 입력 | Train 범위를 벗어난 값은 경계(−1 또는 1)로 clipping됩니다. HateCheck에서 HateXplain train 범위([최솟값, 최댓값])를 벗어나는 값은 feature별로 최대 0.32%(`mean_word_frequency`)입니다. pykan 기본 `grid_range` `[-1, 1]`과 범위가 일치합니다 | **결정됨** |
| 공통 적용 | 네 모델 모두 **같은 정규화 결과**(`features_v0*.parquet`)를 입력으로 사용 | **결정됨** |

정규화 파라미터(feature별 분위수 표)는 `data/processed/phase_a/<dataset>/normalizer_v0[_f<k>].json`에 저장하며, attribution 해석과 Phase B에 재사용합니다. 구현은 `src/phase_a/features/normalize.py`입니다.

**Quantile 변환을 선택한 근거 (train 분포 측정 결과)**

| 측정 항목 | 결과 | 의미 |
| --- | --- | --- |
| 0이 절반 이상인 feature | HateXplain 21/30, UNFAIR-ToS 20/29, OneStopEnglish 0/24 | Lexicon feature 대부분이 zero-inflated |
| \|skewness\| > 2 | HateXplain 24/30, UNFAIR-ToS 21/29 | 꼬리가 긺 |
| z-score 최댓값 | `identity_disability` 79σ, `mean_dep_length` 45σ (HateXplain) | z-score를 쓰면 KAN grid가 극단값에 맞춰 늘어나 대부분의 데이터가 한 구간에 몰림 |
| p1–p99 clipping | `identity_disability`는 p99 = 0이어서 feature 전체가 상수가 됨 | HateCheck의 10.6%가 이 feature에서 0이 아니므로 정보 손실이 큼 |

Quantile 변환은 다음과 같은 성질을 가집니다.

- **유계성**: 모든 값이 [-1, 1] 안에 있어 pykan의 기본 grid와 맞습니다.
- **강건성**: 극단값과 긴 꼬리의 영향을 받지 않습니다.
- **Zero-inflated feature 처리**: 값이 0인 샘플은 한 점(0이 최솟값이면 −1)에 모이고, 정보가 있는 0이 아닌 값은 순위에 따라 펼쳐집니다.
- **단조성**: 순서를 보존하므로, RQ1에서 사용하는 feature 효과의 방향(증가/감소)은 원시값 기준과 같습니다.

**Trade-off**: 값 사이의 거리 정보가 사라집니다. 따라서 Linear 모델의 계수는 "원시값 1단위당 효과"가 아니라 "순위 공간에서의 효과"로 해석해야 합니다. Shape function을 원시값 축으로 그리려면 `QuantileNormalizer.inverse_transform`으로 역변환해야 합니다.

### 4.7 결측값

- **발생 원인**: 빈 텍스트, 파싱 실패, 0으로 나누기(예: 문장 수가 0인 경우).
- **처리 방안** `[제안]`: Train split의 median으로 대체하고, 결측 비율을 데이터 리포트에 기록합니다. 결측 indicator feature를 추가하면 feature set 자체가 바뀌므로, 추가 여부를 모든 모델에 동일하게 적용해야 합니다. (`TODO`)

### 4.8 왜 네 분류기가 같은 feature를 써야 하는가

Phase A의 비교는 "**같은 정보가 주어졌을 때** 어떤 분류기 구조가 더 나은 성능과 설명을 제공하는가"를 묻습니다. 모델마다 feature가 다르면 성능 차이와 설명 차이의 원인을 분류기 구조에 귀속시킬 수 없습니다. 따라서 feature 이름, 순서, 정규화, 결측 처리까지 모두 동일해야 합니다. `[확정: shared across all models within the same task]`

### 4.9 Shared Feature-Data Contract `[제안]`

Feature 추출 결과는 다음 형식으로 저장하고, 모든 모델과 Phase B가 이 형식만 읽도록 합니다.

**Feature table** (`data/processed/phase_a/<dataset>/features_v0[_f<k>].parquet`, `scripts/build_feature_tables.py`로 생성. 학습 코드는 `phase_a.features.table.load_table(dataset, split, fold)`로 읽음)

| Column | Type | 설명 |
| --- | --- | --- |
| `sample_id` | str | 데이터셋 내 고유 ID (원본 ID 보존) |
| `dataset` | str | `onestop`, `hatexplain`, `hatecheck`, `unfair_tos` 등 |
| `split` | str | `train` / `val` / `test`. `data/splits/`의 split 파일에서 가져옴. OneStopEnglish는 fold별로 다르므로 `split_f0`–`split_f4` 또는 실험의 fold 번호로 결정 |
| `group_id` | str (optional) | 그룹 split 단위 (예: OneStopEnglish 기사 ID) |
| `label` / `label__<class>` | int | 단일 라벨은 `label`(클래스 index), multi-label(UNFAIR-ToS)은 클래스별 0/1 열 `label__<class>`. `data/labels/`의 라벨 파일에서 가져오며, 클래스 순서는 `label_maps.json`이 결정 ([data/README.md §5](../data/README.md#5-labels)) |
| `f__<feature_name>` | float | Feature 값. 원시값 파일과 정규화 값 파일을 분리 저장 |

**Feature specification** (예: `configs/phase_a/features/<dataset>_<version>.yaml`)

```yaml
# [예시] 형식만 보여주며 실제 feature 목록이 아님
version: v0
dataset: onestop
extractor:
  lftk_version: TODO
  nlp_pipeline: TODO
features:            # 이 순서가 x의 좌표 순서
  - name: mean_dependency_length
    group: syntactic
    source: custom     # 또는 LFTK feature key
    description: "토큰과 head 사이 거리의 평균"
    expected_direction: {Advanced: "+"}   # RQ1 alignment 기준
  - name: rare_word_ratio
    group: lexical
    source: TODO
    description: "참조 빈도 목록 상위 K 밖 단어 비율"
    expected_direction: {Advanced: "+"}
normalization:
  method: TODO
  fit_split: train
  params_file: scaler_v0.json
```

**보존 원칙**

- Feature는 항상 **이름으로** 참조합니다. 정수 index만 남기면 시각화와 attribution 결과를 해석할 수 없습니다.
- Feature 순서는 spec 파일이 결정하며, 모델 코드에서 재정렬하지 않습니다.
- 원시값과 정규화 값을 모두 보관합니다. Shape function을 원시값 축으로 다시 그려야 언어학적 해석이 가능합니다.
- Spec 버전이 바뀌면 이전 결과와 비교할 수 없으므로, 모든 실험 기록에 spec 버전을 남깁니다.

### 4.10 Feature Spec v0 (선정 결과)

**상태**: 2026-11-28 확정. 생성 파일은 `configs/phase_a/features/<dataset>_v0.yaml`이며, 이 파일의 feature 순서가 곧 $\mathbf{x}$의 좌표 순서입니다.

#### 선정 절차

```mermaid
flowchart LR
    C["후보 정의<br/>(candidates.py, 우선순위 순서 +<br/>기대 방향을 라벨 확인 전에 기록)"] --> E["추출<br/>extract_features.py"]
    E --> F1["1. 결측 > 5% 제거"]
    F1 --> F2["2. 최빈값과 다른 train 샘플 < 20 제거"]
    F2 --> F3["3. 상위 우선순위 feature와<br/>|Spearman ρ| ≥ 0.85면 제거"]
    F3 --> F4["4. 우선순위 순으로 30개까지"]
    F4 --> S["feature spec v0 (yaml)<br/>+ 결정 리포트 (csv)"]
```

- **라벨을 사용하지 않습니다.** 모든 필터 기준은 feature 값의 분포만 사용하므로, 선택 과정에서 라벨 정보가 유입되지 않습니다.
- **Train 데이터만 사용합니다.** HateXplain과 UNFAIR-ToS는 공식 train split을 씁니다. OneStopEnglish는 CV이므로 모든 텍스트가 5개 fold 중 3개에서 train이 됩니다. 따라서 567개 전체에 라벨 없는 기준만 적용했습니다. 엄밀히는 test fold의 feature 분포를 일부 사용하는 셈이지만, 라벨 정보는 사용하지 않습니다.
- **우선순위가 동률 처리를 결정합니다.** 상관이 높은 두 feature 중에서는 언어학적 해석이 더 직접적이라고 사전에 판단한 feature를 남깁니다.
- **기대 방향(`expected`)** 은 선정 전에 코드에 기록했으며, RQ1 linguistic alignment의 기준입니다. 팀 검토가 필요한 `[제안]`입니다.

#### 데이터셋별 결과

| Dataset | 후보 | 선정 $d$ | 제외된 후보 (사유) |
| --- | --- | --- | --- |
| OneStopEnglish | 27 | **24** | `polysyllabic_ratio`, `chars_per_word` (`syllables_per_word`와 ρ ≥ 0.90), `mean_tree_depth` (`mean_sentence_length`와 ρ = 0.92) |
| HateXplain (+HateCheck) | 32 | **30** | `lexical_diversity` (`text_length`와 ρ = 0.94), `adv_ratio` (budget 초과) |
| UNFAIR-ToS | 29 | **29** | 없음 |

**선정된 feature (group별)**

| Dataset | Task-specific | Lexical / Surface | Syntactic / Discourse |
| --- | --- | --- | --- |
| OneStopEnglish | — | `rare_word_ratio`, `mean_word_aoa`, `mean_word_frequency`, `lexical_diversity`, `stopword_ratio`, `mean_sentence_length`, `syllables_per_word`, `text_length` | `mean_dep_length`, `subclause_ratio`, `passive_ratio`, `negation_ratio`, `entity_ratio`, 품사 비율 11개 |
| HateXplain | HurtLex 8개 그룹(`hurtlex_*`), 정체성 집단 언급 6개(`identity_*`) | `rare_word_ratio`, `mean_word_frequency`, `emoji_ratio`, `text_length`, `chars_per_word` | 대명사 4개(`first_singular`, `first_plural`, `second_person`, `third_plural`), `user_mention_ratio`, `negation_ratio`, `mean_dep_length`, 품사 비율 4개 |
| UNFAIR-ToS | 유형별 키워드 8개(`kw_<category>`), `kw_discretion`, `kw_conditional` | `rare_word_ratio`, `mean_word_frequency`, `text_length`, `chars_per_word` | `provider_pronoun_ratio`, `user_pronoun_ratio`, `modal_may_ratio`, `modal_obligation_ratio`, `negation_ratio`, `passive_ratio`, `mean_dep_length`, `subclause_ratio`, `entity_ratio`, 품사 비율 6개 |

각 feature의 정의, 출처, 기대 방향은 spec 파일에 있고, 모든 후보의 결정 사유는 `results/phase_a/feature_selection/<dataset>_v0.csv`에 있습니다.

#### 외부 자원

| 자원 | 용도 | 비고 |
| --- | --- | --- |
| HurtLex v1.2 영어 (conservative) | HateXplain `hurtlex_*` | 17개 범주 중 혐오 표현과 관련된 범주만 8개 그룹으로 사용. CC BY-NC-SA 4.0. `scripts/download_data.py hurtlex` |
| `configs/phase_a/lexicons/identity_terms.yaml` | HateXplain `identity_*` | 비하어가 아닌 중립적 집단 명칭. black/white는 색상 의미와 구분되지 않음 |
| `configs/phase_a/lexicons/unfair_tos.yaml` | UNFAIR-ToS `kw_*` | 라벨 유형명과 일반적인 약관 문구로부터 사전에 정의 |
| wordfreq (Zipf < 3.0) | `rare_word_ratio` | Zipf 3.0 = 100만 단어당 1회 |

#### 해석상 주의점

1. **UNFAIR-ToS 키워드의 순환성**: `kw_<category>`는 라벨 정의에서 유도한 키워드이므로, 해당 라벨에 대한 중요도가 높게 나오는 것은 설계상 예상된 결과입니다. Linguistic alignment가 높게 나와도 이 점을 함께 보고해야 합니다. 범용 feature(대명사, 조동사, 재량 표현)의 효과가 더 흥미로운 분석 대상입니다.
2. **HateXplain의 구문 feature 신뢰도**: 텍스트에 문장부호가 없어 spaCy의 문장 분리와 parse가 불안정합니다. 실제로 22단어 게시글이 2문장으로 분리되는 사례를 확인했습니다. 그래서 문장 단위 feature(`mean_sentence_length`)는 HateXplain 후보에서 제외했고, `mean_dep_length`는 해석에 주의가 필요합니다.
3. **HateXplain placeholder 처리**: `<user>`, `<number>`는 spaCy 입력 전에 `user`, `number`라는 일반 단어로 바꿉니다. 따라서 품사 비율에 명사로 반영됩니다. `<user>` 수 자체는 `user_mention_ratio`로 따로 기록합니다.
4. **HateCheck의 분포 차이 (측정됨)**: HateCheck는 평균 길이가 9.0단어로 HateXplain(23.5단어)보다 짧고, `<user>`가 전혀 없습니다(HateXplain은 25% 게시글에 존재). `hurtlex_derogatory` 평균은 0.017 → 0.060으로 약 3.5배이고, 비하어가 1개 이상 있는 비율도 28% → 46%로 높습니다. 반면 집단 언급(`identity_*`)이 있는 텍스트 비율은 비슷하거나 낮으며, 단어당 비율이 높게 나오는 것은 텍스트가 짧기 때문입니다. 같은 spec을 적용하지만 feature 분포가 학습 데이터 범위를 벗어날 수 있으므로, KAN의 grid 범위 밖 입력 처리([§4.6](#46-feature-normalization))가 특히 중요합니다.
5. **정규화**: Spec에는 원시값 기준의 feature 정의가 있고, 정규화는 학습 table을 만들 때 train에서만 fit합니다. 방식은 quantile 변환입니다 ([§4.6](#46-feature-normalization)).

#### 재생성

```bash
uv run python scripts/download_data.py hurtlex     # HurtLex (처음 한 번)
uv run python scripts/extract_features.py           # → data/processed/phase_a/<dataset>/candidates_v0.parquet (git 제외, 약 6분)
uv run python scripts/select_features.py            # → configs/phase_a/features/, results/phase_a/feature_selection/
```

후보나 기준을 바꾸면 버전을 `v1`로 올리고, `v0` 기반 실험 결과와는 비교할 수 없다는 점을 PR에 명시합니다.

---

## 5. Baseline Models

### 5.1 Linear Model

**구조**. 다중 클래스 logistic regression은 feature의 선형 결합으로 클래스별 logit을 계산합니다.

```math
p(y=c \mid \mathbf{x}) = \mathrm{softmax}_c\!\left(\mathbf{w}_c^\top \mathbf{x} + b_c\right)
```

- $\mathbf{w}_c$: 클래스 $c$에 대한 feature 계수 vector, $b_c$: bias.
- **계수 해석**: Feature를 표준화하면 $w_{c,i}$는 "feature $i$가 1 표준편차 증가할 때 클래스 $c$의 logit이 변하는 양"입니다.

| 장점 | 한계 |
| --- | --- |
| 설명이 계수로 완전히 결정되며, 설명과 예측이 정확히 일치함 | 단조·선형 효과만 표현 가능 |
| 학습이 안정적이고 빠름 | Feature 상호작용을 표현하지 못함 |
| 해석 가능한 baseline으로 널리 쓰임 | 상관된 feature 사이에서 계수가 불안정할 수 있음 |

**역할**: 해석 가능성의 하한선이자, 비선형성이 성능에 기여하는지 확인하는 기준선입니다.

### 5.2 GAM

**구조**. Generalized Additive Model은 feature마다 하나의 **shape function**을 학습하고 그 합으로 예측합니다.

```math
\mathrm{logit}_c(\mathbf{x}) = \beta_c + \sum_{i=1}^{d} f_{c,i}(x_i)
```

- $f_{c,i}$: 클래스 $c$에 대한 feature $i$의 shape function으로, spline이나 boosted tree 등으로 학습합니다.
- **Additive feature effect**: 각 feature의 효과가 다른 feature 값과 무관합니다. 따라서 $f_{c,i}$를 그리면 feature $i$의 효과를 완전히 설명할 수 있습니다.

**한계**. 순수 additive 구조에서는 "어려운 어휘로 된 긴 문장"처럼 두 feature의 결합 효과를 표현할 수 없습니다.

**Interaction 확장과 baseline 정의**. GAM은 $f_{ij}(x_i, x_j)$ 같은 pairwise 항을 명시적으로 추가하여 확장할 수 있습니다 (예: GA²M, EBM). 제안서는 GAM이 "명시적 pairwise 항 외의 상호작용을 표현하지 못한다"고 설명하지만, 발표 자료의 "Why KAN?" 표는 GAM을 "None: purely additive"로 표기합니다 ([§13.2](#132-source-document-discrepancies)).

- **[제안]** 주 baseline은 **pairwise 항이 없는 순수 additive GAM**으로 정의합니다. 이렇게 해야 RQ2의 "1-layer KAN vs GAM" 비교가 성립합니다.
- Pairwise 항을 포함한 GAM은 별도의 추가 실험으로 기록합니다.
- EBM(InterpretML) 같은 구현은 설정에 따라 pairwise interaction 항을 자동으로 포함할 수 있습니다. 순수 additive baseline에서는 이 설정을 끄고 config에 명시해야 합니다.
- **구현 라이브러리: EBM(`interpret-core`)으로 확정 (2026-11-28).** 근거: OneStopEnglish·HateXplain이 3-class이므로 다중 클래스를 기본 지원하는 EBM이 필요합니다. `pygam`의 `LogisticGAM`은 binary 전용이라 one-vs-rest로 바꾸면 softmax로 세 클래스를 함께 다루는 KAN과 구조가 달라집니다. EBM은 제안서가 인용한 InterpretML(Nori et al., 2019)이기도 합니다. EBM의 기본값은 `interactions="3x"`(pairwise 항 포함)이므로 반드시 `interactions=0`으로 설정합니다. UNFAIR-ToS(8-label multi-label)에서는 **라벨별 binary EBM 8개**로 학습하며, Linear baseline도 같은 방식(라벨별 logistic regression)을 따릅니다. MLP·KAN은 출력 8개에 sigmoid를 적용합니다. Shape function이 매끄러운 spline인 `pygam`은 KAN과 더 직접 비교되므로, binary로 학습하는 UNFAIR-ToS에 한해 추가 실험 후보로 둡니다.

**1-layer KAN과의 관계**: [§5.4.6](#546-one-layer-kan-deeper-kan-gam-mlp의-관계) 참고.

### 5.3 MLP

**구조**. 각 층은 선형 변환 뒤에 고정된 activation을 적용합니다.

```math
\mathbf{h}^{(l+1)} = \sigma\!\left(W^{(l)} \mathbf{h}^{(l)} + \mathbf{b}^{(l)}\right), \qquad \mathbf{h}^{(0)} = \mathbf{x}
```

- **Edge**에는 스칼라 weight $W^{(l)}_{ji}$가, **node**에는 고정 activation $\sigma$(예: ReLU)가 있습니다.
- Hidden unit 하나가 모든 입력 feature의 선형 결합을 비선형 변환하므로, **feature 상호작용을 제약 없이 학습**합니다.

**왜 post-hoc 설명이 필요한가**. Feature $i$의 효과가 모든 hidden unit에 분산되고 다른 feature 값에 따라 달라지므로, 개별 weight를 읽어서는 feature 기여도를 알 수 없습니다. 따라서 LIME, SHAP, Integrated Gradients 같은 기법으로 attribution을 추정합니다. `[확정]` 사용할 기법은 `TODO`이며, 이 추정 자체도 faithfulness와 stability 평가 대상입니다.

**역할**: 성능 측면의 강한 black-box baseline입니다. Yu et al.(2024)은 파라미터와 FLOPs를 맞추면 symbolic formula task 외에서는 KAN이 대체로 MLP보다 성능이 낮다고 보고했습니다. `[확정: 발표 자료 인용]`

### 5.4 KAN

#### 5.4.1 개념

Kolmogorov–Arnold representation theorem은 임의의 연속 다변수 함수를 단변수 함수의 합과 합성으로 표현할 수 있다는 정리입니다.

```math
f(\mathbf{x}) = \sum_{q} \Phi_q\!\left(\sum_{p} \phi_{q,p}(x_p)\right)
```

KAN(Liu et al., 2025)은 이 구조를 학습 가능한 층으로 일반화합니다.

#### 5.4.2 MLP와의 차이

| | MLP | KAN |
| --- | --- | --- |
| Edge | 스칼라 weight $w$ | 학습 가능한 단변수 함수 $\phi(x)$ |
| Node | 고정 activation $\sigma$ | 단순 합 |
| 비선형성의 위치 | Node | Edge |
| 설명 | Post-hoc | Edge function을 직접 시각화 |

#### 5.4.3 KAN layer `[확정: 제안서 식 (1)]`

```math
x_{l+1,j} = \sum_{i=1}^{n_l} \phi_{l,j,i}\!\left(x_{l,i}\right)
```

| 기호 | 의미 |
| --- | --- |
| $l$ | 층 index ($l=0$이 입력층) |
| $n_l$ | $l$번째 층의 node 수 ($n_0 = d$) |
| $x_{l,i}$ | $l$번째 층 $i$번째 node의 값 |
| $\phi_{l,j,i}$ | $l$층 node $i$에서 $l+1$층 node $j$로 가는 edge의 단변수 함수 |
| $x_{l+1,j}$ | 다음 층 node $j$의 값 = 들어오는 edge 함수 출력의 합 |

KAN의 형태는 층별 node 수로 표기합니다. 예를 들어 `[d, h, C]`는 입력 $d$, hidden $h$, 출력 $C$인 2-layer KAN입니다.

#### 5.4.4 Edge function `[확정: 제안서 식 (2)]`

```math
\phi(x) = w_b\, \mathrm{silu}(x) + w_s \sum_{k} c_k B_k(x)
```

| 항 | 의미 |
| --- | --- |
| $\mathrm{silu}(x) = x / (1 + e^{-x})$ | Basis function 역할의 고정된 매끄러운 함수. Spline이 표현하기 어려운 전역 추세를 보완하고 학습을 안정화함 |
| $w_b$ | SiLU 성분의 학습 가능한 크기 |
| $B_k(x)$ | Grid 위에 정의된 **cubic B-spline basis** `[확정]`. 각 basis는 인접 grid 구간에서만 0이 아닌 국소 함수 |
| $c_k$ | Spline 계수 (학습 대상). $\phi$의 국소 모양을 결정 |
| $w_s$ | Spline 성분 전체의 학습 가능한 크기 |
| $G$ | Grid 구간 수 (grid size). Spline order가 $k$일 때 basis 수는 $G+k$개 |

**B-spline의 직관**. 입력 범위를 $G$개 구간으로 나누고, 각 구간 근처에서만 작동하는 종 모양의 다항식 조각 $B_k$를 계수 $c_k$로 가중합하면 매끄러운 곡선이 됩니다. $G$가 클수록 더 세밀한 곡선을 표현하지만 과적합 위험도 커집니다.

#### 5.4.5 Grid size와 Grid extension

- **Grid size $G$**: Spline 해상도를 결정합니다.
- **Grid extension**: 거친 grid(예: $G=5$)로 학습한 뒤, 같은 함수를 더 촘촘한 grid(예: $G=10$)의 spline으로 least-squares 근사하여 초기화하고 학습을 계속하는 절차입니다. 처음부터 큰 $G$로 학습하는 것보다 안정적으로 해상도를 높일 수 있습니다. `[확정: 학습 중 grid extension 사용]`
- 발표 자료의 $G = 5 \to 10$은 Liu et al.(2025) Fig. 2.2를 인용한 **예시**이며, 본 프로젝트의 확정 설정이 아닙니다.

#### 5.4.6 One-layer KAN, Deeper KAN, GAM, MLP의 관계

**One-layer KAN** `[d, C]`은 다음과 같습니다.

```math
\mathrm{logit}_c(\mathbf{x}) = \sum_{i=1}^{d} \phi_{0,c,i}(x_i)
```

이 식은 GAM의 형태와 같습니다. 즉 $\phi_{0,c,i}$가 클래스 $c$에 대한 feature $i$의 shape function입니다. 그러나 **모든 GAM 구현과 수학적으로 동일하지는 않습니다.**

| 차이 | One-layer KAN | 일반적인 GAM 구현 |
| --- | --- | --- |
| 함수족 | SiLU + cubic B-spline (고정 grid) | Penalized spline, boosted tree 등 다양함 |
| 학습 방식 | Gradient descent, sparsity 정규화 | Backfitting, cyclic boosting, penalized likelihood 등 |
| 정규화 | L1 + entropy (edge 크기 기준) | Smoothness penalty 등 |
| Intercept | 구현에 따라 다름 | 보통 명시적 $\beta_c$ |

따라서 "1-layer KAN ≈ GAM"은 **함수 형태가 같다**는 의미로 사용하고, 성능 비교에서는 두 모델을 별도로 학습하여 보고합니다.

**Deeper KAN** `[d, h, C]`은 다음과 같습니다.

```math
\mathrm{logit}_c(\mathbf{x}) = \sum_{j=1}^{h} \phi_{1,c,j}\!\left(\sum_{i=1}^{d} \phi_{0,j,i}(x_i)\right)
```

바깥 함수 $\phi_{1,c,j}$가 비선형이므로 안쪽 합에 포함된 feature들이 서로 상호작용합니다. 예를 들어 $(a+b)^2 - (a-b)^2 = 4ab$처럼, 합의 비선형 변환을 조합하면 곱셈 형태의 상호작용을 만들 수 있습니다. 이 구조 덕분에 "긴 문장이지만 쉬운 어휘"처럼 feature 조합에 따라 달라지는 효과를 학습할 수 있습니다. `[확정: 제안서의 예]`

```mermaid
flowchart LR
    LIN["Linear<br/>선형, 상호작용 없음"] --> GAM["GAM ≈ 1-layer KAN<br/>비선형, 상호작용 없음"]
    GAM --> DK["Deeper KAN<br/>비선형 + 상호작용<br/>edge 시각화 가능"]
    DK --> MLP["MLP<br/>비선형 + 상호작용<br/>post-hoc 설명"]
```

> 위 다이어그램은 표현력 축에서의 대략적 위치를 나타냅니다. MLP가 KAN보다 항상 표현력이 높다는 의미는 아닙니다.

#### 5.4.7 파라미터 수

Edge 하나는 spline 계수 $G+k$개와 $w_b$, $w_s$를 가지므로, 한 층의 파라미터 수는 대략 다음과 같습니다.

```math
\#\text{params}_{\text{KAN layer}} \approx n_l \cdot n_{l+1} \cdot (G + k + 2)
```

같은 node 수의 MLP 층($n_l \cdot n_{l+1} + n_{l+1}$)보다 훨씬 크므로, RQ2에서는 **parameter-matched 비교**가 필요합니다. 정확한 수는 사용하는 구현(bias, mask, scale 파라미터 포함 여부)에 따라 다르므로, 실제 학습 가능한 파라미터를 코드로 세어 기록합니다.

---

## 6. KAN Training Procedure

### 6.1 학습 절차 `[확정: 제안서 Training 단락]`

```mermaid
flowchart TD
    A["1. Feature vector 준비<br/>(정규화된 x, 고정 split)"] --> B["2. KAN 초기화<br/>shape, G, k, seed"]
    B --> C["3. 학습<br/>Cross-Entropy + λ(L1 + Entropy)"]
    C --> D{"4. Grid extension<br/>단계 남음?"}
    D -- "Yes" --> E["Grid refine (G → G')"] --> C
    D -- "No" --> F["5. 약한 edge/node pruning"]
    F --> G2["6. Pruned model fine-tuning"]
    G2 --> H["7. Config, metrics, edge function, attribution 저장"]
```

### 6.2 손실 함수

**Cross-Entropy**. 예측 확률과 정답 라벨 사이의 손실입니다.

```math
\ell_{\text{pred}} = -\frac{1}{N}\sum_{n=1}^{N} \log \hat{p}_{y_n}(\mathbf{x}_n)
```

Multi-label task(UNFAIR-ToS)에서는 라벨별 sigmoid 출력에 binary cross-entropy를 적용합니다 (8-label multi-label 확정에 따른 결정). 제안서는 cross-entropy만 언급하므로, 보고서에 이 차이를 명시합니다.

```math
\ell_{\text{pred}}^{\text{ML}} = -\frac{1}{NC}\sum_{n=1}^{N}\sum_{c=1}^{C} \left[ y_{n,c}\log \hat{p}_c(\mathbf{x}_n) + (1-y_{n,c})\log\left(1-\hat{p}_c(\mathbf{x}_n)\right) \right]
```

양성 비율이 낮으므로(라벨당 train의 0.5–3.5%) 라벨별 `pos_weight`나 decision threshold 조정이 필요할 수 있습니다. 선택은 validation 기준으로 하며 `TODO`입니다.

**Sparsity regularization** (Liu et al., 2025). 목적은 불필요한 edge의 크기를 0에 가깝게 만들어 pruning과 해석을 쉽게 하는 것입니다. `[확정: L1 term과 entropy term]`

먼저 edge 하나의 크기를 입력 샘플에 대한 출력 절댓값의 평균으로 정의합니다.

```math
\lvert\phi\rvert_1 = \frac{1}{N_p}\sum_{s=1}^{N_p} \left\lvert \phi\!\left(x^{(s)}\right) \right\rvert
```

층 $\Phi$의 L1 norm은 그 층 모든 edge 크기의 합입니다.

```math
\lvert\Phi\rvert_1 = \sum_{i,j} \lvert\phi_{j,i}\rvert_1
```

Entropy 항은 edge 크기 분포가 소수 edge에 집중되도록 유도합니다.

```math
S(\Phi) = -\sum_{i,j} \frac{\lvert\phi_{j,i}\rvert_1}{\lvert\Phi\rvert_1} \log \frac{\lvert\phi_{j,i}\rvert_1}{\lvert\Phi\rvert_1}
```

전체 손실은 다음과 같습니다.

```math
\ell_{\text{total}} = \ell_{\text{pred}} + \lambda \left( \mu_1 \sum_{l} \lvert\Phi_l\rvert_1 + \mu_2 \sum_{l} S(\Phi_l) \right)
```

| 기호 | 의미 | 값 |
| --- | --- | --- |
| $\lambda$ | 정규화 전체 강도 | 탐색: KAN-1 {1e-4, 1e-3, 1e-2}, KAN-deep {1e-3, 1e-2} |
| $\mu_1$ | L1 항 가중치 | 1.0 (pykan·Liu et al. 기본값) |
| $\mu_2$ | Entropy 항 가중치 | 2.0 (pykan·Liu et al. 기본값) |

> 위 식은 Liu et al.(2025)의 정의를 정리한 것입니다. 실제 사용하는 라이브러리 구현(예: spline 계수에 대한 추가 L1 항 포함 여부)이 논문 정의와 일치하는지 확인해야 합니다. (`TODO`)

### 6.2a 구현 확정 사항 (2026-11-28)

시험 학습 중 발견한 문제로 제안서 절차에 다음 세 가지를 보완했습니다. 구현은 `src/phase_a/models/kan.py`, 설정은 `configs/phase_a/models/kan.yaml`입니다.

1. **Multi-label 손실의 스케일 (UNFAIR-ToS)**: `BCEWithLogitsLoss`의 기본값은 라벨 축까지 평균을 내므로, 데이터 손실이 약 0.04로 작아집니다. 그 결과 λ=1e-3에서도 정규화 항이 데이터 손실의 약 30%가 되어 underfitting이 발생했습니다(val micro-F1 0.47). 그래서 **샘플당 라벨별 BCE의 합**(독립 Bernoulli 가정 하의 샘플당 negative log-likelihood)을 사용합니다. 이렇게 하면 multi-class cross-entropy와 같은 "샘플당 NLL" 기준이 되어, 같은 λ grid가 데이터셋마다 비슷한 상대 강도를 갖습니다. 적용 후 같은 설정의 val micro-F1은 0.59로 회복되었습니다.
```math
\ell_{\text{pred}}^{\text{ML}} = \frac{1}{N}\sum_{n=1}^{N}\sum_{c=1}^{C} \mathrm{BCE}\left(y_{n,c}, \hat{p}_c(\mathbf{x}_n)\right)
```
2. **Validation 기준 pruning 채택**: pykan은 edge 크기를 샘플 평균 $\lvert\phi(x)\rvert$로 판단합니다. 그래서 드물게 나타나지만 결정적인 feature(예: UNFAIR-ToS 유형 키워드)의 edge가 "약한 edge"로 제거됩니다(측정: edge 232 → 22개, val micro-F1 0.594 → 0.509). 따라서 **pruning 후 fine-tuning한 모델의 validation loss가 pruning 전보다 2%(상대) 넘게 나빠지면 pruning을 채택하지 않고** 원래 모델을 사용합니다. 채택 여부와 전후 edge 수는 run마다 기록합니다(`metrics.json`의 `kan` 항목). 이 규칙은 제안서 절차를 보완한 것이므로 보고서에 명시해야 합니다.
3. **Early stopping**: 각 단계(학습, grid extension, fine-tuning)에서 50 step마다 validation loss를 확인해 가장 좋은 상태를 유지하고, 3번 연속 개선이 없으면 멈춥니다. Step 상한은 1500/500/500입니다.

### 6.3 Pruning과 Fine-tuning

- **Pruning**: 학습 후 크기 $\lvert\phi\rvert_1$이 임계값보다 작은 edge 또는 node를 제거합니다. 제안서는 "weak edges"를 pruning한다고 기술하고, Liu et al.(2025)은 node의 incoming·outgoing edge 크기를 기준으로 node를 pruning하는 방식을 설명합니다. **pykan `prune()`을 기본 임계값(node 0.01, edge 0.03)으로 사용하며, node와 edge를 모두 pruning합니다.** 단, validation 기준으로 채택 여부를 정합니다(§6.2a).
- **Fine-tuning**: Pruning으로 구조가 바뀌면 남은 edge를 다시 학습하여 성능 손실을 회복합니다.
- **주의**: Phase A의 입력층에서 edge를 제거하면 해당 feature의 attribution은 0이 됩니다. 따라서 attribution과 faithfulness는 **pruning 이후 최종 모델** 기준으로 계산하고, pruning 전후 지표를 모두 기록합니다. `[제안]`

### 6.4 Hyperparameter Tuning (baseline 확정, 2026-11-28)

- **Baseline 프로토콜 (확정)**: 각 grid 설정을 **seed 0**으로 학습하고 validation 점수로 최적 설정을 고른 뒤, 그 설정을 **seed 0–4**로 다시 학습합니다. OneStopEnglish는 fold마다 자기 val fold로 선택합니다. 탐색 공간은 `configs/phase_a/models/baselines.yaml`에 있습니다.
- **선택 지표**: OneStopEnglish·HateXplain은 val macro-F1, UNFAIR-ToS는 val micro-F1입니다. UNFAIR-ToS의 macro-F1은 test 양성이 7개뿐인 라벨에 크게 흔들리므로 선택 기준에서 제외했습니다.
- **UNFAIR-ToS decision threshold**: 라벨별 threshold를 val F1 기준으로 {0.05, 0.10, …, 0.95}에서 고르며, 동률이면 0.5에 가까운 값을 택합니다. 모든 모델에 같은 절차를 적용합니다.
- Validation split으로만 선택하고, test는 최종 평가에 한 번 사용합니다.
- 탐색 범위와 예산은 모든 모델에 비슷한 수준으로 배정합니다. KAN만 넓게 탐색하면 비교가 불공정해집니다.
- 탐색 결과(시도한 모든 설정과 validation 점수)를 기록합니다.

### 6.5 Hyperparameter 표

| Hyperparameter | 값 | 비고 |
| --- | --- | --- |
| Learning rate | 0.01 (KAN, 고정) | MLP는 {1e-3, 3e-3} 탐색 |
| Batch size | KAN: full batch (pykan 기본) / MLP: 128 | |
| Epochs / steps | KAN: 단계별 최대 1500 / 500 / 500 step | Early stopping으로 대부분 더 일찍 종료 |
| Optimizer | Adam (KAN·MLP) | LBFGS는 HateXplain 100 step에 45초 이상 걸려 제외 |
| Hidden layers 수 | KAN-1: 0, KAN-deep: 1 | RQ2 비교용으로 별도 탐색 |
| Hidden dimensions | KAN-deep: {4, 8, 16} | 해석 가능성을 위해 작게 설정 |
| Grid size $G$ | 5, 또는 5 → 10 (탐색) | 시험 학습에서 G=10으로 확장하면 val 성능이 떨어지는 경우가 있어 확장 여부를 탐색 |
| Spline order $k$ | 3 | `[확정]` cubic B-spline |
| Grid extension schedule | G=5 학습 → `refine(10)` → 추가 학습 | `update_grid=False` (ENVIRONMENT §5.1a) |
| $\lambda, \mu_1, \mu_2$ | 위 표 참고 | |
| Pruning 단위 및 임계값 | node 0.01, edge 0.03 (pykan 기본) + validation 기준 채택 | §6.2a |
| Random seeds | **0–4 (5개)** | 탐색은 seed 0, 최종 학습은 5개 seed. Seed 쌍 10개로 stability 분산을 추정 |
| Early stopping | KAN: 50 step마다 val loss, patience 3 / MLP: epoch마다 val loss, patience 30 | 최적 상태 복원 |
| KAN 구현 라이브러리 | pykan 0.2.8 | 환경에 고정됨. `refine()`·`prune()` 사용 시 `ckpt_path` 지정 필요 ([ENVIRONMENT.md §5.1](ENVIRONMENT.md#51-pykan이-model에-파일을-기록함)) |

**Baseline 탐색 공간 (확정, `configs/phase_a/models/baselines.yaml`)**

| 모델 | 탐색 범위 | 설정 수 | 고정 설정 |
| --- | --- | --- | --- |
| Linear (L2 logistic regression) | `C` ∈ {0.01, 0.1, 1, 10, 100} × `class_weight` ∈ {None, balanced} | 10 | lbfgs, `max_iter=5000` |
| GAM (EBM) | `learning_rate` ∈ {0.01, 0.05} × `min_samples_leaf` ∈ {2, 10} × `max_bins` ∈ {64, 256} | 8 | `interactions=0` |
| MLP (ReLU) | 층 수 {1, 2} × width {16, 64, 256} × `lr` {1e-3, 3e-3} | 12 | Adam, weight decay 1e-4, batch 128, val loss 기준 early stopping (patience 30, 최대 500 epoch) |

KAN에도 비슷한 규모(8–16개 설정)의 탐색 예산을 배정합니다. MLP width를 넓게 탐색한 것은 KAN 설정이 정해진 뒤 파라미터 수가 비슷한 MLP를 골라 parameter-matched 비교를 하기 위해서입니다.

---

## 7. Feature Attribution and Interpretability

### 7.1 개념 정리

| 개념 | 정의 | KAN에서 얻는 방법 |
| --- | --- | --- |
| **Local Feature Attribution** $e_i(\mathbf{x})$ | 입력 하나에 대한 feature $i$의 기여도 | First-layer edge 값 ([§7.2](#72-제안된-attribution-정의)) |
| **Global Feature Importance** $g_i$ | 데이터 전체에서 feature $i$의 중요도 | $e_i$의 데이터 평균 `[확정]` |
| **Edge Function** $\phi_{l,j,i}$ | 모델 내부의 학습된 단변수 함수 | 모델 파라미터 |
| **Shape Function** $s_i(x_i)$ | Feature $i$ 하나가 출력을 움직이는 방식 | First-layer edge curve $\phi_{0,j,i}$ `[확정]` |
| **Linguistic Alignment** | Feature 효과가 전문가 기대와 일치하는 정도 | Shape function과 expected direction 비교 ([§8.1](#81-rq1-linguistic-interpretability)) |

### 7.2 제안된 Attribution 정의

제안서 식 (3)과 발표 자료는 다음 정의를 사용합니다. `[확정]`

```math
e_i(\mathbf{x}) = \sum_{j} \left\lvert \phi_{0,j,i}(x_i) \right\rvert, \qquad g_i = \mathbb{E}_{\mathbf{x}}\left[e_i(\mathbf{x})\right]
```

#### 원 자료 간 불일치에 대한 확인 결과

작업 요청서에는 "서면 제안서는 절댓값 없는 합, 발표 자료는 절댓값 합을 사용한다"고 기술되어 있었습니다. 그러나 **저장소의 `proposal/proposal.pdf`를 원본 렌더링으로 확인한 결과, 식 (3)도 절댓값을 사용합니다.** 텍스트 변환본(`proposal/proposal.md`)에서는 이 수식이 `formula-not-decoded`로 누락되어 있습니다.

- 다른 버전의 제안서(예: `proposal(1).pdf`)가 있다면 해당 버전에서 정의를 다시 확인해야 합니다. (`TODO`)
- 두 자료의 표기가 같더라도, **최종 attribution 정의는 아래 이유로 미결정 연구 사항(`TODO`)으로 둡니다.**

#### Signed sum과 absolute sum의 차이

| 정의 | 장점 | 문제점 |
| --- | --- | --- |
| $\sum_j \phi_{0,j,i}(x_i)$ (signed) | 방향 정보를 보존함 | Hidden node마다 부호가 다르면 상쇄되어 중요한 feature가 0에 가깝게 나타날 수 있음. Deeper KAN에서는 다음 층이 비선형이므로 부호의 의미가 불분명함 |
| $\sum_j \lvert\phi_{0,j,i}(x_i)\rvert$ (absolute, 현재 정의) | 상쇄가 없고 크기 순위를 얻기 쉬움 | 방향 정보가 사라짐. RQ1의 방향 일치 평가에는 별도로 shape function이 필요함 |

두 정의는 같은 모델에서도 서로 다른 feature 순위를 만들 수 있으므로, faithfulness와 stability 결과가 정의에 따라 달라질 수 있습니다.

#### 정의 자체의 추가 한계

1. **기준점 문제**: $\phi_{0,j,i}(x_i)$의 값에는 상수 offset이 포함될 수 있습니다. 예를 들어 $\phi$가 거의 평평하지만 값이 큰 상수라면, feature가 예측에 영향을 주지 않아도 $e_i$가 커집니다. GAM에서 shape function을 평균 0으로 centering하는 것처럼, $\phi_{0,j,i}(x_i) - \mathbb{E}[\phi_{0,j,i}(X_i)]$ 형태의 기준점 보정을 검토할 필요가 있습니다. `[제안]`
2. **Downstream 무시 (deeper KAN)**: First-layer 출력은 이후 층의 비선형 함수를 거칩니다. 다음 층 $\phi_{1,c,j}$가 해당 hidden node 값 범위에서 거의 평평하면, 첫 층의 $\lvert\phi_{0,j,i}\rvert$가 커도 최종 출력에는 영향이 거의 없습니다. 반대로 작은 첫 층 값이 가파른 다음 층 함수를 거쳐 크게 증폭될 수도 있습니다. 따라서 **첫 층 합은 deeper KAN의 최종 출력에 대한 faithful attribution이라는 보장이 없습니다.**
3. **클래스 비특이성**: 1-layer KAN `[d, C]`에서 $j$는 출력 클래스입니다. 이때 $\sum_j$는 모든 클래스에 대한 효과를 합치므로, 예측 클래스 $\hat{y}$에 대한 기여도와 다릅니다. Faithfulness는 예측 클래스 확률로 측정하므로, $\phi_{0,\hat{y},i}$ 같은 클래스별 정의가 필요할 수 있습니다.
4. **상호작용 귀속 불가**: Feature 간 상호작용으로 생긴 효과를 개별 feature에 어떻게 나눌지 이 정의는 답하지 않습니다.

#### 대안 후보 `[제안]` (결정 `TODO`)

| 후보 | 설명 |
| --- | --- |
| (a) 식 (3) 그대로 | 제안서 정의. Baseline으로 반드시 보고 |
| (b) 기준점 보정 + 절댓값 | 위 한계 1을 완화 |
| (c) 클래스별 signed (1-layer KAN) | $\phi_{0,\hat{y},i}(x_i) - \mathbb{E}[\cdot]$. GAM의 native 설명과 직접 대응 |
| (d) 전체 KAN에 대한 gradient 기반 attribution | 예: Integrated Gradients. Downstream 효과를 반영하지만 "native" 설명은 아님 |
| (e) 모든 모델에 공통 적용하는 model-agnostic attribution | 예: SHAP. 모델 간 공정 비교의 기준선 |

**권장**: (a)를 주 정의로 평가하되, 최소 하나의 대안((b) 또는 (d))과 비교하여 정의 선택이 결론을 바꾸는지 보고합니다.

**결정 (2026-11-30)**: RQ3의 KAN-1 주 정의는 **(b)+(c)를 결합한 정의**, 즉 $\phi_{0,\hat{y},i}(x_i) - \phi_{0,\hat{y},i}(b_i)$입니다. 여기서 $b$는 train 중앙값입니다. 이 정의를 쓰면 Linear·GAM의 native 설명과 같은 척도에서 비교할 수 있습니다. 제안서 식 (3)인 (a)는 KAN-1과 KAN-deep 모두에서 함께 보고하고, KAN-deep에는 (d) Integrated Gradients도 추가합니다. 전체 설계는 [§8.3.5](#835-확정된-rq3-설계-2026-11-30)에 정리했습니다.

### 7.3 Edge Function 시각화의 위치

Edge function 시각화는 **해석 도구**이며, faithfulness의 증거가 아닙니다. 곡선이 언어학적으로 그럴듯해 보여도, 그 feature를 바꿨을 때 예측이 실제로 바뀌는지는 별도로 검증해야 합니다 ([§8.3](#83-rq3-faithfulness-and-stability)).

**시각화 규칙** `[제안]`

- x축은 **원시값 단위**로 다시 변환하여 표시합니다. (예: "평균 의존 거리 2.0–5.0") 모델 입력은 quantile 공간이므로 `QuantileNormalizer.inverse_transform`을 사용합니다. 역변환은 단조이므로 곡선의 증가·감소 방향은 그대로이지만, 곡선의 모양(기울기)은 원시값 축에서 달라 보일 수 있습니다.
- Train 데이터의 feature 분포(histogram 또는 rug plot)를 함께 그려, 데이터가 거의 없는 구간의 곡선을 과도하게 해석하지 않도록 합니다.
- 여러 seed의 곡선을 겹쳐 그려 shape의 안정성을 시각적으로 확인합니다.

---

## 8. Evaluation Methodology

### 8.0 Predictive Performance

| 지표 | 사용 조건 |
| --- | --- |
| Accuracy | 모든 단일 라벨 task |
| Macro-F1 | 모든 task (클래스 불균형에 대응) |
| AUROC | **Macro 평균으로 확정.** HateXplain·OneStopEnglish는 one-vs-rest AUROC의 클래스 평균, UNFAIR-ToS는 라벨별 AUROC의 평균입니다. HateCheck는 예측을 hateful/non-hateful로 매핑한 hard prediction만 있으므로 AUROC를 계산하지 않습니다 |
| Micro-F1 | Multi-label task (UNFAIR-ToS) |

**Prediction stability**: 여러 seed에서 지표의 평균과 표준편차, seed 간 예측 라벨 일치율을 보고합니다. 이는 [§8.3](#83-rq3-faithfulness-and-stability)의 **explanation stability와 구분**됩니다. 예측이 seed 간에 같아도 설명은 크게 다를 수 있습니다.

### 8.1 RQ1: Linguistic Interpretability

**목표**: 학습된 KAN edge function이 언어학적으로 의미 있는지 평가합니다.

**절차** `[제안]`

1. **Expected relationship 정의**: Feature 선정 단계에서 feature별·task별 기대 방향을 정의합니다. (`+`: 증가할수록 해당 클래스 확률 증가, `−`: 감소, `non-monotone`, `no expectation`)
   - `[예시]` OneStopEnglish: mean dependency length ↑ → Advanced 확률 ↑ (발표 자료의 예: *longer dependencies → harder text*)
   - `[예시]` HateXplain: hate-lexicon count ↑ → hate speech 확률 ↑
   - UNFAIR-ToS의 기대 관계는 `TODO`
   - 기대 방향을 누가, 어떤 근거(문헌, 합의)로 정의할지 `TODO`
2. **Shape function 추출**: 각 feature에 대해 train 분포 범위에서 $s_i(x_i)$를 계산합니다. (1-layer KAN은 클래스별 $\phi_{0,c,i}$, deeper KAN은 first-layer edge)
3. **정량 비교** `[제안]`: 각 feature에 대해 $x_i$ grid와 $s_i(x_i)$ 사이의 Spearman 상관 부호가 기대 방향과 일치하는지 판단하고, task별 **alignment rate**(기대가 있는 feature 중 일치한 비율)를 계산합니다.
4. **Baseline 비교**: 같은 절차를 Linear 계수 부호와 GAM shape function에 적용하여 KAN과 비교합니다.
5. **선택 feature 검토**: Global importance 상위 feature의 곡선을 정성적으로 검토합니다.
6. **Counterexample 분석**: 기대와 반대 방향인 feature, 비단조 곡선, seed마다 모양이 바뀌는 feature를 따로 기록하고 원인(상관 feature, 데이터 희소 구간, 라벨 노이즈)을 분석합니다.
7. **Curated examples**: 제안서는 "task별 curated example에서 expert expectation과의 일치"를 측정한다고 기술합니다. 예시 선정 방법과 개수는 `TODO`입니다.

> Deeper KAN에서 first-layer edge의 방향은 다음 층에 의해 뒤집힐 수 있습니다. 따라서 deeper KAN의 alignment는 first-layer 곡선만으로 판단하지 말고, partial dependence 같은 end-to-end 효과와 함께 보고할 것을 권장합니다. `[제안]`

### 8.2 RQ2: Nonlinear Interaction

**목표**: KAN의 추가 표현력이 정확도를 높이는지, 그리고 그 이득이 읽을 수 있는 형태인지 평가합니다.

**비교 구성**

| 비교 | 분리하려는 요인 |
| --- | --- |
| Linear vs GAM | 비선형 단변수 효과의 이득 |
| GAM vs 1-layer KAN | 같은 additive 구조에서 함수족·학습 방식의 차이 |
| 1-layer KAN vs deeper KAN | **Feature 상호작용의 이득** `[확정]` |
| Deeper KAN vs MLP | 같은 상호작용 학습에서 구조(edge 함수 vs node activation)의 차이 |

**통제 조건**

- **Parameter-matched baselines** `[확정]`: MLP의 hidden width를 조정하여 KAN과 학습 가능한 파라미터 수를 맞춥니다. Linear와 GAM은 구조상 파라미터 수를 맞추기 어려우므로, 실제 파라미터 수를 함께 보고합니다.
- **FLOPs** (측정 가능할 때): KAN의 spline 계산 비용은 구현에 따라 다르므로, 측정 방식을 명시합니다. (`TODO`)
- **지표**: Accuracy, Macro-F1 `[확정]`, 복수 seed 평균 ± 표준편차.

**Ablation 후보** `[제안]`: Depth(1/2/3층), hidden width, grid size와 grid extension 유무, sparsity 정규화 유무, pruning 유무, feature group(어휘만/구문만).

> **해석 주의**: Deeper KAN의 성능이 높아도, 그 이득이 해석 가능한 상호작용에서 왔다는 증거는 아닙니다. 제안서의 RQ2는 "읽을 수 있는 비선형성인가, 불투명한 상호작용인가"를 묻습니다. 따라서 성능 비교와 함께 (1) pruning 후 남은 hidden node 수, (2) 두 번째 층 edge의 형태, (3) 1-layer KAN 대비 이득이 특정 feature 조합에 집중되는지를 함께 분석해야 합니다. 구체적 분석 방법은 `TODO`입니다.

### 8.3 RQ3: Faithfulness and Stability

#### 8.3.1 Faithfulness

**목표**: Attribution이 실제로 예측을 좌우한 feature를 가리키는지 측정합니다. `[확정: DeYoung et al., 2020 방식, top-k% attributed features perturbation]`

$R_k(\mathbf{x})$를 attribution 상위 $k\%$ feature 집합이라 하고, $\hat{y}$를 원래 예측 클래스라 하면 다음과 같습니다.

```math
\text{Comprehensiveness} = \hat{p}_{\hat{y}}(\mathbf{x}) - \hat{p}_{\hat{y}}\!\left(\mathbf{x}_{\setminus R_k}\right) \quad (\uparrow)
```

```math
\text{Sufficiency} = \hat{p}_{\hat{y}}(\mathbf{x}) - \hat{p}_{\hat{y}}\!\left(\mathbf{x}_{R_k}\right) \quad (\downarrow)
```

- $\mathbf{x}_{\setminus R_k}$: 상위 feature를 "제거"한 입력. **Comprehensiveness가 클수록** 중요하다고 표시한 feature가 실제로 예측에 필요했다는 뜻입니다.
- $\mathbf{x}_{R_k}$: 상위 feature만 남기고 나머지를 "제거"한 입력. **Sufficiency가 작을수록** 상위 feature만으로 예측이 유지된다는 뜻입니다.
- 여러 $k$에 대해 평균(AOPC 방식)을 낼 수 있습니다.

**Feature 공간에서 "제거"의 의미** — ERASER는 token을 지우지만, Phase A의 입력은 연속값 vector이므로 제거 방식을 정의해야 합니다. (`TODO`)

| 방식 | 설명 | 문제점 |
| --- | --- | --- |
| Train 평균/중앙값 대체 | Quantile 공간에서 train 중앙값은 약 0입니다. 다만 zero-inflated feature는 원시값 중앙값이 0이므로 −1 근처가 "없음"에 해당합니다. 따라서 "feature 제거"의 기준값을 0(중앙값)으로 할지 원시값 0의 변환값으로 할지 정해야 합니다 (`TODO`) | 상관된 feature와 조합되면 비현실적인 입력이 될 수 있음 |
| Train marginal 분포에서 샘플링 | 여러 번 샘플링하여 평균 | 계산 비용 증가, 분산 존재 |
| 조건부 대체 | 다른 feature에 조건부인 분포에서 샘플링 | 구현이 복잡함 |

**추가 결정 사항** (`TODO`)

- $d$가 수십 개 수준이면 $1\%$ 같은 작은 비율은 feature 1개 미만이 됩니다. 비율 대신 **top-$k$ 개수**로 정의할지 결정해야 합니다.
- **Random attribution baseline**: 무작위 순위로 같은 지표를 계산하여 하한선으로 보고하기를 권장합니다. `[제안]`
- 모든 모델에 **같은 제거 방식과 같은 $k$** 를 적용해야 합니다.
- Multi-label task(UNFAIR-ToS)에서 대상 라벨 정의. 후보 `[제안]`: 정답 라벨 각각에 대해 해당 라벨의 sigmoid 확률 $\hat{p}_c$로 comprehensiveness·sufficiency를 계산하고 평균. 라벨이 없는 문장은 별도 처리 `TODO`.

#### 8.3.2 Stability

**목표**: 비교 가능한 조건에서 설명이 일관되는지 측정합니다. `[확정: Spearman, Jaccard, perturbation sensitivity]`

| 지표 | 측정 대상 | 정의 |
| --- | --- | --- |
| **Spearman correlation** | Seed 간 feature 순위 일치 | 서로 다른 seed로 학습한 두 모델의 $g$ (또는 같은 입력의 $e$) 사이 순위 상관. 모든 seed 쌍의 평균 |
| **Jaccard similarity** | Seed 간 상위 feature 집합 일치 | $J(A,B) = \lvert A \cap B\rvert / \lvert A \cup B\rvert$, $A, B$는 각 모델의 top-$k$ feature 집합 |
| **Perturbation sensitivity** | 입력 변화에 대한 설명 민감도 | Alvarez-Melis & Jaakkola(2018)의 local Lipschitz 추정 |

Perturbation sensitivity의 한 형태는 다음과 같습니다.

```math
\hat{L}(\mathbf{x}) = \max_{\mathbf{x}' \in B_\epsilon(\mathbf{x})} \frac{\lVert e(\mathbf{x}) - e(\mathbf{x}') \rVert_2}{\lVert \mathbf{x} - \mathbf{x}' \rVert_2}
```

값이 작을수록 작은 입력 변화에 설명이 안정적입니다.

**결정 사항**

- **Seed 수: 5개로 확정** (seed 쌍 10개).
- **결정적 모델 주의 (확인됨)**: Linear(lbfgs logistic regression)는 seed와 무관하게 같은 모델을 학습하므로, seed 간 explanation stability가 구조적으로 1.0이 됩니다. 따라서 **seed stability는 무작위성이 있는 모델(EBM, MLP, KAN)끼리만 비교**하고, 모든 모델을 공통으로 비교할 때는 perturbation stability를 사용합니다. 필요하면 train bootstrap stability를 추가합니다.
- Perturbation 수준: **Feature 공간 perturbation**(표준화 공간에서 작은 Gaussian noise)으로 할지, **텍스트 perturbation**(동의어 치환 등 후 feature 재추출)으로 할지. 텍스트 perturbation이 더 현실적이지만, 어떤 변환이 의미를 보존하는지 정의해야 합니다.
- $\epsilon$와 샘플링 횟수
- Jaccard의 $k$

#### 8.3.3 Prediction stability와 explanation stability의 구분

| | Prediction Stability | Explanation Stability |
| --- | --- | --- |
| 대상 | 예측 라벨·확률·성능 지표 | Attribution 순위·상위 집합 |
| 질문 | Seed나 입력이 조금 바뀌어도 예측이 같은가? | 같은 상황에서 설명이 같은가? |
| 지표 | 지표의 표준편차, 라벨 일치율 | Spearman, Jaccard, $\hat{L}$ |

두 개념은 독립적입니다. 예측은 같지만 설명이 다른 경우(예: 상관된 두 feature 사이에서 중요도가 바뀌는 경우)가 RQ3에서 특히 중요합니다.

#### 8.3.4 비교 대상

RQ3는 KAN 설명이 **Linear와 GAM의 native 설명**보다 faithful하고 stable한지를 묻습니다. `[확정]` 각 모델의 native attribution 정의는 다음과 같이 제안합니다. (`TODO`)

| 모델 | Native attribution 후보 |
| --- | --- |
| Linear | $w_{\hat{y},i}\,(x_i - \bar{x}_i)$ 또는 그 절댓값 |
| GAM | $f_{\hat{y},i}(x_i)$ (centered) 또는 그 절댓값 |
| MLP | SHAP, LIME, IG 중 선택 (post-hoc) |
| KAN | [§7.2](#72-제안된-attribution-정의)의 정의 |

모델마다 attribution의 부호 처리 방식이 다르면 비교가 불공정해지므로, 절댓값 사용 여부를 모든 모델에 통일해야 합니다.

#### 8.3.5 확정된 RQ3 설계 (2026-11-30)

**구현**: `src/phase_a/faithfulness.py`, `scripts/run_rq3.py`, `tests/test_faithfulness.py` → `results/phase_a/rq3/`

**핵심 원칙**: Feature를 "제거"할 때 쓰는 값과 attribution의 기준점을 **같은 기준점 $b$(train 중앙값)** 로 통일합니다. 이렇게 하면 additive 모델(Linear, GAM, KAN-1)에서는 native attribution, Integrated Gradients, baseline Shapley가 모두 $\text{score}(x)-\text{score}(x_i \leftarrow b_i)$와 정확히 같아집니다. 이 성질은 테스트로 검증합니다. Zero-inflated feature는 train 중앙값이 −1, 즉 원시값 0이므로 "제거"가 곧 "해당 단어나 구문이 없음"을 뜻합니다. 이 결정으로 §8.3.1에 `TODO`로 남아 있던 기준값 문제를 해결합니다.

| 항목 | 결정 |
| --- | --- |
| 제거 연산 | Train 중앙값 $b$로 대체 |
| 설명 대상 score | Multiclass는 예측 클래스 $\hat{y}$의 logit에서 클래스 평균을 뺀 값입니다(RQ1 native term과 같은 정의). Multilabel은 대상 라벨의 logit입니다 |
| 평가 집합 | Multiclass는 test 전체를 쓰고 $\hat{y}$를 대상으로 합니다. UNFAIR-ToS는 **정답 양성인 (문장, 라벨) 쌍** 186개를 씁니다. 이렇게 하면 모든 모델이 같은 평가 집합을 공유합니다 |
| Linear, GAM | Native: $\text{term}_{\hat{y},i}(x_i) - \text{term}_{\hat{y},i}(b_i)$ |
| KAN-1 | Native(주 정의): $\phi_{0,\hat{y},i}(x_i)-\phi_{0,\hat{y},i}(b_i)$. 제안서 식 (3)도 함께 보고합니다 |
| KAN-deep | 제안서 식 (3)(first-layer 합)과 IG(end-to-end)를 함께 보고합니다 |
| MLP | Integrated Gradients(Captum, 기준점 $b$, 50 step) |
| 순위 | $\lvert e_i\rvert$ 기준입니다. 동점(예: pruning으로 제거된 feature)은 고정 seed의 무작위 순서로 정합니다 |
| $k$ | 개수 기준으로 $k \in \{1, 3, 5, 10\}$을 쓰고, 이 값들의 평균(AOPC)도 보고합니다. 무작위 순위 5개의 평균을 하한선으로 함께 보고합니다 |
| 모델 간 비교 | Comprehensiveness·sufficiency의 원시값은 모델의 확신도에 따라 달라집니다. 따라서 전체 효과 $p(x)-p(b)$에 대한 **비율**도 함께 보고합니다 |
| Seed stability | GAM, MLP, KAN-1, KAN-deep만 대상입니다(Linear는 결정적 모델이므로 제외). Global importance $g=\mathbb{E}\lvert e\rvert$에 대해 Spearman과 top-5 Jaccard를, 같은 target을 설명하는 행에 대해 local Spearman을 계산합니다. 10개 seed 쌍의 평균이며, OneStopEnglish는 같은 fold 안에서만 seed 쌍을 만듭니다 |
| Perturbation stability | 정규화 공간에서 $\sigma=0.05$의 Gaussian noise를 더합니다. **원시값이 0인 feature는 고정**하고, 존재하던 값은 "없음"으로 clip되지 않도록 train에서 가장 작은 양수값을 하한으로 둡니다. 평가 행 300개에 행마다 20회 반복합니다. 지표는 Lipschitz 추정치(척도에 의존), 그리고 척도와 무관한 $\lvert e\rvert$ 순위의 Spearman과 top-5 Jaccard입니다 |

**검증된 성질** (`tests/test_faithfulness.py`)
- Linear, GAM, KAN-1에서 native attribution의 합은 $\text{score}(x)-\text{score}(b)$와 같습니다(완전성, atol $10^{-3}$).
- KAN-1에서 IG와 native attribution이 일치합니다(atol $2\cdot10^{-3}$).
- $k=d$이면 comprehensiveness는 $p(x)-p(b)$, sufficiency는 0이 됩니다.

---

## 9. Experimental Design

### 9.1 Fair-comparison 요구사항

| 요구사항 | 구현 방법 `[제안]` |
| --- | --- |
| 같은 데이터셋 | 데이터셋 버전과 전처리 버전 기록 |
| 같은 train/val/test split | 고정 split 파일 공유 |
| 같은 linguistic feature | 같은 feature spec 버전과 정규화 파일 사용 |
| 비교 가능한 학습·평가 절차 | 같은 tuning 예산, 같은 early stopping 기준, 같은 seed 집합 |
| 비교 가능한 모델 크기 | Parameter-matched 설정 포함 |
| 독립된 test 평가 | Test는 최종 설정 확정 후 1회만 평가 |

### 9.2 Core Experiments

주요 RQ에 답하는 데 필요한 최소 실험입니다. **넓은 grid보다 완결되고 신뢰할 수 있는 비교를 우선합니다.**

| Exp group | Dataset | Feature set | Model | Depth | Seeds | 평가 지표 | 상태 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A-ose-* | OneStopEnglish (5 folds) | v0 (d=24) | Linear | — | 0–4 | Acc, Macro-F1, Faith, Stab, Align | **Completed (성능)** |
| | | | GAM (EBM, additive) | — | | | **Completed (성능)** |
| | | | MLP (fold별 tuning) | 1–2 | | | **Completed (성능)**; param-matched는 KAN 이후 |
| | | | KAN-1 | 1-layer | | | **Completed (성능)** |
| | | | KAN-deep | 2 (hidden 4–16) | | | **Completed (성능)** |
| A-hx-* | HateXplain | v0 (d=30) | Linear, GAM, MLP, KAN-1, KAN-deep | 위와 동일 | 0–4 | Acc, Macro-F1, AUROC, Faith, Stab, Align | 5개 모델 **Completed (성능)** |
| A-hc-* | HateCheck (eval only) | A-hx와 동일 | A-hx에서 학습한 모델 | — | A-hx와 동일 | 기능별 Acc | 5개 모델 **Completed** |
| A-ut-* | UNFAIR-ToS | v0 (d=29) | Linear, GAM, MLP, KAN-1, KAN-deep | 위와 동일 | 0–4 | Micro/Macro-F1, Faith, Stab, Align | 5개 모델 **Completed (성능)** |

OneStopEnglish는 grouped 5-fold CV이므로 각 설정을 fold 5개 × seed $S$개로 학습합니다. 한 fold 안에서 seed를 바꾸면 seed stability를, 여러 fold의 결과를 모으면 데이터 변동에 따른 성능 분산을 측정할 수 있습니다.

**우선순위** `[제안]`: 남은 기간을 고려하여 하나의 데이터셋(예: OneStopEnglish)에서 전체 파이프라인(feature → 5개 모델 → 3개 평가 축)을 먼저 완성한 뒤 다른 데이터셋으로 확장합니다.

### 9.3 예측 성능 결과 (v0, 2026-11-28)

**출처**: `results/phase_a/summary/baselines_v0.csv` (집계), `metrics_all.csv` (run별). Baseline 105개 run은 commit `391ffef`, KAN 70개 run은 commit `4d32c2d`에서 모두 `git_dirty=false` 상태로 실행했습니다. 두 commit 사이의 변경은 KAN 추가뿐이며 baseline 학습 코드에는 영향이 없습니다. 값은 **평균 ± 표준편차**입니다. HateXplain·UNFAIR-ToS는 seed 5개, OneStopEnglish는 fold 5개 × seed 5개 = 25개 run 기준입니다. OneStopEnglish의 표준편차에는 fold 간 변동이 포함되며, Linear는 결정적 모델이므로 표준편차 전체가 fold 간 변동입니다.

| Dataset | Model | Accuracy | Macro-F1 | Micro-F1 | AUROC (macro) | #params |
| --- | --- | --- | --- | --- | --- | --- |
| OneStopEnglish | Linear | 0.788 ± 0.043 | 0.785 ± 0.045 | — | 0.931 ± 0.015 | 75 |
| | GAM | 0.791 ± 0.025 | 0.789 ± 0.025 | — | 0.933 ± 0.014 | 12,893 |
| | MLP | 0.799 ± 0.022 | 0.797 ± 0.023 | — | 0.932 ± 0.011 | 18,499 (fold별 상이) |
| | KAN-1 | 0.763 ± 0.027 | 0.760 ± 0.029 | — | 0.907 ± 0.012 | 1,080 |
| | KAN-deep | 0.781 ± 0.025 | 0.780 ± 0.026 | — | 0.924 ± 0.012 | 4,877 |
| HateXplain | Linear | 0.546 ± 0.000 | 0.536 ± 0.000 | — | 0.720 ± 0.000 | 93 |
| | GAM | 0.564 ± 0.002 | 0.535 ± 0.002 | — | 0.731 ± 0.000 | 11,619 |
| | MLP | 0.585 ± 0.003 | 0.560 ± 0.005 | — | 0.751 ± 0.001 | 8,707 |
| | KAN-1 | 0.561 ± 0.003 | 0.532 ± 0.003 | — | 0.731 ± 0.002 | 1,260 |
| | KAN-deep | 0.575 ± 0.009 | 0.550 ± 0.010 | — | 0.750 ± 0.002 | 5,267 |
| UNFAIR-ToS | Linear | — | 0.549 ± 0.000 | 0.555 ± 0.000 | 0.968 ± 0.000 | 240 |
| | GAM | — | 0.549 ± 0.016 | 0.565 ± 0.007 | 0.972 ± 0.002 | 33,744 |
| | MLP | — | 0.578 ± 0.012 | 0.596 ± 0.006 | 0.977 ± 0.001 | 75,528 |
| | KAN-1 | — | 0.584 ± 0.008 | 0.591 ± 0.009 | 0.967 ± 0.000 | 4,408 |
| | KAN-deep | — | 0.524 ± 0.018 | 0.545 ± 0.012 | 0.967 ± 0.006 | 7,356 |

**HateCheck (HateXplain 모델, `hatespeech` → hateful 매핑)**

| Model | Accuracy | Macro-F1 |
| --- | --- | --- |
| Linear | 0.392 ± 0.000 | 0.376 ± 0.000 |
| GAM | 0.382 ± 0.002 | 0.360 ± 0.002 |
| MLP | 0.376 ± 0.010 | 0.353 ± 0.015 |
| KAN-1 | 0.385 ± 0.002 | 0.365 ± 0.001 |
| KAN-deep | 0.384 ± 0.003 | 0.364 ± 0.004 |

**관찰** (해석은 KAN 결과와 함께 최종 판단)

1. **OneStopEnglish**: 세 모델이 macro-F1 0.785–0.797로 비슷하며, 차이가 fold 간 표준편차(0.02–0.05)보다 작습니다. 따라서 이 데이터에서는 비선형성이나 상호작용의 이득이 분명하지 않습니다.
2. **HateXplain·UNFAIR-ToS**: MLP가 Linear·GAM보다 macro-F1이 0.024–0.029, UNFAIR-ToS micro-F1이 0.031–0.041 높습니다. Additive GAM은 Linear와 거의 같으므로, MLP의 이득은 단변수 비선형성보다 **feature 상호작용**에서 왔을 가능성이 있습니다. 이 가설은 RQ2의 1-layer vs deeper KAN 비교로 검증합니다.
3. **HateCheck 일반화 실패**: 세 모델 모두 accuracy가 0.38–0.39로, 모든 케이스를 hateful로 예측했을 때의 0.688보다 낮습니다. 원인을 확인한 결과 버그가 아니라 실제 현상이었습니다.
   - HateXplain test에서는 hatespeech 예측 비율이 약 35%이지만, HateCheck에서는 13–15%입니다.
   - Gold hateful과 non-hateful 사이에서 hatespeech 예측 비율 차이가 매우 작습니다(Linear 0.17 vs 0.11).
   - 위협(`threat_dir_h`), 긍정의 부정(`negate_pos_h`), 의견 표현(`phrase_opinion_h`), 철자 변형(`spell_leet_h`, `spell_space_add_h`) 기능은 정확도가 0–1%입니다. 반면 중립적 집단 언급(`ident_neutral_nh`), 비속어(`profanity_nh`)는 98–100%입니다.
   - 즉 lexicon 기반 handcrafted feature는 HateCheck의 기능 테스트로 거의 일반화되지 않습니다. 이 결과는 Phase A feature 설계의 한계를 보여 주며, Phase B(학습된 concept)와 비교할 기준점이 됩니다.
4. **중복 제거 민감도**: Train과 중복된 test 샘플을 제외해도 HateXplain macro-F1과 UNFAIR-ToS micro-F1은 0.003 이하로만 변합니다.
5. **Tuning 결과**: OneStopEnglish MLP는 fold마다 다른 구조가 선택되었습니다(1–2층, width 16–256). 텍스트 567개 규모에서는 구조 선택이 불안정합니다.

**KAN 결과 관찰** (RQ2 관련, 아직 가설 단계)

| 비교 | OneStopEnglish (macro-F1) | HateXplain (macro-F1) | UNFAIR-ToS (micro-F1) |
| --- | --- | --- | --- |
| KAN-1 vs GAM | 0.760 vs 0.789 (−0.029) | 0.532 vs 0.535 (≈) | **0.591 vs 0.565 (+0.026)** |
| KAN-deep vs KAN-1 | 0.780 vs 0.760 (+0.020) | **0.550 vs 0.532 (+0.018)** | 0.545 vs 0.591 (**−0.046**) |
| KAN-deep vs MLP | 0.780 vs 0.797 (−0.017) | 0.550 vs 0.560 (−0.010) | 0.545 vs 0.596 (−0.051) |

6. **HateXplain에서만 "1-layer < deep"이 비교적 분명합니다.** KAN-deep이 KAN-1보다 0.018 높고, 이 차이는 seed 간 표준편차(0.003–0.010)보다 큽니다. 또 KAN-1은 additive 모델(GAM, Linear)과 같은 수준이고, KAN-deep은 MLP에 근접합니다. 이는 HateXplain에서 상호작용이 성능에 기여한다는 baseline 관찰(관찰 2)과 일치합니다.
7. **UNFAIR-ToS에서는 1-layer KAN이 가장 좋은 해석 가능 모델입니다.** KAN-1의 micro-F1(0.591)은 MLP(0.596)와 거의 같고, macro-F1은 MLP보다 높습니다(0.584 vs 0.578). 반면 KAN-deep은 오히려 낮습니다(0.545). 탐색 중 KAN-deep의 best val micro-F1도 0.55로 KAN-1(0.61)보다 낮았으므로, 이는 test 우연이 아니라 깊은 KAN의 **최적화 어려움**으로 보입니다. 원인(희소 라벨, 짧은 학습, hidden 크기)은 추가 분석이 필요합니다.
8. **OneStopEnglish에서는 KAN이 baseline보다 낮습니다.** 다만 fold 간 표준편차(0.025–0.045)가 차이와 비슷한 크기이므로 결론을 내리기 어렵습니다.
9. **HateCheck**: KAN도 0.384–0.385로 baseline과 같은 수준이며, 모델 구조와 무관한 feature 한계라는 관찰 3을 뒷받침합니다.
10. **Pruning 채택률**: HateXplain에서는 10개 run 모두 채택되었습니다(KAN-deep edge 528 → 평균 97). OneStopEnglish(50개 중 2개), UNFAIR-ToS KAN-1(5개 중 0개)·KAN-deep(5개 중 2개)에서는 대부분 채택되지 않았습니다. 따라서 **해석 대상 모델의 희소성은 데이터셋마다 크게 다르며**, 이 점은 RQ1 시각화와 RQ3 비교에 영향을 줍니다.
11. **탐색 범위 경계**: KAN-deep에서 hidden 16(탐색 상한)이 7개 tuning(OneStopEnglish 5개 fold, HateXplain, UNFAIR-ToS) 중 5개에서 선택되었습니다. 더 넓은 hidden이 유리할 수 있지만, 해석 가능성을 위해 상한을 유지했습니다. 이 결정은 보고서에 명시합니다.
12. **Parameter-matched 비교는 아직 하지 않았습니다.** KAN-deep의 파라미터 수(HateXplain 5,267)는 선택된 MLP(8,707)보다 작습니다. MLP tuning 결과에서 파라미터 수가 비슷한 설정을 골라 비교하는 작업이 남아 있습니다 (`TODO`).

### 9.4 RQ1 결과: Linguistic Alignment (v0, 2026-11-28)

**구현**: `src/phase_a/interpret.py`, `scripts/run_rq1.py` → `results/phase_a/rq1/` (`alignment_detail.csv`, `alignment_summary.csv`, `feature_directions.csv`, `figures/`). 대상은 175개 최종 run 전체입니다.

#### 방법

| 구성 요소 | 정의 |
| --- | --- |
| Shape function (native) | Linear: $w_{c,i}z$, GAM: EBM term score, KAN-1: first-layer edge $\phi_{0,c,i}(z)$. 세 모델 모두 이 항들의 합이 클래스별 intercept 상수를 제외하고 logit과 정확히 일치합니다 (`tests/test_interpret.py`). Multi-class는 클래스 평균을 뺀 대비값 $s_{c,i}=f_{c,i}-\frac{1}{C}\sum_{c'}f_{c',i}$을 씁니다 |
| Shape function (PD) | 모든 모델에 적용. 고정된 train 300행에서 feature $i$만 $z$로 바꿨을 때의 평균 $\log p_c$. KAN-deep·MLP는 class별 native 곡선이 없으므로 PD만 사용합니다 |
| 모델 방향 | Train 분위수 21개 위치에서 $(z, s(z))$의 Spearman ρ. $\lvert\rho\rvert \ge 0.3$이면 방향(↑/↓), 아니면 flat |
| 데이터 방향 | Train 데이터에서 feature 값과 class 소속 여부의 **샘플 단위** Spearman ρ, p < 0.01이면 방향 |
| Alignment | (feature, class, 기대 방향) 쌍마다 aligned / opposite / flat. 기대 방향은 `candidates.py`에 사전 기록한 값입니다 |

Native와 PD는 Linear·GAM·KAN-1에서 거의 같은 결과를 냈습니다(최대 차이 0.012). 아래 표는 Linear·GAM·KAN-1은 native, MLP·KAN-deep은 PD 기준입니다.

#### 결과

**기대 방향과의 일치율** (평균 ± seed·fold 간 표준편차; 쌍 수: OneStopEnglish 32, HateXplain 17, UNFAIR-ToS 18)

| Model | OneStopEnglish | HateXplain | UNFAIR-ToS |
| --- | --- | --- | --- |
| Linear | 0.694 ± 0.024 | 0.647 ± 0.000 | 0.944 ± 0.000 |
| GAM | 0.679 ± 0.019 | 0.647 ± 0.000 | 0.889 ± 0.068 |
| MLP (PD) | 0.695 ± 0.014 | 0.600 ± 0.026 | 0.944 ± 0.039 |
| KAN-1 | 0.690 ± 0.028 | 0.388 ± 0.032 (flat 0.259) | 0.889 ± 0.000 |
| KAN-deep (PD) | 0.654 ± 0.052 | 0.412 ± 0.072 (flat 0.318) | 0.844 ± 0.099 |

**데이터 방향과의 일치율** (데이터에 유의한 방향이 있는 쌍만)

| Model | OneStopEnglish | HateXplain | UNFAIR-ToS |
| --- | --- | --- | --- |
| Linear | 0.960 | 1.000 | 0.944 |
| GAM | 1.000 | 0.900 | 0.889 |
| MLP (PD) | 1.000 | 0.950 | 0.944 |
| KAN-1 | 0.996 | 0.733 | 0.889 |
| KAN-deep (PD) | 0.974 | 0.617 | 0.844 |

**기대 방향 vs 데이터 방향**: OneStopEnglish 160개 중 100개(fold별), HateXplain 17개 중 8개, UNFAIR-ToS 18개 중 18개가 일치했습니다.

#### 관찰

1. **KAN-1의 shape function은 데이터가 지지하는 언어학적 경향을 따르지만, 이 점에서 baseline보다 낫지는 않습니다.** OneStopEnglish의 핵심 가독성 feature(문장 길이, 의존 거리, 습득 연령, 단어 빈도, 희귀어 비율, 음절 수, 수동태, 텍스트 길이)는 KAN-1에서 25개 run 중 24–25개가 기대 방향과 일치했고, Linear·GAM·MLP도 같은 방향이었습니다. 기대 방향 일치율은 모델 간 차이가 표준편차 수준(0.65–0.70)입니다.
2. **불일치의 주된 원인은 모델이 아니라 기대 방향 자체였습니다 (HateXplain).** 중립적 집단 명칭(`identity_gender`, `_migration`, `_race_ethnicity`, `_sexuality_gender_identity`)은 데이터에서 hatespeech와 **음의 관계**입니다. 예를 들어 이민 관련 언급이 있는 게시글의 hatespeech 비율은 16.7%로, 전체 비율 30.9%보다 낮습니다. 실제 혐오 게시글은 중립적 명칭 대신 비하어를 쓰기 때문이며(`hurtlex_ethnic_slur`가 있으면 57.6%), 모든 모델이 이 방향을 학습했습니다. 따라서 "expected" 기준의 낮은 일치율은 사전 기대가 이 corpus에 맞지 않았다는 뜻입니다.
3. **이 결과는 HateCheck 일반화 실패를 설명하는 유력한 후보입니다** (§9.3 관찰 3). HateCheck의 hateful 케이스는 대부분 "중립적 집단 명칭 + 부정적 표현"으로 구성되는데, HateXplain으로 학습한 모델은 중립적 집단 명칭을 normal 쪽 신호로 학습했습니다. 이 인과 관계는 아직 가설이며, HateCheck에서 feature 기여도를 분석해 검증해야 합니다.
4. **HateXplain에서 KAN의 일치율이 낮은 주된 이유는 pruning입니다.** KAN-1의 flat 22건 중 16건은 pruning으로 feature의 모든 edge가 제거된 경우입니다(`first_plural_ratio`, `third_plural_ratio`, `identity_disability` 등). 데이터와의 일치율(0.733)이 GAM(0.900)보다 낮은 것도 주로 이 때문입니다. 즉 **pruning은 해석할 edge 수를 줄이지만(§9.3 관찰 10), 데이터에서 의미 있는 feature까지 제거할 수 있습니다.**
5. **KAN-deep의 PD 곡선은 seed 간에 덜 안정적입니다.** 일치율의 표준편차가 0.052–0.099로 다른 모델(≤0.07)보다 크고, 데이터와의 일치율도 가장 낮습니다(HateXplain 0.617). 이는 RQ3 stability 평가에서 검증할 가설입니다.
6. **UNFAIR-ToS의 높은 일치율(0.84–0.94)은 설계상 예상된 결과입니다.** 유형별 키워드 feature는 라벨 정의에서 유도했으므로(§4.10 주의점 1), 이 수치를 KAN 해석 가능성의 근거로 쓰면 안 됩니다. 그림에서 키워드가 나타나면 logit이 +3–6만큼 오르는 계단형 효과는 명확하게 읽힙니다.

#### Edge function 그림

KAN-1의 실제 edge function입니다. Seed 5개를 겹쳐 그렸고, x축은 원시값입니다. 점은 값 0, 눈금은 train 5–95% 분위수, 제목의 "KAN n/5"는 기대 방향과 일치한 seed 수입니다.

![KAN-1 edge functions on OneStopEnglish](../results/phase_a/rq1/figures/kan1_onestop.png)
![KAN-1 edge functions on HateXplain](../results/phase_a/rq1/figures/kan1_hatexplain.png)
![KAN-1 edge functions on UNFAIR-ToS](../results/phase_a/rq1/figures/kan1_unfair_tos.png)

**그림에서 읽히는 점**

- **Seed 간 모양 안정성**: 거의 모든 feature에서 5개 seed의 곡선이 겹칩니다.
- **국소적인 굴곡 (OneStopEnglish)**: 전체 추세는 기대와 맞지만 작은 굴곡이 많습니다(예: `mean_dep_length`, `rare_word_ratio`). 굴곡이 seed 간에 재현되므로 무작위 잡음은 아니며, 작은 학습 데이터(339개 문서)와 세밀한 grid(G=10)에서 학습된 패턴으로 보입니다. 이런 굴곡은 언어학적으로 해석하기 어렵습니다. 따라서 "edge function을 볼 수 있다"는 것과 "언어학적으로 읽힌다"는 것은 구분해야 합니다.
- **존재 효과와 강도 효과**: Zero-inflated feature에서는 0 → 첫 비영 값의 도약(존재 효과)과 비영 구간 내 변화(강도 효과)가 섞여 있습니다. 예를 들어 `negation_ratio → limitation_of_liability`는 부정어가 나타나면 logit이 약 +1.0 오르지만, 비율이 커지면 다시 내려갑니다.

#### 한계

| 한계 | 영향 |
| --- | --- |
| 방향 지표가 존재 효과와 강도 효과를 섞음 | 존재 효과는 기대와 맞아도 opposite로 분류될 수 있음. 두 효과를 분리한 지표가 필요함 (`TODO`) |
| 데이터 방향은 marginal, 모델 곡선은 conditional | 상관된 feature가 있으면 둘이 정당하게 다를 수 있음 (예: `hurtlex_disability`: 데이터 flat, 모델 ↓) |
| 기대 방향을 한 명이 사전에 정의함 | 전문가 검증 전임 (§4.10). 관찰 2처럼 기대 자체가 틀릴 수 있음 |
| 임계값(ρ 0.3, p 0.01, 분위수 21개)은 사전 선택값 | 민감도 분석 미실시 (`TODO`) |
| KAN-deep은 native class별 곡선이 없음 | First-layer edge 해석은 §7.2 한계 2에 해당하며 PD로만 평가 |

### 9.5 Additional Experiments

| 실험 | 목적 | 우선순위 |
| --- | --- | --- |
| Depth/width ablation | 상호작용 용량과 성능의 관계 | 중 |
| Grid size / grid extension ablation | Spline 해상도의 영향 | 중 |
| Sparsity 정규화·pruning ablation | 해석 가능성과 성능의 trade-off | 중 |
| GAM + pairwise interaction | Interaction을 명시한 additive 모델과 KAN 비교 | 중 |
| Attribution 정의 비교 ([§7.2](#72-제안된-attribution-정의) 대안) | 결론이 정의에 민감한지 확인 | 중–상 |
| Feature group ablation | 어휘/구문 feature의 기여 분리 | 하 |
| 넓은 hyperparameter search | 성능 상한 확인 | 하 |

### 9.6 RQ3 결과: Faithfulness·Stability (v0, 2026-11-30)

**구현**: 설계는 [§8.3.5](#835-확정된-rq3-설계-2026-11-30)에 있고, `scripts/run_rq3.py`로 결과를 `results/phase_a/rq3/`에 생성합니다. 생성 파일은 `faithfulness_detail.csv`, `faithfulness_summary.csv`, `perturbation_detail.csv`, `seed_detail.csv`, `stability_summary.csv`입니다. 대상은 175개 최종 run 전체이며, 기존 checkpoint를 재사용했으므로 재학습은 하지 않았습니다.

#### Faithfulness

아래 값은 전체 효과 $p(x)-p(b)$에 대한 **비율**의 AOPC($k\in\{1,3,5,10\}$ 평균)입니다. Run 간 평균이며, 괄호 안은 무작위 순위로 계산한 값입니다. Comprehensiveness는 높을수록, sufficiency는 낮을수록 faithful합니다.

| Model | Method | OneStopEnglish comp ↑ / suff ↓ | HateXplain comp ↑ / suff ↓ | UNFAIR-ToS comp ↑ / suff ↓ |
| --- | --- | --- | --- | --- |
| Linear | native | 0.722 / 0.299 | **0.976** / **0.022** | **0.980** / 0.321 |
| GAM | native | **0.787** / **0.202** | 0.959 / 0.030 | 0.978 / **0.217** |
| MLP | IG | 0.707 / 0.209 | 0.960 / 0.099 | 0.981 / 0.290 |
| KAN-1 | native | 0.727 / 0.324 | 0.958 / 0.035 | 0.970 / 0.266 |
| KAN-1 | 식 (3) | 0.688 / 0.368 | 0.704 / 0.275 | 0.923 / 0.422 |
| KAN-deep | IG | 0.776 / 0.267 | 0.919 / 0.072 | 0.966 / 0.233 |
| KAN-deep | 식 (3) | 0.763 / 0.283 | 0.756 / 0.249 | 0.866 / 0.435 |
| (무작위 순위) | | 0.17–0.20 / 0.76–0.84 | 0.15–0.18 / 0.83–0.86 | 0.23–0.28 / 0.91–0.95 |

$k=1$에서는 차이가 더 커집니다. 예를 들어 HateXplain KAN-1의 comprehensiveness 비율은 식 (3)에서 0.436, native에서 0.845이고, GAM은 0.864, Linear는 0.894입니다.

#### Stability

| Model | Method | Seed global Spearman (OSE / HX / UT) | Seed top-5 Jaccard (OSE / HX / UT) | Perturbation top-5 Jaccard (OSE / HX / UT) |
| --- | --- | --- | --- | --- |
| Linear | native | — (결정적) | — | 0.907 / 0.964 / 0.963 |
| GAM | native | **0.986** / **0.997** / 0.987 | 0.953 / 1.000 / 0.800 | 0.869 / 0.870 / 0.823 |
| MLP | IG | 0.933 / 0.953 / 0.984 | 0.840 / 0.800 / 1.000 | 0.890 / 0.945 / 0.949 |
| KAN-1 | native | 0.946 / 0.917 / **0.999** | 0.776 / 0.800 / 1.000 | 0.869 / 0.895 / 0.853 |
| KAN-1 | 식 (3) | 0.941 / 0.949 / 0.978 | 0.880 / 1.000 / 0.767 | 0.881 / 0.934 / 0.867 |
| KAN-deep | IG | 0.897 / 0.859 / 0.846 | 0.752 / 0.571 / 1.000 | 0.832 / 0.888 / 0.896 |
| KAN-deep | 식 (3) | 0.901 / 0.846 / 0.830 | 0.867 / 0.667 / 0.570 | 0.875 / 0.952 / 0.972 |

Perturbation 순위 Spearman은 모든 설정에서 0.94–1.00이므로 표에서 생략했습니다. Lipschitz 추정치는 attribution의 크기에 비례하므로 모델 간 직접 비교에는 쓰지 않습니다. 다만 UNFAIR-ToS GAM의 중앙값이 14.4로 두드러지게 컸습니다(KAN-1 native 5.3, Linear 1.2). EBM의 shape function은 계단 함수이므로 작은 입력 변화가 bin 경계를 넘으면 attribution이 불연속적으로 바뀌기 때문으로 보입니다.

#### 관찰

1. **제안서 식 (3)은 일관되게 가장 덜 faithful합니다.** 세 데이터셋 모두에서 KAN-1 식 (3)은 보정한 native 정의보다 comprehensiveness가 낮고 sufficiency가 높습니다. HateXplain에서는 차이가 특히 커서 0.704/0.275 대 0.958/0.035입니다. 원인은 §7.2 한계 1에서 예상한 기준점 문제입니다. 식 (3)은 $\lvert\phi(x_i)\rvert$를 그대로 쓰므로, feature가 기준값(원시값 0)에 있어도 edge의 상수 offset 때문에 큰 attribution을 받습니다. 따라서 **KAN 설명을 그대로 읽으면 faithful하지 않으며, 기준점 보정이 필요합니다.**
2. **보정 후 KAN-1은 Linear·GAM의 native 설명과 비슷한 수준이며, 더 낫지는 않습니다.** HateXplain에서 0.958(KAN-1), 0.959(GAM), 0.976(Linear)이고, UNFAIR-ToS에서 0.970, 0.978, 0.980입니다. OneStopEnglish에서는 GAM이 가장 높습니다(0.787 대 0.727). 1-layer KAN과 GAM은 모두 additive 모델이고 같은 기준점을 쓰므로, attribution이 정의상 exact decomposition이 됩니다. 따라서 이 결과는 구조적으로 예상된 것입니다. **RQ3의 "더 faithful한가"에 대한 답은 "아니다, 비슷하다"입니다.**
3. **KAN-deep에서는 first-layer 합(식 (3))이 end-to-end IG보다 덜 faithful합니다.** HateXplain 0.756 대 0.919, UNFAIR-ToS 0.866 대 0.966입니다. 이는 §7.2 한계 2(downstream 무시)의 정량적 증거입니다. OneStopEnglish에서만 두 정의의 차이가 작았습니다(0.763 대 0.776).
4. **Seed stability는 GAM이 가장 높고 KAN-deep이 가장 낮습니다.** KAN-deep의 global Spearman은 0.83–0.90이고, HateXplain top-5 Jaccard는 0.57–0.67입니다. 이는 RQ1 관찰 5(KAN-deep PD 곡선의 seed 간 불안정성)를 뒷받침합니다. KAN-1은 데이터셋에 따라 다릅니다. UNFAIR-ToS에서는 0.999로 가장 안정적이었는데, 이 데이터셋에서는 pruning이 채택되지 않았습니다. 반면 HateXplain(0.917)에서는 pruning이 모든 run에서 채택되었고, seed마다 제거된 feature가 달라 GAM(0.997)보다 낮습니다.
5. **Prediction stability와 explanation stability는 다릅니다.** HateXplain KAN-1의 seed 간 성능 표준편차는 0.003으로 작지만(§9.3), top-5 feature 집합의 Jaccard는 0.80입니다.

#### 한계

| 한계 | 영향 |
| --- | --- |
| HateXplain·UNFAIR-ToS는 test 행마다 평균 12–13개 feature만 기준값 $b$와 다름 (OneStopEnglish는 24개 모두) | $k=10$이면 사실상 모든 정보를 제거하므로 큰 $k$에서는 모델 간 차이가 줄어듦. $k=1, 3$의 결과가 더 변별력이 있음 |
| 기준값 $b$ 대체는 상관된 feature와 결합해 비현실적인 입력을 만들 수 있음 | Marginal 샘플링 대체로 robustness를 확인하지 않음 (`TODO`, 선택) |
| Perturbation 순위 Spearman은 0인 attribution의 동점이 많아 1에 가까움 | Top-5 Jaccard를 주 지표로 해석함 |
| Lipschitz 추정치는 attribution 크기에 비례함 | 모델 간 비교에는 쓰지 않고 같은 모델 안의 정의 비교에만 사용함 |
| MLP·KAN-deep의 IG는 post-hoc 설명임 | "native" 설명과는 다른 범주로 보고함 |

---

## 10. Experiment Results Management

### 10.1 Experiment ID `[제안]`

모든 실험은 고유 ID를 가집니다.

```
A-{dataset}-{model}{depth}-{featset}[-f{fold}]-s{seed}
```

`-f{fold}`는 CV를 사용하는 OneStopEnglish에만 붙입니다.

`[예시]` `A-ose-kan2-fv0-f0-s0` → Phase A, OneStopEnglish, 2-layer KAN, feature spec v0, fold 0, seed 0

### 10.2 디렉토리 구조 `[제안]`

아래 파일명은 **형식 예시**이며, 실제 존재하는 파일이 아닙니다.

```
results/phase_a/
├── summary/
│   └── metrics_all.csv          # 실험별 지표 한 줄 요약 (보고서 표의 원천)
├── runs/
│   └── A-ose-kan2-fv0-f0-s0/
│       ├── meta.json            # git commit, config 경로, 환경, 실행 시각
│       ├── config.yaml          # 실행에 사용한 전체 설정 사본
│       ├── metrics.json         # Accuracy, Macro-F1 등
│       ├── attributions_global.csv
│       ├── faithfulness.json
│       └── figures/
│           └── edge_mean_dependency_length.png
├── stability/
│   └── A-ose-kan2-fv0.json      # seed 간 Spearman, Jaccard (여러 run에 걸친 결과)
└── ablations/
    └── A-ose-kan-depth.csv
```

### 10.3 `meta.json` 필수 항목 `[제안]`

| 필드 | 내용 |
| --- | --- |
| `exp_id` | 실험 ID |
| `git_commit` | 실행 시점 commit hash |
| `git_dirty` | 커밋되지 않은 변경 존재 여부 (true면 보고서 수치로 사용하지 않음) |
| `config_path` | 사용한 config 파일 |
| `feature_spec_version` | Feature spec 버전 |
| `split_file` | Split 파일 경로와 버전 |
| `seed` | Random seed |
| `env` | Python 및 주요 라이브러리 버전, 하드웨어 |
| `artifact_uri` | Checkpoint 외부 저장 위치 (해당 시) |
| `timestamp` | 실행 시각 |

### 10.4 저장 위치 구분

| 종류 | 저장 위치 | 예 |
| --- | --- | --- |
| Source code, config, feature spec | **Git 커밋** | `src/phase_a/`, `configs/` |
| 작은 재현 가능 결과 | **Git 커밋** | `metrics_all.csv`, `meta.json`, figure |
| 대용량 데이터·feature table·checkpoint | **외부 저장소** (위치 `TODO`) 또는 Git LFS | 원본 데이터, 대량 local attribution |

### 10.5 보고 수치 추적 규칙 `[제안]`

보고서와 발표에 들어가는 모든 수치는 `metrics_all.csv`의 한 행으로 추적할 수 있어야 하며, 그 행의 `exp_id`로 `meta.json`의 `git_commit`과 `config.yaml`을 찾을 수 있어야 합니다. 팀원은 `git checkout <git_commit>` 후 같은 config로 실행하여 결과를 재현할 수 있어야 합니다.

---

## 11. Integration with Phase B

### 11.1 Phase A가 Phase B에 제공해야 하는 항목

| 항목 | 내용 | 이유 |
| --- | --- | --- |
| Feature 정의 | Feature spec 파일 (이름, 설명, 계산 방식, 출처) | Phase B concept의 의미를 고정 |
| Feature 이름과 순서 | Spec의 순서 = concept vector 좌표 순서 | Concept head 출력과 target을 정렬 |
| Feature 차원 $d$ | Task별 $d$ 및 concept group 분할 ($d_1,\dots,d_K$) | Concept head 크기 결정 ($K$개 group 구성 `TODO`) |
| Feature 추출 결과 | 모든 split의 $c = \psi(t)$ | Stage 1 학습 target |
| Train/val/test split | Phase A와 같은 split 파일 | 두 Phase 결과를 같은 test set에서 비교 |
| 정규화 메타데이터 | Train에서 fit한 scaler 파라미터 | Concept 회귀 target의 스케일을 통일. 정규화된 값을 target으로 쓸지 `TODO` |
| Concept target 값 | 정규화된 feature table | Stage 1 손실 계산 |

### 11.2 같은 개념 정의가 필요한 이유

Phase B의 질문은 "고정 추출 대신 학습된 concept을 쓰면 성능과 설명 품질이 어떻게 달라지는가"입니다. Phase B의 concept이 Phase A의 feature와 다른 의미를 가지면, 두 Phase의 차이를 입력 생성 방식의 차이로 해석할 수 없습니다. 또한 Phase B의 attribution이 "linguistic explanation"으로 성립하는 근거도 concept의 이름과 의미가 Phase A에서 정의되었다는 데 있습니다. `[확정: "Because every input of f is a named concept"]`

### 11.3 Phase A와 Phase B의 차이

| | Phase A | Phase B |
| --- | --- | --- |
| 입력 생성 | 고정 규칙 $\psi(t)$ | 학습된 $\hat{c} = [g_1(h); \dots; g_K(h)]$ |
| 입력의 오차 | 추출 규칙의 오차만 존재 | Concept 예측 오차가 추가됨 |
| 학습 단계 | 분류기 1단계 | Stage 1 (concept) + Stage 2 (분류기) |
| 라벨 정보 | Feature에 라벨 정보 없음 | Stage 1이 라벨 없이 학습되므로 concept에 라벨 정보 없음 `[확정]` |

> **Leakage 주의**: Phase B Stage 1에서 test split의 concept target을 학습에 사용하면 안 됩니다. Phase A의 split 파일을 그대로 사용해야 합니다.

---

## 12. Implementation Checklist

저장소 내 근거가 있는 항목만 완료로 표시합니다.

### Environment
- [x] 실험 환경 정의 및 검증 (`pyproject.toml`, `uv.lock`, `scripts/check_env.py`)

### Dataset acquisition
- [x] OneStopEnglish 확보 및 출처·라이선스 기록
- [x] HateXplain 확보 및 출처·라이선스 기록
- [x] HateCheck 확보
- [x] HateCheck 참고문헌 추가 (README)
- [x] UNFAIR-ToS (LexGLUE) 확보
- [x] `data/README.md`에 다운로드 절차 문서화 (`scripts/download_data.py`)

### Dataset inspection
- [x] 샘플 수, 클래스 분포, 텍스트 길이 분포 확인
- [x] 라벨 정의와 포맷 검증 ([§3.4](#34-미결정-데이터-사항-요약))
- [x] 공식 split 존재 여부 확인

### Data preprocessing
- [x] 라벨 매핑, multi-label 처리 결정 (`data/labels/`, `scripts/make_labels.py`)
- [ ] OneStopEnglish 분류 단위(문서/문장) 확정
- [x] 고정 split 파일 생성 (`scripts/make_splits.py` → `data/splits/`)
- [ ] 텍스트 정제 규칙 결정 및 문서화

### Linguistic feature selection
- [x] LFTK 버전과 NLP 파이프라인 고정 (`uv.lock`)
- [x] Task별 후보 feature 목록 작성 (`src/phase_a/features/candidates.py`)
- [x] 상관 분석(train only) 및 중복 feature 제거 (`scripts/select_features.py`)
- [x] Feature별 expected direction 기록 (팀 검토 필요)
- [x] Feature spec v0 확정 (`configs/phase_a/features/`)

### Feature extraction
- [x] LFTK feature 추출
- [x] Custom feature 구현 (dependency length, lexicon count 등, `tests/test_features.py`)
- [x] 결측값 확인 (전 데이터셋 NaN 0개)
- [x] Train-only 정규화 및 normalizer 저장 (quantile, `normalizer_v0*.json`)
- [x] Feature table을 data contract 형식으로 저장 (`features_v0*.parquet`, `tests/test_normalize.py`)

### Baseline training
- [x] Linear 학습 및 tuning
- [x] Additive GAM 학습 및 tuning (EBM, `interactions=0`)
- [x] MLP 학습 및 tuning
- [ ] Parameter-matched MLP 선택 (KAN 설정 확정 후)

### KAN training
- [x] KAN 구현 라이브러리 선택 및 버전 고정 (pykan 0.2.8)
- [x] 1-layer KAN 학습
- [x] Deeper KAN 학습
- [x] Sparsity 정규화, grid extension, pruning, fine-tuning 적용 (validation 기준 pruning 채택, §6.2a)
- [ ] 파라미터 수 기록

### KAN visualization
- [x] Edge function을 원시값 축으로 시각화 (KAN-1, `results/phase_a/rq1/figures/`)
- [x] Feature 분포 overlay (분위수 눈금, 값 0은 점으로 분리)
- [x] 여러 seed 곡선 overlay
- [x] RQ1 linguistic alignment (expected·data·model 방향, §9.4)
- [ ] 존재 효과와 강도 효과를 분리한 alignment 지표
- [ ] HateCheck에서 집단 명칭 feature 기여도 분석 (§9.4 관찰 3 검증)

### Model performance evaluation
- [x] 모든 모델·seed의 지표 계산 (baseline)
- [x] `metrics_all.csv` 집계
- [x] HateCheck 평가 (baseline, 기능별 정확도 포함)

### Faithfulness evaluation
- [x] Attribution 정의 확정 (§8.3.5)
- [x] Feature 제거 방식과 $k$ 확정 (§8.3.5)
- [x] Comprehensiveness, Sufficiency 계산 (random baseline 포함)

### Stability evaluation
- [x] Seed 간 Spearman, Jaccard 계산
- [x] Perturbation 방식 확정 및 sensitivity 계산
- [ ] Prediction stability 별도 보고

### Ablation studies
- [ ] Depth ablation
- [ ] Grid / regularization / pruning ablation (여유 시)

### Phase B handoff
- [ ] Feature spec, split, scaler, feature table 전달
- [ ] Concept group 분할 합의

### Result sharing
- [ ] `results/phase_a/` 구조로 결과 커밋
- [ ] 보고 수치의 `exp_id` 추적 확인

### Documentation updates
- [ ] 본 문서의 `TODO` 항목 갱신
- [ ] README 진행 상황 표 갱신

---

## 13. Open Questions and Risks

### 13.1 미결정 사항과 결과 타당성에 미치는 영향

| 미결정 사항 | 결과에 미치는 영향 |
| --- | --- |
| **Task별 feature set** | **v0 확정 (2026-11-28)**: 라벨을 쓰지 않는 기준으로 선정했습니다(§4.10). 남은 위험: (1) UNFAIR-ToS 키워드가 라벨 정의와 가까워 해석 결과가 자명해질 수 있음, (2) HateXplain 구문 feature의 parse 품질, (3) 기대 방향이 아직 팀 검토 전임. Feature가 바뀌면 모든 모델의 성능과 설명이 함께 바뀌므로 v0 이후 변경은 버전을 올려 관리합니다. |
| **Categorical·multi-label target 처리** | **결정됨 (2026-11-28)**: HateXplain 3-class, UNFAIR-ToS 8-label multi-label, HateCheck는 `hatespeech`→hateful 매핑. 남은 위험: UNFAIR-ToS 희소 라벨(test Arbitration 7개)로 인해 라벨별 결과의 분산이 크고, multi-label attribution·faithfulness 정의가 단일 라벨보다 복잡합니다. |
| **KAN hyperparameter** | Grid size와 정규화 강도는 edge function의 매끄러움과 sparsity를 직접 결정합니다. 따라서 RQ1의 곡선 해석이 hyperparameter 선택에 좌우될 수 있습니다. |
| **Attribution 정의** | Signed/absolute, 기준점 보정, 클래스별 여부에 따라 feature 순위가 달라지며, RQ3의 결론이 정의 선택의 산물이 될 수 있습니다. |
| **Feature perturbation 전략** | 평균 대체는 비현실적인 입력을 만들 수 있어, faithfulness 지표가 설명의 품질보다 모델의 OOD 동작을 측정하게 될 수 있습니다. |
| **모델 비교의 공정성** | KAN만 집중적으로 tuning하거나 파라미터 수가 크게 다르면, 성능 차이를 구조의 차이로 해석할 수 없습니다. |
| **설명 평가 프로토콜** | Expert expectation을 누가 어떻게 정의하는지에 따라 alignment가 주관적 판단이 될 수 있습니다. 결과를 보기 전에 기대 방향을 기록해야 확증 편향을 줄일 수 있습니다. |
| **학습 예산과 실험 범위** | 일정상 seed 수나 데이터셋 수를 줄여야 할 수 있습니다. Seed 수가 적으면 stability 추정의 신뢰도가 낮아집니다. |

### 13.2 Source Document Discrepancies

| # | 항목 | 제안서 (`proposal/proposal.pdf`) | 발표 자료 (`proposal/KAN.md`) / 작업 요청서 | 처리 |
| --- | --- | --- | --- | --- |
| 1 | Attribution 식 (3) | $\sum_j \lvert\phi_{0,j,i}(x_i)\rvert$ (원본 PDF 렌더링으로 확인) | 발표 자료도 절댓값 사용. 작업 요청서는 "제안서는 절댓값 없음"으로 기술 | 저장소 자료 기준으로는 불일치 없음. 다른 제안서 버전 확인 `TODO`. 최종 정의는 연구 결정 사항 `TODO` |
| 2 | GAM의 상호작용 | "명시적 pairwise 항 외의 상호작용 불가" | "Why KAN?" 표: "None: purely additive" / "Models Compared" 표: "Explicit pairwise terms only" | 주 baseline은 순수 additive로 정의 `[제안]`, pairwise GAM은 추가 실험 |
| 3 | GAM과 1-layer KAN | "A one-layer KAN is additive like a GAM" (유사) | "GAM (= 1-layer KAN)" (동일 표기) | 함수 형태는 같지만 구현은 다르므로 별도 모델로 학습·보고 ([§5.4.6](#546-one-layer-kan-deeper-kan-gam-mlp의-관계)) |
| 4 | 분류기 범위 | Problem Definition: "A classifier f, either an MLP or a KAN" | Phase A: 네 분류기 모두 사용 | Phase A는 네 분류기, Phase B는 MLP/KAN으로 해석 |
| 5 | RQ2 표현 | "Extra capacity of a KAN over a GAM … readable nonlinearities or opaque interactions?" | 작업 요청서: "deeper KANs … can the learned interactions be interpreted?" | 의미상 일치. 제안서 표현을 기준으로 함 |
| 6 | RQ3 비교 대상 | "more faithful and more stable than the native explanations of linear and GAM models" | 작업 요청서: 일반적 faithfulness·stability | 제안서 기준으로 Linear·GAM 대비 비교를 주 질문으로 둠. MLP post-hoc 포함 여부 `TODO` |
| 7 | 일정 | 11/30–12/4 "Final report writing" | 작업 요청서: 12/6 발표 자료 제출, 12/7 발표 | 보고서 마감일은 미확인 |
| 8 | HateCheck | 본문에서 사용하나 참고문헌 누락 | 발표 자료도 서지 정보 없음 | README 참고문헌에 Röttger et al.(2021) 추가 (ACL Anthology 기준). 최종 보고서 반영 필요 |

### 13.3 주요 위험과 대응

| 위험 | 대응 `[제안]` |
| --- | --- |
| 일정 부족 (제안서 일정상 학습 기간 경과) | Core experiment를 한 데이터셋에서 먼저 완성 |
| KAN 성능이 baseline보다 낮음 | 선행 연구(Yu et al., 2024)와 일치할 수 있는 결과이며, 실패가 아닌 발견으로 보고. 설명 품질 축의 비교는 유지 |
| Feature 추출 속도 (파싱 비용) | 추출 결과를 캐싱하고 한 번만 계산 |
| 라이브러리 버전에 따른 결과 변화 | 환경 고정 및 `meta.json` 기록 |
| 혐오 표현 데이터 취급 | 원문을 결과 파일이나 figure에 노출하지 않음 |
