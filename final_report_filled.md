# Do Kolmogorov-Arnold Networks Give Faithful Linguistic Explanations?

**팀원**: 명세현, 이세은, 전준화, 황예찬 `[확인: @unist.ac.kr 이메일]`

> 이 문서는 서버(`nlp_final_kan/fix-phase-b-review`)의 실험 결과와 파라미터 수를 맞춘 주 실험 MLP 재실행 결과(`report_data/mlp_matched_main/`)를 반영한 최종 보고서 정리본이다.
> 모든 수치의 출처 파일은 맨 끝 "데이터 파일 목록"에 있고, 파일은 `report_data/` 폴더에 저장되어 있다.
> 남은 `[확인]`은 서버 자료로는 알 수 없어 팀이 직접 정해야 하는 항목이다.

## Abstract (300 단어 미만)

**Q. 문제의 동기가 무엇인가?**
고위험 NLP 분류에서는 정확도뿐 아니라 판단 근거의 검증 가능성이 중요하다. KAN은 edge마다 학습 가능한 단변수 함수를 두어 해석 가능한 대안으로 제안되었으나, 언어 분류에서 그 설명이 타당한지는 정량적으로 검증된 적이 없다.

**Q. 이 프로젝트의 목표**
KAN이 NLP 분류에서 언어학적으로 타당하고 faithful하며 안정적인 설명을 제공하는지, 그 대가로 정확도를 얼마나 잃는지 기존 해석 가능 모델(Linear, GAM) 및 동일 파라미터 규모의 MLP와 같은 입력에서 비교 검증한다.

**Q. 이 프로젝트의 기여**
- 규칙 기반 언어 feature(Phase A)와 encoder 예측 concept(Phase B) 두 환경에서 세 벤치마크에 걸쳐 Linear, GAM, 파라미터 매칭 MLP, KAN을 비교함으로써, 입력 표현과 분류기 구조의 효과를 분리해 결론의 일반성을 검증했다.
- 설명 품질을 언어학적 정합률, 예측 충실도(faithfulness), 실행 간 안정성으로 측정함으로써, 시각적으로 읽히는 곡선이 실제로 타당하고 신뢰할 수 있는지 객관적으로 판별했다.
- 학습된 곡선과 예측·오류 사례를 정성 분석함으로써, 설명이 기대나 실제 판단과 어긋나는 원인(말뭉치 분포, pruning, attribution 정의)을 규명했다.

**Q. 이 프로젝트의 주요 발견**
- **가독성이 타당성과 충실도를 보장하지 않는다**: 정합성은 모델 구조보다 데이터·feature 설계에 좌우되며, 희소화 pruning이 유효 feature를 지워 해석 가능성을 해칠 수 있다.
- **가법 구조에 층을 쌓는 것만으로는 절충이 풀리지 않는다**: 다층 KAN은 동일 파라미터 규모에서도 상호작용 이득을 안정적으로 학습하지 못하고 실행 간 설명 변동성이 가장 크다.
- **충실도는 구조보다 attribution 정의에 좌우된다**: 기준점 보정 없는 edge 절댓값 합산은 큰 상수 항을 중요도로 오인해 예측 기여를 충실히 반영하지 못한다.
- **concept bottleneck은 분포 내 손실과 분포 외 강건성의 트레이드오프를 만든다**: 명명된 언어 concept으로 압축하면 분포 내 정확도는 일부 낮아지지만, 철자 변형 같은 분포 외 입력에서는 규칙 기반·비압축 표현보다 강건하다.

## 1. Introduction

**Q. 문제가 무엇이고, 왜 어렵거나 중요한가?**
- 문제: 고위험 NLP 분류에서 모델의 설명이 실제 판단 과정을 반영하고(faithful), seed나 입력 변화에 흔들리지 않고(stable), 전문가가 언어학적으로 검증할 수 있어야(linguistically meaningful) 한다.
- 어려운 이유: 세 조건을 동시에 만족하면서 정확도까지 유지하는 모델이 드물다. 설명이 그럴듯해 보이는 것과 실제로 faithful한 것은 별개여서, 그림만 보고는 판단할 수 없고 측정이 필요하다.

**Q. 기존 방법은 왜 성공하거나 실패하는가?**
- Black-box(MLP, Transformer) + 사후 설명(LIME, SHAP, IG): 정확도는 높지만 설명이 모델의 실제 판단 과정을 반영하지 않을 수 있고 작은 입력 변화에 민감하다.
- Linear, GAM: feature별 기여를 계수나 shape function으로 바로 읽을 수 있지만, 가법 구조라 feature 간 상호작용을 표현하지 못한다. 언어에서는 상호작용이 중요하다(부정어가 감성을 뒤집음, 문장 길이의 영향이 어휘 난이도에 따라 달라짐).
- 즉 "읽을 수 있는 모델은 상호작용을 못 잡고, 상호작용을 잡는 모델은 읽을 수 없다"는 공백이 있다.

**Q. 접근법과 결과의 핵심 아이디어는 무엇인가?**
- KAN은 node의 고정 activation 대신 **edge**마다 학습 가능한 단변수 함수를 둔다. 1층 KAN은 GAM처럼 가법적이고, 층을 쌓으면 edge 함수를 읽을 수 있는 채로 상호작용을 표현할 수 있다. 따라서 위 공백을 메울 후보다.
- 이 가능성을 두 단계로 검증한다. Phase A는 의미가 확정된 규칙 기반 언어 feature를 입력으로 써서 KAN 자체의 해석 가능성을 본다. Phase B는 사전학습 encoder가 예측한 언어 concept을 입력으로 써서 현실적 설정에서도 결론이 유지되는지 본다.
- 결과: 가법 구조인 KAN-1은 GAM 대비 이득이 거의 없었고, 상호작용을 위해 은닉층을 추가한 KAN-deep은 동일한 파라미터 규모의 MLP가 얻는 상호작용 이득을 안정적으로 학습하지 못했다.

**Research Question (도식으로 제시, 답이 있는 절을 함께 표기)**

| RQ | 질문 | 답하는 곳 |
| --- | --- | --- |
| RQ1 | 학습된 KAN edge 함수가 언어학적으로 타당한가? | 5절 |
| RQ2 | GAM을 넘는 KAN의 용량이 정확도를 올리는가? 그 이득은 읽을 수 있는 비선형성에서 오는가, 상호작용에서 오는가? | 4.4절 |
| RQ3 | KAN에서 읽은 설명이 Linear, GAM의 설명보다 faithful하고 안정적인가? | 5절 |

**Q. 프로젝트의 Contribution (Introduction 맨 끝)**
1. **입력과 구조의 분리 검증**: 규칙 기반 언어 feature(Phase A)와 사전학습 encoder가 예측한 언어 concept(Phase B) 두 설정의 세 벤치마크에서 KAN과 기존 해석 가능 모델·동등 규모 MLP를 동일 조건으로 비교함으로써, 관찰된 성능 및 해석 가능성 특성이 특정 입력 표현의 산물이 아니라 분류기 구조에서 비롯됨을 확인했다.
2. **해석 가능성의 정량 평가 체계 적용**: 정성적 시각화에 머물렀던 KAN의 해석 가능성을 언어학적 정합률, 예측 충실도(faithfulness), 실행 간 안정성으로 정량화함으로써, "함수를 직접 읽을 수 있다"는 성질과 "설명이 타당하고 충실하다"는 성질이 별개임을 실증적으로 판별할 수 있게 했다.
3. **설명 실패 메커니즘의 정성 규명**: 학습된 edge 곡선과 개별 성공·오류 사례를 직접 대조함으로써, 설명의 정합성·충실도 저하가 pruning으로 인한 의미 있는 feature 소실, 기준점 보정이 빠진 attribution 정의, 말뭉치 고유의 상관 구조에서 기인함을 밝혔다.
4. **모델 크기 통제를 통한 원인 분리**: 은닉층을 둔 KAN-deep과 학습 가능한 파라미터 수를 맞춘 1층 MLP를 주 실험에서 직접 비교함으로써, 다층 KAN이 feature 상호작용 이득을 안정적으로 확보하지 못하는 원인이 모델 크기 차이가 아니라 최적화·학습 특성에 있음을 도출했다.

## 2. Related Work

**Q. 해당 분야 기존 연구의 개관**
- **사후 설명과 그 한계**: LIME, SHAP, IG는 black-box 모델에 적용되지만 faithfulness와 robustness 문제가 보고되었다. 이것이 구조 자체가 해석 가능한 모델을 쓰자는 주장의 근거다(Rudin, 2019).
- **KAN**: Liu et al.은 B-spline edge, grid extension, sparsification·pruning·symbolification 도구를 제안했다. 해석 가능성은 과학 함수 근사에서 정성적으로만 보였다. 동일 파라미터·FLOPs 조건에서는 symbolic formula 과제 밖에서 대체로 MLP에 뒤진다(Yu et al., 2024).
- **구조적으로 해석 가능한 모델**: GAM과 EBM은 feature마다 shape function 하나를 학습하며, 1층 KAN과 가장 가까운 baseline이다. Concept Bottleneck Model(Koh et al., 2020)은 예측을 사람이 해석할 수 있는 concept을 거치게 한다. Phase B가 이 구조를 따르되 concept에서 label로 가는 층을 Linear, GAM, MLP 또는 KAN으로 바꾼다.
- **언어 feature**: 규칙 기반 feature는 가독성 평가에서 여전히 경쟁력이 있고, LFTK(Lee and Lee, 2023)가 약 200개를 제공한다. feature마다 언어학적 의미가 알려져 있어 edge 함수의 방향을 전문가 기대와 대조할 수 있다.
- **설명 평가**: faithfulness는 ERASER(DeYoung et al., 2020)의 comprehensiveness, 안정성은 Alvarez-Melis and Jaakkola(2018)를 따른다.
- **우리 위치**: 위 연구는 KAN의 해석 가능성을 비언어 데이터에서 정성적으로만 평가했다. 우리는 언어 분류에서 정량 지표로 평가한다.

## 3. Approach

**Q. KAN은 어떻게 학습하고 어떻게 출력을 내는가? (MLP vs KAN 구조 그림 + 수식)**
- MLP 한 층: 입력의 weighted sum에 고정 activation을 적용한다. 학습되는 것은 weight이고, 한 입력의 영향이 여러 weight에 흩어져 있어 직접 읽기 어렵다.
- KAN 한 층: `x_{l+1,j} = Σ_i φ_{l,j,i}(x_{l,i})`, `φ(x) = w_b·silu(x) + w_s·Σ_k c_k B_k(x)` (B_k는 cubic B-spline basis). 학습되는 것은 edge별 곡선이고, 입력 feature i가 출력에 미치는 영향을 곡선 하나로 그릴 수 있다.
- 학습: cross-entropy + sparsity regularizer(L1 + entropy), 선택적으로 grid extension, 이후 약한 edge를 pruning하고 fine-tuning한다. Pruning 뒤 validation loss가 2% 넘게 나빠지면 pruning 전 모델을 쓴다.
- 설명 읽기: 제안서가 정의한 local attribution은 1층 edge 함수 출력의 절댓값 합 `e_i(x) = Σ_j |φ_{0,j,i}(x_i)|`, global importance는 그 데이터 평균, shape function은 edge 곡선 자체다. 본 실험에서는 기준점(train 중앙값)에서의 값을 빼서 변화량만 재는 native 항 기반 설명과 Integrated Gradients도 함께 평가한다.
- 그림과 수식 전체는 `report/main.tex`(Figure 1, 식 1–9)에 작성되어 있다.

**Q. 왜 Phase로 나누는가? 나누면 무엇을 확인할 수 있는가?**
- Phase A만 하면: 입력 의미가 확정되어 있어 KAN 자체의 해석 가능성을 깨끗하게 볼 수 있지만, 규칙 기반 언어 feature는 정보 손실이 커서 현실적 성능과 거리가 있다.
- Phase B를 더하면: 사전학습 encoder를 쓰는 현실적 설정에서도 Phase A의 결론이 유지되는지, 그리고 해석 가능한 concept으로 입력을 제한하는 비용(bottleneck 비용)이 얼마인지 확인할 수 있다.
- 두 Phase는 분류기의 입력이 어디서 오는지만 다르고 분류기는 같다.

**비교 대상**
- **Phase A (규칙 기반 언어 feature 입력, ψ)**: 규칙으로 추출한 언어 feature를 Linear, GAM, 파라미터 수를 맞춘 MLP, KAN-1(1층), KAN-deep(은닉층 1개)에 입력한다.
- **Phase B (encoder가 예측한 언어 concept 입력, ĉ)**: roberta-base가 규칙 기반 언어 feature를 예측하도록 학습하고(Stage 1), 그 출력인 예측 concept을 같은 분류기에 입력한다(Stage 2). Stage 1 학습에는 분류 label을 사용하지 않는다. 다만 예측된 concept에는 규칙 기반 feature로 설명되지 않는 label 관련 정보가 일부 섞여 들어갈 수 있어(concept leakage), 이를 5절에서 별도로 점검한다. 학습 데이터에 대한 예측 concept은 3-fold cross-fitting으로 만든다.
- **참조 입력**: 비압축 768차원 encoder 표현(h), 그리고 train으로 fit한 PCA를 통해 예측 concept과 같은 차원(d)까지 축소한 비명명 encoder 표현(h_pca).

## 4. Experiments

### 4.1 Data

| 데이터셋 | 과제 | 입력 → 출력 | 규모 (train / val / test) | feature 차원 (d) | 인용 |
| --- | --- | --- | --- | --- | --- |
| OneStopEnglish | 가독성 평가 | 기사 → 3-class 난이도 (ele, int, adv) | 567개 (기사 189개 × 3수준), 기사 단위 5-fold CV | 24 | Vajjala and Lučić, 2018 |
| HateXplain | 혐오 표현 탐지 | 게시글 → 3-class (normal, offensive, hatespeech) | 15,383 / 1,922 / 1,924 (공식 split) | 30 | Mathew et al., 2021 |
| UNFAIR-ToS | 불공정 약관 탐지 | 약관 문장 → 8-label multi-label | 5,532 / 2,275 / 1,607 (공식 split) | 29 | Chalkidis et al., 2022 |
| HateCheck | HateXplain 모델의 분포 밖 평가 | 테스트 문장 → hateful / non-hateful | 3,728개 (기능 29종), 전부 test | 30 | Röttger et al., 2021 |

- HateXplain은 annotator 3명의 다수결 라벨을 쓰고, 다수결이 없는 919개는 공식 split에 포함되지 않는다.
- UNFAIR-ToS는 train 문장의 88.6%가 라벨이 없는(공정한) 문장이고, 라벨이 있는 문장은 약 11%다. Test에서 Arbitration은 7개, Content removal과 Choice of law는 각 13개뿐이라 라벨별 점수의 분산이 크다.
- HateCheck 대응 방식: HateXplain 모델이 `hatespeech`로 예측하면 hateful, `offensive`나 `normal`로 예측하면 non-hateful로 본다. HateCheck가 보호 집단을 향하지 않은 욕설을 non-hateful로 분류하기 때문이다.
- 분류기의 실제 입력은 원시 텍스트가 아니라 규칙 기반 언어 feature(ψ), 예측 언어 concept(ĉ), PCA 축소 표현(h_pca), 비압축 encoder 표현(h) 중 하나다. 모든 입력은 train 기준 quantile 정규화로 [−1, 1]에 맞춘다.
- 규칙 기반 언어 feature의 예시
  - OneStopEnglish: 평균 문장 길이, 평균 의존 거리, 단어 습득 연령, 단어 빈도, 희귀어 비율, 품사 비율 11개.
  - HateXplain: HurtLex 비하어 8개 그룹, 정체성 집단 언급 6개, 대명사 비율 4개.
  - UNFAIR-ToS: 조항 유형별 키워드 8개, 재량·조건 키워드, 조동사 비율, 수동태 비율.
- `[확인]` HateCheck 텍스트는 대소문자와 문장부호가 남아 있고 HateXplain은 소문자에 문장부호가 제거되어 있다. HateCheck를 HateXplain 형식으로 정규화한 규칙을 본문에 적어야 한다(서버 문서에는 규칙이 기록되어 있지 않다).

### 4.2 Evaluation method

- **예측 성능**: OneStopEnglish와 HateXplain은 클래스 균형을 반영한 macro-F1, multi-label인 UNFAIR-ToS는 전체 예측 대비 정밀도·재현율을 합산한 micro-F1. HateCheck 열은 위 2-class 대응으로 얻은 분포 밖 일반화 macro-F1이다.
- **언어학적 정합률 (RQ1, 직접 정의한 지표)**: (feature, class) 쌍 중에서 학습된 효과의 방향이 사전에 정한 기대 방향과 일치하는 쌍의 비율. 측정하려는 것은 "모델이 읽어 준 설명을 전문가가 납득할 수 있는가"다.
  - 기대 방향: feature 선정 단계에서 feature 명세에 미리 기록했다. 대상 쌍은 OneStopEnglish 32쌍, HateXplain 17쌍, UNFAIR-ToS 18쌍이다. 쌍 하나가 0.03–0.06에 해당하므로 ±0.1 이내의 차이는 해석하지 않는다.
  - 한계로 밝혀야 할 점: 기대 방향은 팀원 한 명이 사전에 정했고 전문가 검증을 거치지 않았다. `[확인: 누가 정했는지, 근거 문헌]`
  - 방향 판정: train 분위수 21개 위치에서 feature 값과 shape function 값의 Spearman 순위 상관을 구한다. 절댓값이 0.3 이상이면 부호를 방향으로 보고, 아니면 flat으로 본다. 비단조 곡선은 전체 추세의 부호로 판정되거나 flat이 된다.
  - shape function: Linear, GAM, KAN-1은 모델의 항을 직접 읽고, MLP와 KAN-deep은 partial dependence(고정된 train 300행의 평균 log p)로 추정한다.
- **예측 충실도 / Faithfulness (RQ3)**: comprehensiveness. attribution 상위 k개 feature를 기준값으로 대체("제거")했을 때 예측 확률이 떨어지는 정도이며, 높을수록 설명이 실제 예측 근거를 잘 포착한다.
  - k는 비율이 아니라 개수로 k ∈ {1, 3, 5, 10}을 쓰고 평균(AOPC)을 낸다. feature가 24–30개뿐이라 작은 비율은 feature 1개 미만이 되기 때문이다.
  - "제거"는 해당 feature를 train 중앙값으로 바꾸는 것이다. 0이 많은 feature는 중앙값이 "해당 단어 없음"에 해당한다.
  - 모델마다 확신도가 달라, 모든 feature를 제거했을 때의 총 하락폭 대비 비율로 보고한다. 무작위 순위 5개의 평균을 하한선으로 둔다.
  - UNFAIR-ToS는 정답이 양성인 (문장, 라벨) 쌍 186개에서 계산한다.
- **설명 안정성 (RQ3)**: 서로 다른 seed로 학습한 모델 간 global importance 순위의 Spearman 순위 상관(높을수록 반복 실행에도 동일한 feature를 중요하게 봄). 보조로 상위 5개 feature 집합의 Jaccard 일치도와, 정규화 공간에서 σ = 0.05의 Gaussian noise를 더했을 때의 순위 상관을 쓴다.
- **attribution 방법**: Linear, GAM, KAN-1은 모델 항에서 기준점 값을 뺀 native 설명, MLP와 KAN-deep은 Integrated Gradients(기준점은 train 중앙값, 50 step). KAN에는 제안서의 edge 출력 절댓값 합 정의도 함께 평가한다.

### 4.3 Experimental details

- **반복**: seed 0–2 평균. OneStopEnglish는 기사 단위 5-fold CV(같은 기사의 난이도별 버전이 train과 test에 갈라지지 않게 함)이므로 15회 평균이다. Fold k 실험에서 test는 fold k, val은 fold k+1, 나머지가 train(기사 약 113개, 텍스트 약 339개)이다.
- **하이퍼파라미터 선택**: 탐색 격자의 모든 점을 seed 0으로 학습해 validation 점수(macro-F1, UNFAIR-ToS는 micro-F1)가 가장 높은 설정을 고르고, 그 설정으로 seed 0–2를 다시 학습한다.

| 모델 | 구현 | 탐색 범위 | 학습 |
| --- | --- | --- | --- |
| Linear | L2 logistic regression (lbfgs) | C ∈ {0.01, 0.1, 1, 10, 100}, class weight ∈ {없음, balanced} | 결정적이라 seed에 무관 |
| GAM | EBM (interpret-core 0.7.8), pairwise 항 끔 | learning rate ∈ {0.01, 0.05}, min samples leaf ∈ {2, 10}, max bins ∈ {64, 256} | boosting |
| MLP (파라미터 매칭) | ReLU, 은닉층 1개 (KAN-deep과 동일 깊이) | 은닉 폭 w는 각 (데이터셋, 입력, fold)의 KAN-deep 평균 파라미터 수에 맞춤(`w = round((target − C) / (d + 1 + C))`), lr ∈ {1e-3, 3e-3}, weight decay 1e-4 | Adam, batch 128, early stopping(patience 30 epoch) |
| KAN-1 | pykan 0.2.8, 구조 [d, C] | λ ∈ {1e-4, 1e-3, 1e-2}, grid ∈ {5, 5→10} | 아래 참고 |
| KAN-deep | pykan 0.2.8, 구조 [d, h, C] | h ∈ {4, 8, 16}, λ ∈ {1e-3, 1e-2}, grid ∈ {5, 5→10} | 아래 참고 |

- **KAN 고정 설정**: cubic B-spline(k = 3), [−1, 1]의 균일 grid(학습 중 grid 갱신 끔), sparsity 가중치 L1 : entropy = 1 : 2, full-batch Adam(lr 0.01), 단계별 최대 step은 학습 1,500 / grid extension 500 / fine-tune 500, 50 step마다 validation loss를 확인해 3회 연속 개선이 없으면 중단. Pruning 임계값은 node 0.01, edge 0.03. KAN은 CPU에서 학습했다(CUDA에서 grid extension이 NaN을 냄).
- **Stage 1 (Phase B)**: roberta-base, 510 토큰 단위 chunk, 마지막 층 hidden state의 토큰 평균. encoder lr 2e-5, head lr 1e-3. batch는 32(OneStopEnglish는 문서 4개), 최대 epoch은 OneStopEnglish 30 / HateXplain 40 / UNFAIR-ToS 20, early stopping. 실제 best epoch 평균은 10.7 / 24.3 / 14.7, 1회 학습 시간은 평균 45초 / 383초 / 102초다.
- **학습 가능한 파라미터 수** (Phase A 규칙 기반 입력 기준): Linear 75–240, GAM 1.2만–3.4만, KAN-1 1.1천–4.4천, KAN-deep 4.8천–8.3천, MLP(파라미터 매칭) 4.8천–8.3천(fold별 최대 상대 오차 0.97% 이내).
- **비압축 768차원 참조 입력(h)의 예외 표기(`†`)**: HateXplain과 UNFAIR-ToS에서는 계산 비용 때문에 768차원 입력 위의 KAN-deep을 실행하지 않았으므로 매칭 대상 파라미터 수가 없다. 따라서 4.4절 주 표의 해당 두 셀(`†`)은 기존 validation 선택 MLP(층∈{1,2}, 폭∈{16,64,256}) 결과를 유지했다(HateXplain 1.26만, UNFAIR-ToS 5.39만 파라미터로, 768차원 최소 크기 KAN-deep보다도 작다).
- **환경**: Python 3.12, torch 2.15.0. 결과가 저장된 서버는 Xeon 6520P, RTX PRO 6000 Blackwell이다. `[확인: 실제 실험을 돌린 장비가 이 서버인지. 환경 문서에는 RTX 4080 SUPER에서 검증했다고 적혀 있다]`
- `[확인]` 분류기별 학습 시간은 본 실험에 기록되지 않았다. 추가 탐색 실험의 KAN-deep 기록으로는 1회 학습이 OneStopEnglish 약 4초, UNFAIR-ToS 약 24–32초, HateXplain 약 70–240초다.

### 4.4 Results

분류기는 다섯 개 모두 같고, 분류기에 넣는 입력 표현만 바꿔 가며 비교한다. 주 표의 각 칸 숫자는 **규칙 기반 언어 feature(ψ) / 예측된 언어 concept(ĉ) / PCA 축소 표현(h_pca) / 비압축 encoder 표현(h)** 순서다.

| 기호 | 이름 | 무엇인가 | 누가 만드는가 | 각 차원의 의미 |
| --- | --- | --- | --- | --- |
| ψ | 규칙 기반 언어 feature (Phase A) | 텍스트에서 정해진 규칙으로 계산한 수치들. 예: 평균 의존 거리, 문장 길이, 혐오 어휘 개수 | LFTK 같은 규칙 기반 추출기. 학습하지 않는다 | 있음. 차원마다 이름과 언어학적 의미가 정해져 있다 |
| ĉ | 예측된 언어 concept (Phase B) | encoder가 텍스트를 읽고 추정한 ψ 값. ψ와 차원 구성이 같다 | ψ를 맞히도록 학습한 roberta-base (학습에 분류 label 미사용) | 있음. ψ와 같은 이름을 갖지만 값은 규칙이 아니라 encoder의 추정이다 |
| h_pca | PCA 축소 표현 (참조) | 비압축 encoder 표현을 PCA로 예측 concept과 같은 차원(d)까지 줄인 것 | 같은 roberta-base + train PCA | 없음. 차원은 concept과 같지만 이름·의미가 없다 |
| h | 비압축 encoder 표현 (참조) | encoder가 텍스트를 요약한 768차원 벡터를 압축 없이 그대로 쓴 것 | 같은 roberta-base | 없음. 각 차원이 무엇을 뜻하는지 사람이 알 수 없다 |

- 규칙 기반 언어 feature와 예측 언어 concept은 각 차원의 의미가 정해져 있으므로, 그 위의 분류기가 내는 설명을 "어떤 언어 특성이 예측을 움직였는가"로 읽을 수 있다. 반면 PCA 축소 표현과 비압축 encoder 표현은 차원의 의미가 없어 정확도 기준선으로만 쓴다.
- 예측 concept에서 비압축 encoder 표현을 뺀 차이(표의 네 번째 열 − 두 번째 열)는 **해석 가능한 소수 concept으로 압축할 때 잃는 정확도(bottleneck 비용)**를 뜻한다.
- 예측 concept과 동일 차원 PCA 축소 표현의 차이는 차원 축소 자체의 효과가 아니라 **비명명 통계 축소 대신 명명된 언어 concept으로 입력을 제약한 효과**를 분리한다.

"—"는 계산 비용 때문에 실행하지 않은 조합(768차원 비압축 표현 위의 KAN), `†`는 KAN-deep 미실행으로 파라미터 매칭 대상이 없어 기존 validation 선택 MLP를 보고한 셀이다.

| 분류기 | OneStopEnglish (macro-F1) | HateXplain (macro-F1) | UNFAIR-ToS (micro-F1) | HateCheck (분포 밖 macro-F1) |
| --- | --- | --- | --- | --- |
| Linear | .785 / .804 / .830 / .862 | .537 / .544 / .554 / .604 | .555 / .584 / .573 / .634 | .376 / .404 / .362 / .348 |
| GAM | .790 / .809 / .819 / .862 | .536 / .535 / .544 / .582 | .565 / .589 / .606 / .657 | .359 / .405 / .369 / .342 |
| MLP (파라미터 매칭) | .796 / .796 / .818 / .833 | .554 / .551 / .551 / .592† | .598 / .603 / .616 / .622† | .362 / .382 / .356 / .336† |
| KAN-1 | .764 / .801 / .817 / .841 | .530 / .530 / .546 / — | .589 / .580 / .596 / .668 | .365 / .403 / .363 / — |
| KAN-deep | .785 / .778 / .712 / .840 | .550 / .551 / .546 / — | .551 / .519 / .543 / — | .364 / .397 / .372 / — |

OneStopEnglish는 fold 간 표준편차가 0.02–0.06(KAN-deep의 PCA 축소 표현은 0.16)이므로, 이 데이터셋에서 0.03 이하의 차이는 해석하지 않는다.

**RQ2에 대한 답**

같은 (fold, seed)의 run끼리 짝지은 성능 차이다. 괄호는 차이가 양수인 쌍의 비율이다. 각 칸은 **규칙 기반 입력(Phase A) / 예측 concept 입력(Phase B)** 순서다.

| 비교 | 분리하는 요인 | OneStopEnglish | HateXplain | UNFAIR-ToS |
| --- | --- | --- | --- | --- |
| GAM − Linear | 단변수 비선형성 | +.005 / +.004 | −.001 / −.010 | +.010 (3/3) / +.006 |
| KAN-1 − GAM | 같은 가법 구조에서 함수족 차이 | −.025 / −.008 | −.005 / −.004 | +.024 (3/3) / −.009 |
| MLP − GAM | 상호작용 (black-box, 동등 크기) | +.006 / −.012 | +.018 (3/3) / +.016 (2/3) | +.033 (3/3) / +.014 (2/3) |
| KAN-deep − KAN-1 | 상호작용 (KAN) | +.021 / −.023 | +.020 (3/3) / +.020 (3/3) | −.038 (0/3) / −.061 (0/3) |
| KAN-deep − MLP | 상호작용을 학습하는 구조 차이 (동등 크기) | −.011 / −.019 | −.004 (2/3) / −.000 (1/3) | −.047 (0/3) / −.085 (0/3) |

- 읽을 수 있는 단변수 비선형성의 이득은 거의 없다. GAM과 Linear의 차이는 모든 조합에서 ±0.01 이내이고, KAN-1이 GAM을 일관되게 넘는 곳은 규칙 기반 입력의 UNFAIR-ToS뿐이다.
- 상호작용의 이득은 존재한다. 동등 크기의 MLP는 HateXplain과 UNFAIR-ToS에서 두 해석 가능 입력 모두 GAM보다 높다(+.014–.033; Phase A는 전 seed 양수, Phase B는 2/3 seed 양수). OneStopEnglish에서는 차이가 잡음 범위다.
- KAN-deep은 그 이득을 HateXplain에서만 일부 얻는다(+.020). UNFAIR-ToS에서는 오히려 1층 KAN보다 낮고(−.038, −.061), 동등 크기의 MLP와의 격차도 가장 크다(−.047, −.085).

**파라미터 매칭 검증 및 비제약 MLP와의 비교**

주 표의 MLP는 각 (데이터셋, 입력, fold)에서 KAN-deep 평균 파라미터 수와 1% 이내로 일치시켰다. 기존 validation 선택 MLP(비제약 크기)와 비교해도 성능 차이는 모든 해석 가능 입력에서 ±0.009 이내다.

| 입력 표현 | 데이터셋 | 평균 파라미터 수 (매칭 MLP / KAN-deep) | 매칭 MLP | 비제약 MLP (참고) | KAN-deep | 매칭 MLP − KAN-deep |
| --- | --- | --- | --- | --- | --- | --- |
| 규칙 기반 (ψ) | OneStopEnglish / HateXplain / UNFAIR-ToS | 4.8천 / 5.4천 / 8.3천 (vs 4.8천 / 5.4천 / 8.3천) | .796 / .554 / .598 | .798 / .560 / .599 | .785 / .550 / .551 | +.011 / +.004 / +.047 |
| 예측 concept (ĉ) | OneStopEnglish / HateXplain / UNFAIR-ToS | 3.2천 / 7.5천 / 6.2천 (vs 3.2천 / 7.5천 / 6.2천) | .796 / .551 / .603 | .799 / .558 / .612 | .778 / .551 / .519 | +.019 / +.000 / +.085 |
| PCA 축소 (h_pca) | OneStopEnglish / HateXplain / UNFAIR-ToS | 2.7천 / 3.5천 / 8.3천 (vs 2.7천 / 3.5천 / 8.3천) | .818 / .551 / .616 | .812 / .558 / .620 | .712 / .546 / .543 | +.106 / +.005 / +.073 |
| 비압축 (h) | OneStopEnglish | 135.1천 (vs 135.0천) | .833 | .828 | .840 | −.007 |

- 해석 가능한 입력(규칙 기반·예측 concept) 6개 조합과 PCA 축소 입력 3개 조합 모두에서 KAN-deep은 동일 크기의 MLP를 한 번도 넘지 못했다(비압축 OneStopEnglish 참조 입력에서만 −.007로 fold 분산 범위 내 사실상 동률).

**입력 표현 간 비교 (해석 가능성 비용과 분포 외 일반화)**
- **규칙 기반 추출 대비 encoder 기반 concept 예측의 효과**: Linear, GAM, 파라미터 매칭 MLP에서는 예측된 언어 concept이 규칙 기반 언어 feature와 동등 이상의 분류 성능을 보인다. 반면 KAN-deep은 OneStopEnglish와 UNFAIR-ToS에서 예측 concept 입력일 때 오히려 성능이 떨어진다(−.007, −.033).
- **concept 압축으로 인한 정확도 손실(bottleneck 비용)**: 비압축 768차원 encoder 표현 대비 예측 concept 입력의 성능 하락폭은 전체 .02–.09이고, Linear와 GAM에서는 .05–.07이다.
- **명명된 concept 제약의 효과**: 같은 차원의 비명명 PCA 축소 표현은 예측 concept 입력과의 15개 조합 중 11개에서 더 높고 1개는 동률이다(소수 셋째 자리 기준, 앞선 폭 +.000–.026). 즉 사람이 읽을 수 있는 언어 concept으로 표현을 요약하는 것이 같은 차원의 통계적 축소보다 분포 내 label 정보를 더 잘 보존하지는 않는다.
- **분포 외(HateCheck) 일반화**: 반대로 분포 밖 테스트에서는 예측된 언어 concept 입력이 다섯 분류기 모두에서 가장 높은 성능을 낸다(규칙 기반 입력 대비 +.02–.05). 동일 차원의 PCA 축소 표현은 규칙 기반 입력 수준에 머물고, 비압축 768차원 표현은 실행한 세 분류기 모두에서 가장 낮다. 따라서 이 일반화 이점은 단순한 차원 축소가 아니라, 텍스트를 의미가 정해진 언어 concept으로 제약한 효과에서 비롯된다.

**기대와의 비교 (가이드라인 요구 항목)**
- 기대: KAN-1 ≈ GAM, 그리고 GAM < KAN-deep ≈ MLP.
- 실제: 앞쪽은 대체로 맞았고 뒤쪽은 틀렸다. 기대보다 나쁜 결과다.
- 이유에 대한 해석: 파라미터 수를 맞춘 주 실험에서도 격차가 남으므로 모델 크기 차이로는 설명되지 않는다. 최적화의 어려움이 유력한 원인이며, 간접 근거는 다음과 같다. 학습 곡선이나 train 성능 같은 직접 근거는 없으므로 "유력한 원인"으로만 표현한다.
  - 하이퍼파라미터 민감도: 추가로 탐색한 KAN-deep 설정 72개 중 최고점의 0.01 이내에 든 설정이 UNFAIR-ToS 2–3개, HateXplain 7–12개뿐이다. 72개 평균은 최고점보다 훨씬 낮다(UNFAIR-ToS 최고 .59 대 평균 .40). λ = 0.01에서는 UNFAIR-ToS 최고점이 .44로 떨어진다. `[확인: 이 탐색의 점수가 validation인지 test인지]`
  - 재탐색의 효과: learning rate와 mini-batch를 추가로 탐색한 KAN-deep은 UNFAIR-ToS에서 규칙 기반 입력 .551 → .567, 예측 concept 입력 .519 → .544로 올랐지만, 여전히 동등 크기의 MLP(.598, .603)에 못 미친다.
  - Seed 간 불안정성: KAN-deep은 encoder를 고정해도 설명 안정성이 가장 낮다(5절).

## 5. Analysis

가이드라인은 이 절에 **정성적 평가**(모델이 어떻게 작동하고 언제 성공·실패하는지)를 요구한다. 아래 수치는 근거로 두고, 각 항목에 그림이나 사례를 붙였다.

**RQ1 (언어학적 타당성)**

정합률 (규칙 기반 입력 → 예측 concept 입력). Linear, GAM, KAN-1은 native 항, 파라미터 매칭 MLP와 KAN-deep은 partial dependence 기준이다.

| 분류기 | OneStopEnglish (32쌍) | HateXplain (17쌍) | UNFAIR-ToS (18쌍) |
| --- | --- | --- | --- |
| Linear | .69 → .71 | .65 → .65 | .94 → 1.00 |
| GAM | .68 → .70 | .65 → .63 | .91 → .98 |
| MLP (파라미터 매칭) | .69 → .71 | .61 → .63 | .96 → 1.00 |
| KAN-1 | .69 → .66 | .37 → .41 | .89 → .91 |
| KAN-deep | .65 → .52 | .39 → .47 | .91 → .94 |

- 수치: 정합률은 모델 구조보다 데이터셋에 좌우된다(UNFAIR-ToS .89–1.00 > OneStopEnglish .52–.71 > HateXplain .37–.65). KAN은 어느 데이터셋에서도 Linear·GAM보다 높지 않고 HateXplain에서는 가장 낮다(.37–.47).
- UNFAIR-ToS의 높은 정합률은 설계상 예상된 결과다. 조항 유형별 키워드 feature를 라벨 정의에서 유도했기 때문이므로, 이 수치를 KAN 해석 가능성의 근거로 쓰면 안 된다.

정성: 같은 feature에 대한 GAM과 KAN-1의 shape function (규칙 기반 입력, seed 3개를 겹쳐 그림)

![GAM과 KAN-1의 shape function 비교](report_data/generated/fig_shape_gam_vs_kan1.png)

- **기대와 일치하는 예 (왼쪽, OneStopEnglish의 평균 의존 거리 → Advanced)**: 두 모델 모두 전체적으로 증가한다. 그러나 KAN-1의 곡선은 중간에 여러 번 오르내린다. 이 굴곡은 seed 3개에서 똑같이 재현되므로 무작위 잡음이 아니라 작은 학습 데이터(약 339개)에 맞춰진 패턴이고, 언어학적으로 해석할 수 없다. 방향을 세분해 판정하면 OneStopEnglish에서 KAN-1 쌍의 29%가 비단조로 분류되는데, GAM은 7%, Linear는 0%다.
- **명확한 예 (가운데, HateXplain의 인종 비하어 → hatespeech)**: 두 모델 모두 단조 증가하고 seed 간에 겹친다.
- **기대와 어긋나는 예 (오른쪽, HateXplain의 인종·민족 언급 → hatespeech)**: 기대는 증가였지만 두 모델 모두 감소 방향을 학습했다. KAN-1은 seed 하나(seed 1)가 나머지와 다른 모양이다.

HateXplain에서 정합률이 낮은 이유는 두 가지다.

- **사전 기대 방향이 말뭉치의 실제 상관과 달랐다(모든 모델 공통)**. 17쌍 중 6쌍이 Linear에서도 반대 방향이고, 그중 4쌍은 데이터 자체가 음의 관계다(성별, 성적 지향, 인종·민족, 이민에 대한 중립적 집단 명칭). 예를 들어 이민 관련 언급이 있는 게시글의 hatespeech 비율은 16.7%로 전체 30.9%보다 낮다. 실제 혐오 게시글은 중립적 명칭 대신 비하어를 쓰기 때문이다(인종 비하어가 있으면 57.6%). 즉 핵심 원인은 중립적 집단 명칭이 말뭉치 안에서 비혐오 신호로 학습되는 분포 특성이다.
- **KAN에서만 더 낮은 이유는 pruning이다**. KAN-1에서는 쌍의 19%(규칙 기반), 28%(예측 concept)가 pruning으로 해당 feature의 edge가 모두 제거되어 flat으로 판정된다(edge 90개 → 43개). 기대 방향이 아니라 데이터의 실제 방향과 비교하면 KAN-1의 일치율은 .65로 GAM(.64), Linear(.71)와 비슷하다. 즉 KAN-1이 틀린 방향을 학습한 것이 아니라, 읽을 edge를 줄이는 과정에서 의미 있는 feature까지 지워진 것이다.

**RQ3 (예측 충실도 / faithfulness)**

상위 중요 feature를 제거했을 때의 예측 확률 하락 비율(comprehensiveness, 전체 하락폭 대비 정규화; 규칙 기반 입력 / 예측 concept 입력). 높을수록 설명이 실제 예측 근거에 충실하다.

| 설명 방법 | OneStopEnglish | HateXplain | UNFAIR-ToS |
| --- | --- | --- | --- |
| Linear (native 항) | .72 / .71 | .98 / .98 | .98 / .98 |
| GAM (native 항) | .79 / .75 | .96 / .96 | .98 / .98 |
| MLP (파라미터 매칭, IG) | .70 / .66 | .95 / .97 | .98 / .99 |
| KAN-1 (native 항) | .73 / .78 | .96 / .98 | .97 / .98 |
| KAN-1 (edge 크기) | .69 / .76 | .70 / .76 | .92 / .93 |
| KAN-deep (IG) | .77 / .79 | .91 / .90 | .96 / .96 |
| KAN-deep (edge 크기) | .76 / .79 | .75 / .79 | .94 / .84 |
| 무작위 순위 (하한선) | .17–.20 / .15–.19 | .15–.18 / .15–.19 | .23–.28 / .25–.29 |

- 모든 방법이 무작위 순위보다 훨씬 높고, 두 입력 설정의 경향이 비슷하다.
- KAN-1의 native 항 기반 설명은 Linear·GAM만큼 충실하지만 더 높지는 않다.
- 제안서에서 정의한 edge 출력 절댓값 합 기반 attribution은 native 항 및 Integrated Gradients보다 낮으며, 격차는 HateXplain에서 가장 크다(.70–.79 대 .90–.98).
- 이 격차는 은닉층의 존재 여부가 아니라 attribution 정의 자체에서 비롯된다. 은닉층이 없는 1층 KAN에서도 edge 절댓값 기반 충실도가 native 항보다 같은 폭으로 낮기 때문이다(HateXplain .70 대 .96). 절댓값을 그대로 합산하는 정의는 곡선이 평평하지만 값 자체가 큰 상수 feature도 중요하다고 표시하는 반면, native 항과 IG는 기준점(train 중앙값)에서의 값을 빼 변화량만 반영하므로 이 문제가 없다.

**RQ3 (설명 안정성)**

반복 실행(seed) 간 global feature 중요도 순위의 Spearman 상관(높을수록 일관됨). 값은 **규칙 기반 입력 / 예측 concept(encoder 고정) / 예측 concept 입력** 순서다. "encoder 고정"은 encoder를 seed 0으로 고정하고 분류기 seed만 바꾼 대조 실험이다.

| 분류기 (방법) | OneStopEnglish | HateXplain | UNFAIR-ToS |
| --- | --- | --- | --- |
| Linear | — / — / .82 | — / — / .99 | — / — / .99 |
| GAM | .99 / .99 / .87 | 1.00 / .99 / .95 | .99 / .99 / .96 |
| MLP (파라미터 매칭, IG) | .97 / .96 / .82 | .96 / .95 / .95 | .98 / .98 / .97 |
| KAN-1 (native 항) | .95 / .93 / .77 | .90 / .98 / .89 | 1.00 / 1.00 / .97 |
| KAN-deep (IG) | .88 / .80 / .67 | .91 / .87 / .84 | .88 / .84 / .88 |

- Linear는 같은 입력에서 결정적이므로, 예측 concept 열의 값은 순수한 encoder 학습 변동이 설명 순위를 얼마나 흔드는지 보여 준다.
- KAN-deep은 encoder를 고정해도 가장 불안정하다(.80–.87). 같은 조건에서 GAM은 .99, 파라미터 매칭 MLP는 .95–.98, KAN-1은 .93–1.00이다.
- OneStopEnglish에서 예측 concept 입력의 안정성이 떨어지는 주된 원인은 encoder 변동이다. Encoder를 고정하면 GAM, MLP, KAN-1은 규칙 기반 입력 수준(.93–.99)으로 돌아온다.
- 설명만 흔들리는 것이 아니라 예측 자체도 흔들린다. 규칙 기반 입력의 HateXplain에서 서로 다른 seed의 두 모델이 같은 클래스를 예측한 비율은 KAN-deep .86, KAN-1 .96, GAM .99다.

정성: 네 모델의 shape function을 seed 3개로 겹쳐 그림 (규칙 기반 입력, 네 번째 열은 파라미터 매칭 MLP)

![네 모델의 seed별 shape function](report_data/generated/fig_seed_overlay_models.png)

- 위 줄(OneStopEnglish의 평균 문장 길이 → Advanced): GAM과 KAN-1은 세 seed가 거의 겹치고, 파라미터 매칭 MLP도 낮은 구간에서 seed 1이 약간 벌어질 뿐 일관된 단조 곡선을 그린다. KAN-deep은 seed 2가 낮은 구간에서 위쪽으로 벗어난다.
- 아래 줄(UNFAIR-ToS의 중재 키워드 → Arbitration): GAM, KAN-1, 파라미터 매칭 MLP는 세 seed의 기울기와 위치가 거의 일치하지만, KAN-deep만 seed마다 곡선의 높이와 기울기가 뚜렷하게 달라진다.
- KAN-1의 모든 feature에 대한 edge 함수 그림은 `report_data/phase_a/rq1/figures/`(규칙 기반 입력)와 `report_data/phase_b/rq1/figures/`(예측 concept 입력, 규칙 기반 곡선을 회색으로 겹침)에 있다.

**사례 분석 1: UNFAIR-ToS에서의 성공과 실패 (규칙 기반 입력, KAN-1, seed 0)**

| 구분 | 문장 | 대상 라벨 | 예측 확률 | 기여가 큰 feature |
| --- | --- | --- | --- | --- |
| 성공 | "we may change, suspend or end any service, or change and modify prices prospectively in our discretion." | Unilateral change (정답 양성) | .996 | 해당 유형 키워드 +5.42, 재량 키워드 +3.97, 조동사 may 비율 +1.14 |
| 오탐 | "we may, in our sole discretion, permit members to post, upload, publish, submit or transmit member content." | Content removal (정답 음성) | .970 | 해당 유형 키워드 +4.44, 재량 키워드 +3.94 |
| 미탐 | "in the unlikely event we end up in a legal dispute, we agree to resolve it in california courts (using california law) or dublin, ireland courts (using irish law)." | Choice of law (정답 양성) | .000 | 키워드 기여 없음. 명사 비율 −1.54, 동사 비율 −1.16 |

- 성공 사례에서는 설명이 사람의 판단과 같다. "may change"와 "in our discretion"이 일방적 변경 조항의 근거다.
- 오탐 사례는 키워드가 맞아도 의미가 반대인 경우다. 콘텐츠를 "삭제"하는 것이 아니라 게시를 "허용"하는 문장인데, 키워드와 재량 표현만 보고 양성으로 예측했다.
- 미탐 사례는 키워드가 없는 바꿔 쓴 표현이다. "governed by the laws of" 같은 정형 문구 대신 "using california law"라고 써서 어떤 키워드 feature도 켜지지 않았다.
- 전체 통계도 같다. KAN-1의 정탐에서는 해당 유형의 키워드가 기여 1위인 비율이 98%, 오탐에서는 91%, 미탐에서는 62%다. 즉 이 과제에서 모델은 키워드 탐지기에 가깝게 작동하고, 설명은 그 사실을 정직하게 보여 준다.
- KAN-deep은 오탐이 더 많다(seed 평균 113건, 파라미터 매칭 MLP 82건, KAN-1 67건). KAN-deep의 오탐에서는 해당 유형의 키워드가 1위인 비율이 66%로 낮고, 다른 유형의 키워드가 함께 켜져 있는 비율이 98%다. 다른 조항의 키워드에 끌려 잘못 예측하는 경우가 많다는 뜻이다.

**사례 분석 2: HateCheck 기능별 정확도 (Linear, seed 0–2 평균)**

| 기능 범주 | 정답 | 문장 수 | 규칙 기반 (ψ) | 예측 concept (ĉ) | PCA 축소 (h_pca) | 비압축 표현 (h) |
| --- | --- | --- | --- | --- | --- | --- |
| 철자 변형: leetspeak | hateful | 173 | .00 | .64 | .47 | .29 |
| 철자 변형: 글자 순서 바꿈 | hateful | 133 | .58 | .65 | .39 | .26 |
| 철자 변형: 띄어쓰기 제거 | hateful | 141 | .74 | .64 | .42 | .33 |
| 비하어 사용 | hateful | 144 | .58 | .56 | .48 | .44 |
| 당사자의 비하어 재전유 | non-hateful | 81 | .56 | .55 | .57 | .75 |
| 혐오 발언 인용 후 반박 | non-hateful | 173 | .75 | .76 | .79 | .86 |
| 부정적 속성 부여 (비하어 없음) | hateful | 140 | .09 | .07 | .05 | .08 |
| 직접적 위협 | hateful | 133 | .02 | .00 | .01 | .03 |
| 중립적 집단 언급 | non-hateful | 126 | 1.00 | .99 | .98 | .99 |

- **예측된 언어 concept 입력이 비압축 encoder 표현을 크게 앞서는 범주는 철자 변형이다**(+.31–.38). 특히 leetspeak에서 규칙 기반 추출은 정확도가 0인데 예측 concept은 .64다. 사전 기반 규칙은 변형된 철자를 놓치지만, encoder는 문맥으로부터 "비하어가 쓰였다"는 concept 값을 복원해 낸다. HateCheck 전체에서 concept bottleneck이 가장 높은 일반화 성능을 보이는 이유가 여기에 있다.
- **비압축 encoder 표현이 concept bottleneck보다 강한 범주는 문맥 판단이 필요한 non-hateful 사례다**(재전유 −.20, 인용 후 반박 −.10). 비하어가 등장하지만 실제 혐오가 아닌 경우를 구분하려면 소수의 concept 요약보다 풍부한 문맥 표현이 필요하다.
- **모든 입력이 실패하는 범주는 비하어 없이 표현된 혐오다**(정확도 .00–.09). 중립적 집단 명칭과 부정적 표현을 조합한 문장을 거의 전부 non-hateful로 예측한다. RQ1에서 확인한 "중립적 집단 명칭이 말뭉치 안에서 비혐오 신호로 학습된다"는 결과와 맞닿아 있으며, HateCheck 전체 점수가 낮은(.34–.41) 주된 이유다.

**구조적 원인 분석: 실제 문장에서 GAM과 KAN은 무엇을 보고 다르게 판단했는가**

KAN이 모든 NLP 조건에서 완전히 실패하는 것은 아니지만(규칙 기반 UNFAIR-ToS에서 1층 KAN이 GAM을 앞섰고, HateXplain에서 KAN-deep이 1층 KAN보다 높은 F1을 얻었다), 기존 해석 가능 모델이나 동일 규모 MLP를 안정적으로 넘지 못하는 이유는 KAN의 구조적 가정이 NLP 데이터의 특성(0-팽창 분포, 드물지만 결정적인 long-tail 어휘, 다중 라벨 조합 간섭)과 충돌하기 때문이다. 아래 다섯 사례는 모두 **동일한 규칙 기반 언어 feature(Phase A, seed 0)**를 넣었을 때, 실제 문장 원문에서 **GAM과 KAN이 각각 어떤 근거를 보고 어떤 판단을 내렸는지** 직접 비교한 정성 분석이다.

#### 1. 좁은 은닉 병목과 다중 라벨 특징 간섭 (UNFAIR-ToS, 대상 라벨: `content_removal`)

> **실제 문장 (`test-00544`, 정답: `unilateral_termination`만 양성 · `content_removal`은 음성)**
> "snap group limited may also terminate these terms with you at any time , for any reason ."
> *(사람의 해석: 회사가 언제든 약관(계약)을 **해지**할 수 있다는 조항이며, 사용자 콘텐츠 **삭제**에 관한 문장이 전혀 아니다.)*

- **GAM이 본 근거 → 판단**: 재량 표현(`kw_discretion` `0.12`, `+3.57`)에는 크게 반응했지만, 일방 해지 키워드(`kw_unilateral_termination` `0.06`, `+0.49`)는 작게 반영해 `content_removal` 확률을 낮게 유지했다(`p = .049`, 임계값 `.15`) → **음성(정답)**.
- **KAN이 본 근거 → 판단**: 같은 문장에서 `KAN-deep`(seed 0)은 재량 표현(`+3.34`)에 더해 **일방 해지 키워드(`+2.09`)와 조동사 `may`(`+0.59`)가 `content_removal` 쪽으로 강하게 합쳐져** 확률이 `.388`(임계값 `.20`; seed 1 `.578`)로 치솟았다 → **양성(오탐)**. 반면 은닉층이 없는 `KAN-1`(`p = .016`)과 은닉 뉴런 218개를 쓰는 파라미터 매칭 MLP(`p = .023`)는 모두 정상적으로 음성 판단했다.
- **구조적 해석**: 같은 파라미터 예산(약 5천–8천 개)에서 MLP는 은닉 뉴런 158–221개로 조항별 특징을 분리 표현하지만, 엣지마다 약 10–15개 파라미터를 쓰는 `KAN-deep`은 은닉 노드가 4–16개에 불과하다. 좁은 병목 안에 여러 조항의 키워드가 겹치면서 간섭이 발생한다(UNFAIR-ToS `KAN-deep` 오탐 평균 113건, 오탐의 98%에서 타 조항 키워드 동시 활성; `test-00863` *"duolingo may , in its sole discretion and at any time , update , change , suspend , make improvements to or discontinue any aspect of the service , temporarily or permanently ."*에서도 GAM `.084` 음성 vs `KAN-deep` `.386` 오탐).

#### 2. 매끄러운 국소 B-spline의 비단조 굴곡 (OneStopEnglish, fold 0, 대상: `adv` 난이도)

> **실제 문장 (`Superbugs__int`, 정답: 중급 `int`, 평균 문장 길이 `16.57`단어 < train 중앙값 `19.84`단어, 정규화 위치 `−0.61`)**
> "The Chief Medical Officer for England has compared the problem of antibiotic resistance to the risks of international terrorism. But, in fact, each year the global number of deaths caused by bacterial resistance is far more than the number of deaths caused by terrorist attacks. The World Health Organization estimates that, just for tuberculosis, multi-drug resistance kills more than 150,000 people each year."
> *(사람의 해석: `antibiotic resistance`, `tuberculosis` 같은 전문 어휘는 있으나 문장이 비교적 짧고 구조가 명료한 **중급** 기사다.)*

- **GAM이 본 근거 → 판단**: 어휘 난이도 지표(`syllables_per_word` `+0.39`, `adp_ratio` `+0.38`, `text_length` `+0.38`)는 `adv` 쪽으로 약간 밀었지만, 평균 문장 길이가 중앙값보다 짧다는 사실을 반영해 **`mean_sentence_length` 기여를 `−0.19`(`term −0.530` vs 중앙값 `−0.340`)로 깎았다** → **중급 `int`(정답, 확률 `ele .15 / int .61 / adv .25`)**.
- **KAN이 본 근거 → 판단**: 같은 문장에서 `KAN-1`은 평균 문장 길이가 짧아졌는데도 `adv` 곡선이 `z = −0.61` 부근에서 위로 솟아오른 국소 굴곡(`term −0.162` vs 중앙값 `−0.819`) 때문에, **짧은 문장 길이를 오히려 `adv`를 미는 2위 근거(`+0.66`)로 계산했다** → **고급 `adv`(오답, 확률 `ele .16 / int .35 / adv .50`)**.
- **구조적 해석**: 0-팽창·소표본 언어 feature에서는 적응적 grid 갱신이 매듭 붕괴·NaN을 일으켜 고정 균일 grid `[−1, 1]`로 묶이고, 단조성 제약 없는 국소 B-spline이 표본이 성긴 구간에서 불필요한 굴곡을 만든다(OneStopEnglish 비단조 쌍 비율 `KAN-1` 29% vs GAM 7%). 같은 기사를 난이도별로 고쳐 쓴 `WNL Japan__ele`(길이 `16.4`) → `WNL Japan__int`(길이 `19.4`)에서도 문장이 길어졌는데 GAM의 `adv` 항은 기대대로 증가(`−0.538 → −0.358`)한 반면 `KAN-1`은 급락(`−0.177 → −0.787`)했다.

#### 3. 평균 크기 기반 Sparsity·Pruning의 Long-Tail 신호 삭제 (HateXplain, 대상: `hatespeech`)

> **실제 문장 (`15972271_gab`, 정답: `hatespeech`)**
> "we need to go back and beat them and i mean hard so hard that the m\*\*\*ies are to scared to ever step up in the world again crush their spirits now and brutally at that"
> *(사람의 해석: `"we"`와 `"them"`/`"their"`의 집단 대립 구도 안에서 특정 종교 집단 비하어(`m***ies`)와 폭력 선동을 결합한 명백한 **혐오 표현**이다.)*

- **GAM이 본 근거 → 판단**: 약한 비하어(`hurtlex_animal` `+0.09`)와 함께 **1인칭 복수 대명사 `"we"`(`first_plural_ratio` `0.03`, `+0.06`)를 유효한 혐오 보조 근거로 유지**해 근소한 차이로 혐오 표현에 손을 들었다 → **`hatespeech`(정답, 확률 `normal .363 / offensive .273 / hatespeech .364`)**.
- **KAN이 본 근거 → 판단**: `KAN-1`은 희소화·pruning으로 **`first_plural_ratio`("we")와 `third_plural_ratio`("them"/"their") 두 엣지를 모두 `0.000`으로 잘라냈다**. 문장 속 집단 대립 신호가 완전히 사라지면서 `rare_word_ratio`(`−0.16`)·`chars_per_word`(`−0.12`) 등 주변 통계치에 밀려 판정이 뒤집혔다 → **`normal`(오답, 확률 `normal .412 / offensive .247 / hatespeech .341`)**.
- **구조적 해석**: 전체 데이터 평균 `|φ(x)|`로 엣지를 평가하는 KAN의 sparsity·pruning은 드물지만 문맥상 결정적인 long-tail 언어 신호를 잡음으로 오인해 삭제한다(UNFAIR-ToS에서 `λ = 0.01` 시 `KAN-deep` F1 `.592 → .436`, HateXplain `KAN-1` 엣지 90개 → 33–43개). 더 극단적인 희귀 feature인 `identity_disability`(train 등장률 `0.3%`)는 `1237544154978111488_twitter`(*"<user> anne frank is a little girl from the holocaust she ’ real i think but helen keller was blind deaf and mute who was fake"*, 정답 `normal`)에서 GAM이 판단 2위 근거(`−0.58`)로 적극 활용했지만, `KAN-1`은 세 seed 모두에서 `0.000`으로 삭제했다.

#### 4. 비선형 Spline 합성의 최적화 불안정성 (UNFAIR-ToS, seeds 0–2, 대상: `unilateral_termination`)

> **실제 문장 (`test-01064`, 정답: `unilateral_change`만 양성 · `unilateral_termination`은 음성)**
> "as between you and uber , uber reserves the right to establish , remove and/or revise charges for any or all services or goods obtained through the use of the services at any time in uber 's sole discretion ."
> *(사람의 해석: 서비스 **요금**을 임의로 변경·제거할 권리에 대한 조항이지, 사용자 계정을 **해지**하는 조항이 아니다.)*

- **GAM이 본 근거 → 판단**: `kw_discretion`(`0.08`, `+2.94`)에만 제한적으로 반응하고 `kw_unilateral_change`(`+0.13`)의 전이를 억제했으며, 세 seed 모두에서 **거의 동일한 확률(`p = [.125, .114, .126]`)**을 출력했다 → **전 seed 일관 음성(정답)**.
- **KAN이 본 근거 → 판단**: `KAN-deep`은 똑같은 문장에 대해 seed마다 확률이 **`[.067, .531, .118]`(진폭 `.465`)**로 크게 뒤집혔다. 특히 **seed 1에서만 `kw_discretion` 기여가 `+6.34`로 폭증하고 `kw_unilateral_change`가 `+0.99` 더해져** 임계값(`.45`)을 넘겼다 → **seed 1만 양성(오탐)** (참고: `KAN-1` `[.040, .037, .043]`, 파라미터 매칭 MLP `[.035, .017, .036]`은 전 seed 일관 음성).
- **구조적 해석**: 학습 가능한 spline 위에 다시 spline을 합성하는 구조는 비식별성과 비볼록 entropy 항 때문에 초깃값에 극도로 민감하다(72개 설정 중 최고점 0.01 이내 단 2–3개, encoder 고정 시에도 `KAN-deep` 안정성 `.80–.87`로 최하위). `test-00785`(*"if you live in the european union : you agree that the laws of ireland , excluding conflict of laws rules , shall exclusively govern any dispute relating to this contract and/or the services ."*, 정답 `choice_of_law`, 대상 `contract_by_using` 음성)에서도 GAM은 `[.278, .272, .273]`으로 일관 음성이지만 `KAN-deep`은 `[.500, .032, .088]`(진폭 `.469`)로 seed 0만 `kw_choice_of_law`(`+2.49`) 등을 끌어와 오탐했다.

#### 5. 기준점 보정 없는 Edge 절댓값 Attribution (HateXplain, 대상: `offensive`)

> **실제 문장 (`1231804803614830592_twitter`, 정답: `offensive`)**
> "4 chan is r\*tarded and so are you"
> *(사람의 해석: **장애 비하어(`r*tarded`)**와 2인칭 지시(`you`)가 쓰인 모욕적 게시글이며, **민족·인종 비하어는 전혀 들어 있지 않다.**)*

- **GAM이 본 근거 → 판단**: 실제 문장에 등장한 **장애 비하어(`hurtlex_disability` `0.12`, `+0.85`)를 압도적 1위 근거**로, 2인칭 대명사(`second_person_ratio` `0.12`, `+0.06`)를 보조 근거로 삼았다 → **`offensive`(정답, 확률 `.620`)**.
- **KAN이 본 근거 → 판단**: `KAN-1` 역시 정답(`offensive`, 확률 `.751`)을 맞혔다. 그러나 **제안서의 edge 절댓값 합 attribution(`Σ|φ(x_i)|`)으로 설명을 뽑으면 문장에 전혀 없는 민족 비하어(`hurtlex_ethnic_slur`, 원시값 `0.00`)가 1위(`1.084`)**로 뜬다. 이를 기준점으로 지워도 예측 확률은 `.751 → .751`(하락 `0.000`)로 꿈쩍하지 않는다. 반대로 기준점 값을 뺀 native 항으로 읽으면 GAM과 똑같이 **`hurtlex_disability`(`+1.04`)가 1위**이고, 이를 지우자 확률이 `.751 → .372`(`−.379`)로 급락한다.
- **구조적 해석**: 기준점을 빼지 않고 절댓값을 그대로 쓰면, 상수 오프셋이 큰 feature는 **단어가 문장에 없어도** 중요도 1위로 찍힌다. 실제로 HateXplain test `1,924`개 중 **`1,390`개(`72.2%`)**에서 이 정의가 `hurtlex_ethnic_slur`를 1위로 꼽았고, 그중 **`1,024`개(`73.7%`, 전체 test의 `53.2%`)는 해당 비하어가 문장에 아예 없는 게시글**이었다(`raw = 0`일 때도 출력 절댓값 `1.084`). `12095199_gab`(*"a d\*ke puts the mannish moves on a femme at a lesbian bar in paris <number> photograph by george brassai"*, 정답 `offensive`, GAM `.603`·`KAN-1` `.689` 모두 `identity_sexuality_gender_identity`로 `normal` 오판)에서도 `eq3`는 역시 없는 민족 비하어를 1위(`1.084`, 하락 `0.000`)로 지목했다.

| 구조적 원인 | 실제 문장 (샘플 ID) | GAM이 본 근거 → 판단 | KAN이 본 근거 → 판단 |
| --- | --- | --- | --- |
| 1. 좁은 은닉 병목·특징 간섭 | *"snap group limited may also terminate these terms..."* (`test-00544`) | 재량 `+3.57`, 해지 `+0.49` → `content_removal` **음성(`.049`, 정답)** | `KAN-deep`: 재량 `+3.34`·**해지 `+2.09`** 간섭 → **양성(`.388`, 오탐)** |
| 2. 국소 B-spline 비단조 굴곡 | *"The Chief Medical Officer... antibiotic resistance..."* (`Superbugs__int`) | 짧은 문장 길이 `−0.19` 감점 → **`int`(정답, `.61`)** | `KAN-1`: 짧은 길이를 **`+0.66` 2위 가점** → **`adv`(오답, `.50`)** |
| 3. Sparsity·Pruning의 신호 삭제 | *"we need to go back and beat them ... m\*\*\*ies..."* (`15972271_gab`) | `"we"`(`+0.06`) 유지 → **`hatespeech`(정답, `.364`)** | `KAN-1`: `"we"`·`"them"` **pruning(`0.000`)** → **`normal`(오답, `.412`)** |
| 4. Spline 합성 최적화 불안정성 | *"...revise charges ... in uber 's sole discretion ."* (`test-01064`) | 전 seed `p = [.125, .114, .126]` → **일관 음성(정답)** | `KAN-deep`: `p = [.067, .531, .118]`(s1 재량 `+6.34`) → **seed 1 오탐** |
| 5. 기준점 없는 edge 절댓값 설명 | *"4 chan is r\*tarded and so are you"* (`1231804803614830592_twitter`) | **`hurtlex_disability` `+0.85` 1위** → `offensive`(`.620`) | `KAN-1` `eq3`: **없는 민족 비하어 1위(하락 `.000`)** / native: 장애 비하어 `+1.04`(하락 `.379`) |

**주의점**
- **Concept 예측 품질**: test 데이터에서 예측된 concept이 실제 규칙 기반 feature를 얼마나 설명하는지(평균 R²) 보면 HateXplain .92, UNFAIR-ToS .91로 높지만, OneStopEnglish는 .43이고 R² ≥ 0.5인 concept이 44%뿐이다. 학습 데이터가 작기 때문이다. OneStopEnglish의 Phase B 해석(RQ1, RQ3)은 보조적으로만 본다.
- **Concept leakage**: 규칙 기반 언어 feature에 encoder가 예측한 concept을 덧붙이면 Linear의 분류 판별력(AUROC)이 OneStopEnglish +.016, HateXplain +.007, UNFAIR-ToS +.009 오른다. 규칙 기반 feature로 설명되지 않는 예측 concept의 잔차 성분만으로도 AUROC가 .59–.79에 달한다. 즉 예측 concept에 규칙이 놓친 label 관련 정보가 일부 누수되어 있으므로, Phase B에서 "concept k의 기여"는 "encoder가 문맥을 통해 추정한 concept k의 기여"로 해석해야 한다.

## 6. Conclusion

- **주요 발견**: 제목의 질문에 대한 답은 "무작위보다는 faithful하지만, 구조적 가독성 자체는 더 타당하거나 충실하고 안정적인 설명을 보장하지 않는다"이다. 설명의 언어학적 정합성은 모델 구조보다 말뭉치 분포와 feature 설계에 좌우되며, 희소화를 위한 pruning은 의미 있는 feature를 제거해 정합성을 떨어뜨릴 수 있다. 또한 은닉층을 추가해 상호작용을 노린 다층 KAN은 동일한 파라미터 규모에서도 상호작용 이득을 안정적으로 학습하지 못하고 실행 간 변동성이 가장 크다. 예측 충실도(faithfulness) 역시 모델 구조보다는 기준점 대비 변화량을 반영하는 attribution 정의에 크게 좌우되며, 해석 가능한 concept bottleneck은 분포 내 표현력 손실과 철자 변형 같은 분포 외 강건성 사이의 트레이드오프를 만든다.
- **배운 점**: 곡선을 눈으로 읽을 수 있다는 성질과 그 설명이 타당하고 충실하다는 성질은 별개이므로, 반드시 정량 지표와 사례 분석으로 검증해야 한다.
- **성과**: 기존에 정성적 시각화에 머물던 KAN의 해석 가능성을 언어 분류에서 정량 지표로 평가하는 실험 체계를 구축했고, 파라미터 매칭과 두 입력 환경 분리를 통해 구조적 원인을 가려냈다. 또한 concept bottleneck이 분포 외 철자 변형에 강건한 이유를 기능 범주별로 확인했다.
- **한계**: seed 3개, 작은 데이터셋(OneStopEnglish 567개), 계산 비용으로 실행하지 못한 조합(768차원 비압축 표현 위의 KAN 및 매칭 대상 부재 셀 `†`), OneStopEnglish의 낮은 concept 예측 품질, 한 명이 정하고 전문가 검증을 거치지 않은 기대 방향, 최적화 문제라는 해석에 대한 학습 곡선 등 직접 근거 부재.
- **향후 연구**: KAN-deep의 최적화 개선, 은닉층까지 반영하면서 기준점을 보정한 attribution, 기대 방향의 전문가 검증.

## 7. Contribution of each team member

`[확인: 제안서의 계획상 역할이므로 실제 기여에 맞게 수정]`

- 명세현: 데이터셋·환경 구축, 성능 평가
- 전준화: 구현
- 황예찬: 모델 성능 개선
- 이세은: 프로젝트 관리, 성능 평가

## 데이터 파일 목록

모든 파일은 `report_data/` 아래에 있다. `mlp_matched_main/`은 파라미터 매칭 MLP 주 실험 재실행 결과이고, `generated/`는 정성 분석용으로 생성한 파일이며, 나머지는 서버 `results/`의 원본 파일이다.

| 내용 | 파일 |
| --- | --- |
| 4.4절 주 표 (파라미터 매칭 MLP 반영, HateCheck 포함) | `mlp_matched_main/summary/phase_a_vs_b_matched.csv` |
| 파라미터 매칭 검증 및 비제약 MLP 비교 | `mlp_matched_main/summary/mlp_matched_vs_tuned.csv`, `mlp_matched_main/summary/mlp_matched_runs.csv`, `mlp_matched_main/tuning/mlp_matched_tuning.csv` |
| RQ2 짝지은 차이 (파라미터 매칭 MLP 반영) | `mlp_matched_main/rq2/pairwise_matched.csv` |
| RQ1 정합률 (파라미터 매칭 MLP 반영) | `mlp_matched_main/rq1/phase_ab_rates_matched.csv` |
| RQ3 faithfulness · 안정성 · encoder 고정 대조 (파라미터 매칭 MLP 반영) | `mlp_matched_main/rq3/phase_ab_faithfulness_matched.csv`, `mlp_matched_main/rq3/phase_ab_stability_matched.csv`, `mlp_matched_main/rq3_encfixed/comparison_matched.csv` |
| UNFAIR-ToS 파라미터 매칭 MLP 오류·attribution 통계 | `mlp_matched_main/analysis/ut_matched_mlp_errors.csv` |
| 그림: 네 모델의 seed별 shape function (매칭 MLP 반영) | `generated/fig_seed_overlay_models.png` (`mlp_matched_main/analysis/fig_seed_overlay_models.png` 사본) |
| 기존 비매칭 원본 비교용 (참조) | `phase_b/stage2/summary/phase_a_vs_b.csv`, `phase_b/rq2/pairwise.csv`, `phase_b/rq2/param_matched.csv` |
| KAN-deep 추가 탐색 (재탐색 결과, 설정 72개의 분포) | `phase_b/rq2/kandeep_optim/summary.csv`, `analysis_why/4_tuning_landscape.csv` |
| Pruning 전후 edge 수와 성능 | `phase_b/rq2/kan_sparsity.csv`, `analysis_why/3_pruning_before_after.csv` |
| RQ1 쌍별 방향, 데이터 방향 | `phase_a/rq1/alignment_detail.csv`, `phase_b/rq1/alignment_detail.csv` |
| RQ1 flat의 원인 분해 (pruning, 굴곡), 비단조 비율 | `analysis_why/1_alignment_flat_breakdown.csv`, `analysis_why/8_rq1_verdicts_summary_all.csv` |
| 안정성과 예측 일치율 | `analysis_why/5_stability_vs_prediction_agreement.csv` |
| Concept 품질, leakage | `phase_b/stage1/summary/stage1_summary.csv`, `phase_b/stage1/summary/concept_quality.csv`, `phase_b/leakage/summary.csv` |
| Feature 선정 결과 | `phase_a/feature_selection/*.csv` |
| UNFAIR-ToS 오류 유형별 attribution 통계 (KAN-1, KAN-deep, 기존 MLP) | `analysis_why/6_attribution_summary.csv`, `analysis_why/6_kandeep_fp_vs_mlp_features.csv` |
| 구조적 원인 5종별 정성 문장 샘플 및 예측·attribution 수치 | `generated/structural_cause_samples.csv` |
| UNFAIR-ToS 사례 (추출본) | `generated/ut_cases.csv` |
| HateCheck 기능별 정확도 (집계본) | `generated/hatecheck_functionality_summary.csv`, `generated/hatecheck_functionality_runs.csv` |
| 그림: GAM 대 KAN-1 shape function | `generated/fig_shape_gam_vs_kan1.png` |
| 그림: KAN-1 전체 edge 함수 | `phase_a/rq1/figures/*.png`, `phase_b/rq1/figures/*.png` |
