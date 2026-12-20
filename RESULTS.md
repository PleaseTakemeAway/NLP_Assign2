# 최종 결과 요약 (Phase A vs Phase B)

> 이 문서는 발표 자료와 보고서에 바로 옮길 수 있도록 최종 결과의 핵심 수치만 모은 것입니다. 실험 방법과 자세한 관찰은 [docs/PHASE_A.md §9](docs/PHASE_A.md#9-experimental-design)와 [docs/PHASE_B.md §12](docs/PHASE_B.md#12-results-2026-12-02)를 참고하세요. 모든 수치는 `results/` 아래 CSV에서 추적할 수 있습니다(마지막 절 참고).

## 실험 설정 한눈에 보기

| 항목 | Phase A | Phase B |
| --- | --- | --- |
| 분류기 입력 | 규칙으로 추출한 언어 feature **ψ** | roberta-base가 예측한 concept **ĉ** (ψ를 target으로 라벨 없이 학습) |
| 분류기 | Linear, GAM, MLP, KAN-1(1층), KAN-deep(은닉층 1개) | 동일 |
| 비교 기준 (Reference) | — | **h**: encoder 표현 768차원, **hpca**: h를 ĉ와 같은 차원으로 PCA 축소 |

- **데이터셋**: OneStopEnglish(OSE, 가독성 3-class), HateXplain(HX, 혐오 표현 3-class), UNFAIR-ToS(UT, 불공정 약관 8-label). HX로 학습한 모델은 HateCheck(분포 밖 테스트)에서도 평가합니다.
- **지표**: OSE·HX는 macro-F1, UT는 micro-F1입니다.
- **반복**: 두 Phase 모두 seed 0–2의 평균입니다. OSE는 기사 단위 5-fold CV도 함께 평균했습니다.
- **Phase B의 seed**: seed가 바뀌면 encoder와 분류기가 함께 바뀝니다.
- **Phase B 수치는 2026-12-04 재실행 결과입니다.** 코드 리뷰 후 Reference h의 입력 버그, inner fold의 중복 텍스트 분리, Stage 1 epoch 기록을 고치고 Stage 1부터 다시 만들었습니다([PHASE_B §12](docs/PHASE_B.md#12-results-2026-12-02) 머리말).

---

## 핵심 결론

> **기호**: **ψ**는 규칙 기반 추출기(LFTK 등)가 텍스트에서 계산한 언어 feature이고, **ĉ**는 roberta-base encoder가 ψ를 예측하도록 학습해 출력한 concept입니다(ĉ ≈ ψ). **h**는 encoder의 768차원 표현이고, **hpca**는 h를 ĉ와 같은 차원으로 PCA 축소한 것입니다.

1. **ĉ는 ψ를 대체할 수 있습니다.** 15개 (데이터셋, 분류기) 조합 중 10개에서 ĉ의 성능이 ψ 이상입니다. 다만 ĉ의 우위 일부는 concept leakage(ψ에 없는 라벨 정보가 ĉ에 섞이는 현상) 때문입니다.
2. **Concept bottleneck의 비용은 작지 않습니다.** h 대비 0.04–0.09를 잃습니다(MLP만 0.01–0.04). 같은 차원의 hpca도 대부분 ĉ와 같거나 0.03 이내로 높으므로, 비용은 차원 축소와 concept 이름의 제약에서 함께 옵니다.
3. **분포 밖 일반화에서는 ĉ가 가장 좋습니다.** HateCheck에서 ĉ는 모든 분류기에서 ψ·hpca·h보다 높고, h는 가장 낮은 편입니다.
4. **RQ1**: 학습된 함수의 방향이 언어학적 기대와 일치하는 비율은 Phase A와 B가 비슷합니다. UT가 가장 높고(0.89–1.00), HX의 KAN이 가장 낮습니다(0.37–0.49).
5. **RQ2**: Feature 상호작용의 이득은 존재하지만(MLP > GAM), **KAN-deep은 그 이득을 HX에서만 일부 얻고 UT에서는 얻지 못합니다.** 파라미터 수를 맞춘 MLP보다 세 데이터셋 모두에서 낮으므로, 원인은 모델 크기가 아니라 학습(최적화) 문제로 보입니다.
6. **RQ3**: Faithfulness는 두 Phase가 같은 수준입니다. 반면 Phase B는 seed 안정성이 낮아지는데(특히 OSE), 그 원인은 대부분 encoder seed의 변동입니다. KAN-deep은 encoder를 고정해도 가장 불안정합니다.

---

## 1. 예측 성능

### 1.1 In-distribution test

| 분류기 | OSE ψ / ĉ / hpca / h | HX ψ / ĉ / hpca / h | UT ψ / ĉ / hpca / h |
| --- | --- | --- | --- |
| Linear | .785 / .804 / .830 / **.862** | .536 / .546 / .554 / **.604** | .555 / .584 / .573 / .634 |
| GAM | .790 / .809 / .819 / **.862** | .536 / .540 / .557 / .590 | .565 / .589 / .606 / .657 |
| MLP | .798 / .799 / .812 / .828 | .560 / .554 / .555 / .595 | .599 / .612 / .620 / .622 |
| KAN-1 | .764 / .801 / .817 / .841 | .530 / .535 / .555 / — | .589 / .580 / .596 / **.668** |
| KAN-deep | .785 / .778 / .712 / .840 | .550 / .548 / .552 / — | .551 / .519 / .543 / — |

"—"는 계산 비용 때문에 실행하지 않은 조합입니다. OSE의 fold 간 표준편차는 ±0.02–0.06이므로, OSE에서 0.03 이하의 차이는 의미 있게 해석하지 않습니다.

- **ĉ vs ψ**: 일관된 개선은 UT의 Linear·GAM(+0.02–0.03)뿐입니다. KAN-deep은 세 데이터셋 모두에서 ψ보다 낮거나 같습니다.
- **ĉ vs h** (bottleneck 비용): MLP를 제외하면 0.04–0.09입니다(MLP 0.01–0.04).
- **ĉ vs hpca** (같은 차원): 15개 중 13개 조합에서 hpca가 ĉ 이상입니다(+0.00–0.03). 언어 concept으로 요약하는 것이 같은 차원의 PCA보다 라벨 정보를 더 잘 보존하지는 않습니다. 그 대가는 작고, 대신 각 차원에 이름이 붙습니다.

### 1.2 HateCheck (분포 밖, HX로 학습한 모델)

| 분류기 | ψ | ĉ | hpca | h |
| --- | --- | --- | --- | --- |
| Linear | .376 | **.412** | .361 | .364 |
| GAM | .359 | **.409** | .368 | .343 |
| MLP | .349 | **.364** | .356 | .333 |
| KAN-1 | .365 | **.409** | .367 | — |
| KAN-deep | .364 | **.404** | .365 | — |

In-distribution에서 가장 좋았던 h가 HateCheck에서는 가장 낮은 편이고, ĉ가 모든 분류기에서 가장 높습니다(ψ보다 +0.015–0.05). 같은 차원의 hpca는 ψ 수준이므로, 이 이점은 차원 축소가 아니라 concept 요약에서 옵니다. 768차원 h가 HateXplain에만 있는 단서에 과적합하고, concept bottleneck이 이를 억제한다는 해석과 일치합니다(검증하지 않은 가설).

---

## 2. RQ1: 학습된 함수가 언어학적으로 타당한가?

**정합률**은 feature(concept)와 class의 쌍 중에서, 모델이 학습한 효과의 방향이 사전에 정의한 기대 방향과 일치하는 비율입니다. Linear·GAM·KAN-1은 모델의 함수를 직접 읽고, MLP·KAN-deep은 Partial Dependence(PD)로 추정합니다.

| 분류기 | OSE A → B | HX A → B | UT A → B |
| --- | --- | --- | --- |
| Linear | .69 → .71 | .65 → .67 | .94 → 1.00 |
| GAM | .68 → .70 | .65 → .55 | .91 → .98 |
| MLP (PD) | .69 → .72 | .59 → .59 | .96 → 1.00 |
| KAN-1 | .69 → .66 | .37 → .47 | .89 → .91 |
| KAN-deep (PD) | .65 → .52 | .39 → .49 | .91 → .94 |

쌍의 수가 적어(데이터셋당 17–32쌍) 쌍 하나가 0.03–0.06에 해당하므로, ±0.1 이내의 차이는 해석하지 않습니다.

- 정합률은 데이터셋에 따라 크게 다르고(UT > OSE > HX), Phase에 따른 차이는 작습니다.
- KAN은 Linear·GAM보다 정합률이 높지 않습니다. HX에서는 오히려 가장 낮습니다.
- Phase B의 함수는 더 매끄럽지만 encoder seed마다 크기와 위치가 달라집니다. KAN-1 edge function 그림에서 두 Phase를 비교할 수 있습니다.

| 데이터셋 | Phase A 그림 | Phase B 그림 (Phase A를 회색으로 겹쳐 표시) |
| --- | --- | --- |
| OSE | [kan1_onestop.png](results/phase_a/rq1/figures/kan1_onestop.png) | [kan1_onestop.png](results/phase_b/rq1/figures/kan1_onestop.png) |
| HX | [kan1_hatexplain.png](results/phase_a/rq1/figures/kan1_hatexplain.png) | [kan1_hatexplain.png](results/phase_b/rq1/figures/kan1_hatexplain.png) |
| UT | [kan1_unfair_tos.png](results/phase_a/rq1/figures/kan1_unfair_tos.png) | [kan1_unfair_tos.png](results/phase_b/rq1/figures/kan1_unfair_tos.png) |

---

## 3. RQ2: KAN의 추가 표현력이 정확도를 높이는가?

같은 (fold, seed) run끼리 짝지어 성능 차이를 구한 값입니다. 괄호는 차이가 양수인 쌍의 비율입니다.

| 비교 | 분리하려는 요인 | OSE A / B | HX A / B | UT A / B |
| --- | --- | --- | --- | --- |
| GAM − Linear | 단변수 비선형성 | +.005 / +.004 | −.001 / −.006 | +.010 / +.006 |
| KAN-1 − GAM | 같은 additive 구조에서 함수족 차이 | −.025 / −.008 | −.005 / −.005 | **+.024 (3/3)** / −.009 |
| KAN-deep − KAN-1 | **Feature 상호작용** | +.021 / −.023 | **+.020 (3/3)** / **+.013 (3/3)** | **−.038** / **−.061** |
| KAN-deep − MLP | 상호작용을 학습하는 구조의 차이 | −.013 / −.021 | −.010 / −.006 | **−.048** / **−.093** |
| MLP − GAM | 상호작용 일반 (black-box) | +.008 / −.010 | **+.025 (3/3)** / **+.015 (3/3)** | **+.034 (3/3)** / **+.023 (3/3)** |

OSE는 fold 간 표준편차가 0.03–0.05이므로 OSE의 차이는 모두 잡음 범위 안에 있습니다.

**Parameter-matched MLP**: KAN-deep과 파라미터 수를 맞춘 1층 MLP와 비교했습니다.

| Phase | 데이터셋 | 파라미터 수 | Matched MLP | KAN-deep | 차이 |
| --- | --- | --- | --- | --- | --- |
| A | OSE / HX / UT | 4.8K / 5.4K / 8.3K | .793 / .554 / .598 | .785 / .550 / .551 | +.008 / +.004 / **+.046** |
| B | OSE / HX / UT | 3.2K / 5.7K / 6.2K | .798 / .561 / .603 | .778 / .548 / .519 | +.021 / **+.013** / **+.085** |

- 상호작용의 이득은 HX·UT에서 존재합니다(MLP − GAM, 모든 쌍에서 양수).
- KAN-deep은 같은 크기의 MLP보다도 낮고, 이 격차는 Phase B의 OSE·UT에서 더 큽니다. HX에서는 Phase B에서도 KAN-deep이 KAN-1보다 높아(+.013, 3/3) 상호작용 이득을 일부 얻습니다.
- 따라서 **"읽을 수 있는" KAN-deep은 불투명한 MLP의 상호작용 이득을 따라잡지 못합니다.** 원인은 모델 크기나 pruning이 아니라 학습 과정으로 보입니다.

---

## 4. RQ3: 설명이 faithful하고 stable한가?

### 4.1 Faithfulness

중요하다고 표시된 feature부터 기준값으로 바꿨을 때 예측이 얼마나 바뀌는지를 측정합니다(comprehensiveness AOPC를 전체 효과에 대한 비율로 나타낸 값, 높을수록 faithful). native는 모델 구조에서 직접 읽은 설명, IG는 Integrated Gradients, eq3는 제안서에 정의된 KAN edge 기반 attribution입니다.

| 데이터셋 | native·IG (A → B) | eq3 (A → B) | 무작위 순위 (B) |
| --- | --- | --- | --- |
| HX | .91–.98 → .92–.97 | .70–.75 → .74–.80 | .15–.19 |
| UT | .96–.98 → .96–.99 | .92–.94 → .84–.93 | .25–.29 |
| OSE | .71–.79 → .68–.79 | .69–.76 → .76–.79 | .15–.19 |

- 두 Phase의 faithfulness는 거의 같고, 모든 방식이 무작위 순위보다 훨씬 높습니다.
- 제안서의 eq3는 native·IG보다 덜 faithful합니다.

### 4.2 Seed 안정성

Seed를 바꿔 학습한 모델끼리 전역 feature 중요도 순위가 얼마나 일치하는지 측정합니다(Spearman, 높을수록 안정). "B 고정"은 encoder를 seed 0으로 고정하고 분류기 seed만 바꾼 대조 실험입니다.

| 분류기 (방법) | OSE: A / B 고정 / B | HX: A / B 고정 / B | UT: A / B 고정 / B |
| --- | --- | --- | --- |
| Linear | — / — / .82 | — / — / .99 | — / — / .99 |
| GAM | .99 / .99 / .87 | 1.00 / 1.00 / .98 | .99 / .99 / .96 |
| MLP (IG) | .93 / .92 / .80 | .95 / .96 / .90 | .98 / .98 / .95 |
| KAN-1 (native) | .95 / .93 / .77 | .91 / .96 / .94 | 1.00 / 1.00 / .97 |
| KAN-deep (IG) | .88 / **.80** / .67 | .91 / .89 / .87 | .88 / **.84** / .88 |

Linear는 같은 입력에서 결과가 결정적이므로, Phase B의 Linear 행은 encoder 변동만의 영향을 보여 줍니다.

- **HX·UT에서는 두 Phase가 비슷하게 안정적입니다**(대부분 0.9 이상).
- **OSE에서는 Phase B의 안정성이 떨어지며, 원인은 대부분 encoder 변동입니다.** Encoder를 고정하면 GAM·MLP·KAN-1이 Phase A 수준(.92–.99)으로 돌아옵니다.
- **KAN-deep은 encoder를 고정해도 가장 불안정합니다**(OSE .80, UT .84; HX는 .89로 Phase A와 비슷). RQ2의 학습 문제와 같은 맥락입니다.
- 입력에 작은 노이즈를 더했을 때의 안정성(perturbation stability)은 두 Phase 모두 .93–1.00으로 차이가 없습니다.

---

## 5. Phase B 결과를 해석할 때 주의할 점

### 5.1 Concept 예측 품질

| 데이터셋 | Test R² 평균 | R² ≥ 0.5인 concept 비율 |
| --- | --- | --- |
| HX | 0.914 | 100% |
| UT | 0.909 | 100% |
| OSE | **0.426** | **42%** (24개 중 10개) |

OSE는 학습 데이터가 작아(fold당 기사 약 340개) concept을 잘 예측하지 못합니다. 그래서 OSE의 Phase B 해석 결과(RQ1, RQ3)는 보조적으로만 보고합니다.

### 5.2 Concept leakage

| 데이터셋 | ψ에 ĉ를 추가했을 때 AUROC 이득 (Linear / MLP) | ψ로 설명되지 않는 ĉ 성분만으로 예측한 AUROC |
| --- | --- | --- |
| OSE | **+0.016 / +0.017** | 0.61 |
| HX | +0.008 / +0.005 | 0.60–0.65 |
| UT | +0.009 / +0.003 | 0.75–0.79 |

ĉ에는 ψ에 없는 라벨 관련 정보가 세 데이터셋 모두에서 들어 있습니다. 다만 분류 성능에 실질적인 영향을 주는 곳은 OSE뿐입니다. 따라서 Phase B에서 "concept k의 기여"는 "encoder가 추정한 concept k의 기여"로 해석해야 합니다.

### 5.3 Cross-fitting

Stage 2의 train 입력은 cross-fitting(해당 데이터를 학습하지 않은 encoder의 예측값 사용)으로 만들었습니다. Cross-fitting 없이 학습한 대조 실험과 비교하면 성능 차이는 대부분 ±0.03 이내이고 방향도 일정하지 않았습니다. 따라서 위 결론은 이 설정에 크게 좌우되지 않습니다.

---

## 원자료

| 내용 | 파일 |
| --- | --- |
| 예측 성능 (ψ · ĉ · hpca · h, HateCheck 포함) | [results/phase_b/stage2/summary/phase_a_vs_b.csv](results/phase_b/stage2/summary/phase_a_vs_b.csv) |
| Concept 품질 | [results/phase_b/stage1/summary/stage1_summary.csv](results/phase_b/stage1/summary/stage1_summary.csv), [concept_quality.csv](results/phase_b/stage1/summary/concept_quality.csv) |
| Concept leakage | [results/phase_b/leakage/summary.csv](results/phase_b/leakage/summary.csv) |
| RQ1 | [results/phase_b/rq1/phase_ab_rates.csv](results/phase_b/rq1/phase_ab_rates.csv) |
| RQ2 | [results/phase_b/rq2/pairwise.csv](results/phase_b/rq2/pairwise.csv), [param_matched.csv](results/phase_b/rq2/param_matched.csv) |
| RQ3 | [results/phase_b/rq3/phase_ab_faithfulness.csv](results/phase_b/rq3/phase_ab_faithfulness.csv), [phase_ab_stability.csv](results/phase_b/rq3/phase_ab_stability.csv), [rq3_encfixed/comparison.csv](results/phase_b/rq3_encfixed/comparison.csv) |
| Phase A 전체 run (seed 0–4) | [results/phase_a/summary/metrics_all.csv](results/phase_a/summary/metrics_all.csv) |
