## Do Kolmogorov-Arnold Networks Give Faithful Linguistic Explanations? An Empirical Study of KAN Interpretability for NLP Classification

## SeHyun Myung, Se Eun Lee, Jun Hwa Jeon, Yechan Hwang NLP Final Project Proposal

## Abstract

Despite the impressive performance of large language models (LLMs), their application to text classification raises concerns about the faithfulness of explanations and the stability of predictions. Although Kolmogorov-Arnold Networks (KANs) offer a potentially interpretable alternative by assigning learnable univariate spline functions to network edges, their ability to capture complex nonlinear interactions among linguistic features remains unclear. Previous studies have primarily demonstrated KAN interpretability through qualitative analyses of low-dimensional scientific problems, leaving their applicability to NLP tasks relatively unexplored. Therefore, we investigate the applicability of KANs to NLP tasks by evaluating their predictive performance and interpretability against baselines across several text classification benchmarks.

## 1 Introduction

NLP classifiers are increasingly applied to tasks where accurate predictions alone are insufficient, such as hate speech detection, unfair clause identification, and text readability assessment. In these settings, explanations should be faithful to the model's decisions, stable across comparable inputs, and linguistically meaningful for expert validation (Jacovi and Goldberg, 2020). A common approach is to train a black-box model, such as an MLP or Transformer, and apply post hoc explanation methods, including LIME, SHAP, and Integrated Gradients (Lundberg and Lee, 2017). However, these explanations may not faithfully reflect the model's decision process and can be sensitive to small input perturbations (Alvarez-Melis and Jaakkola, 2018). This motivates the use of intrinsically interpretable models, particularly in highstakes applications (Rudin, 2019). Linear models and generalized additive models (GAMs) provide interpretable feature contributions through coefficients or learned univariate functions. However, purely additive formulations cannot explicitly capture feature interactions, which are often essential for linguistic understanding. For instance, negation can reverse sentiment, while sentence length may influence readability differently depending on lexical difficulty. Kolmogorov-Arnold Networks (KANs) (Liu et al., 2025) offer a promising alternative by replacing fixed node activations with learnable univariate functions on network edges. While a single-layer KAN has an additive structure, stacking layers enables the modeling of complex nonlinear interactions while retaining inspectable edge functions. This suggests that KANs may offer greater expressive flexibility than purely additive models while preserving a degree of structural interpretability. However, the original KAN study primarily demonstrated interpretability through scientific function approximation and symbolic discovery, leaving its effectiveness in linguistic classification tasks largely unexplored. Moreover, whether the learned edge functions provide faithful, stable, and linguistically meaningful explanations remains unclear. We therefore evaluate the applicability of KANs to NLP classification across three benchmarks, comparing their predictive performance, explanation faithfulness, stability, and linguistic alignment against linear, GAM, and MLP baselines. Concretely, we proceed in two phases: a KAN on handcrafted linguistic features (Phase A), and a pretrained encoder whose prediction heads estimate the same linguistic concepts for an MLP or KAN head (Phase B). Our study aims to provide a systematic quantitative comparison, examine whether learned edge functions align with linguistic knowledge, and identify when KANs offer advantages over conventional interpretable and black-box models.

## 2 Related Work

## 2.1 Kolmogorov-Arnold Networks

KANs build on the Kolmogorov-Arnold representation theorem, which writes any continuous multivariate function as sums of univariate functions. Liu et al. (2025) turn the theorem into a trainable layer with B-spline edges, grid extension, and an interpretability toolkit of sparsification, pruning and symbolification. Yu et al. (2024) show that under matched parameters and FLOPs, KANs mostly trail MLPs outside symbolic-formula tasks. All of this work evaluates interpretability qualitatively and on non-linguistic data.

## 2.2 Interpretable-by-Design Models

GAMs and their modern forms, such as the Explainable Boosting Machine (EBM) (Nori et al., 2019), learn one shape function per feature. They are the closest interpretable baseline to a one-layer KAN but cannot model interactions beyond explicit pairwise terms. Concept bottleneck models (Koh et al., 2020) route a neural network's prediction through human-interpretable intermediate concepts, so the final decision can be explained over those concepts. Our Phase B follows this design and replaces the usual linear concept-to-label layer with an MLP or a KAN.

## 2.3 Linguistic Features for Classification

Handcrafted lexical, syntactic and discourse features remain competitive for readability assessment (Vajjala and Luˇci´c, 2018), and LFTK (Lee and Lee, 2023) provides about 200 of them in one toolkit. Because each feature has a known linguistic meaning, they let us check whether a learned edge function agrees with expert expectations.

## 3 Problem Definition

We are given a labelled corpus D = {(tn, yn)}Nn=1 , where tn is a text and yn a class label (or a label set for multi-label tasks). Each text is mapped to a vector x ∈ Rd whose coordinates xi carry a known linguistic meaning, like mean dependency length or hate-lexicon count. x is extracted by fixed rules in Phase A and predicted by a pretrained encoder in Phase B (Section 4). A classifier f, either an MLP or a KAN, maps x to class probabilities.

Each model also yields explanations. A local attribution e(f, x) ∈ Rd scores how much each feature contributed to the prediction for one input. A global importance g(f) ∈ Rd ranks features over the whole dataset. A shape function si(xi) describes how feature i alone moves the output. For a KAN these come directly from its edge functions; for an MLP they must be estimated post hoc.

The goal is a model whose f matches the accuracy of an MLP and a GAM on the same features (predictive adequacy), and whose e, g and s are faithful, stable across seeds and perturbations, and aligned with linguistic knowledge (explanation quality).

We study this through three research questions:

- RQ1 (Feature interpretability). Are the learned KAN edge functions linguistically meaningful?
- RQ2 (Nonlinear interaction). Does the extra capacity of a KAN over a GAM improve accuracy, and is the gain due to readable nonlinearities or to opaque interactions?
- RQ3 (Faithfulness and stability). Are explanations read off a KAN more faithful and more stable than the native explanations of linear and GAM models?

## 4 Approach

We study KANs in two phases that differ only in where the classifier's input comes from.

## 4.1 Phase A. Handcrafted Features + KAN

We represent each text as a task-specific feature vector x = ψ(t) ∈ Rd , shared across all models within the same task. A KAN maps x to the label through one learnable function per edge:

<!-- formula-not-decoded -->

<!-- formula-not-decoded -->

where Bk are cubic B-spline bases on a grid of size G. A one-layer KAN is additive like a GAM; hidden layers let it learn feature interactions, such as a long sentence built from easy words. Attributions are read directly from the first-layer edges:

<!-- formula-not-decoded -->

the global importance gi averages ei over the data, and the edge curve ϕ0,j,i is the shape function si for RQ1.

Training. The KAN minimizes cross-entropy plus the sparsity regularizer of Liu et al. (2025), an L1 term and an entropy term over edge magnitudes, with grid extension during training. Weak edges are then pruned and the network is fine-tuned.

## 4.2 Phase B. Learned Concepts + KAN

In phase B, we replaces the fixed extractor with a learned one to reduce this information loss. A pretrained encoder maps a text to h = Encθ(t) ∈ Rm, and K concept heads predict groups of the Phase A features:

<!-- formula-not-decoded -->

The concatenated concepts ˆc = [ˆc(1) ; . . . ; ˆc(K) ] are the only input of the final head:

<!-- formula-not-decoded -->

Because every input of f is a named concept, attributions over ˆc remain linguistic explanations. As a reference without concepts, the same heads are also trained directly on h, whose dimensions carry no linguistic meaning.

Training. Training is 2-stage process. Stage 1 fine-tunes the encoder and concept heads against the Phase A features c = ψ(t):

<!-- formula-not-decoded -->

Stage 2 freezes them and trains f on ˆc with the Phase A objective. The concepts therefore carry no label information, and only f differs between the MLP and the KAN.

## 5 Experimental Setup

## 5.1 Benchmarks

We use three tasks where explanations matter and linguistic features have a clear meaning: (i) readability assessment on OneStopEnglish (Vajjala and Luˇci´c, 2018), (ii) hate speech detection on HateXplain (Mathew et al., 2021), with HateCheck as a behavioural test set, and (iii) unfair-clause detection on UNFAIR-ToS (Chalkidis et al., 2022).

## 5.2 Evaluation Metrics

Predictive Performance. We evaluate classification performance using accuracy, macro-F1, AUROC, and micro-F1 where applicable.

Explainability. We evaluate explanation quality along three dimensions.

- (1) Faithfulness. We measure comprehensiveness (↑) and sufficiency (↓) by perturbing the topk% attributed features (DeYoung et al., 2020).
- (2) Stability. We assess explanation consistency using Spearman correlation and Jaccard similarity, and sensitivity to input perturbations (AlvarezMelis and Jaakkola, 2018).
- (3) Linguistic Alignment. We measure agreement between feature effects and expert-defined linguistic expectations on curated examples per task.

## 6 Plan

## 6.1 Roles

Table 1: Role assignment.

| Member       | Role                                          |
|--------------|-----------------------------------------------|
| SeHyun Myung | Datasets, environment, performance evaluation |
| Jun Hwa Jeon | Implementation                                |
| Yechan Hwang | Model performance improvement                 |
| Se Eun Lee   | Project management, performance evaluation    |

## 6.2 Schedule

Table 2: Schedule, 2026.

| Period       | Process                                                                                 |
|--------------|-----------------------------------------------------------------------------------------|
| Oct 12-30    | Data collection and preprocessing, environment setup, feature extraction, KAN prototype |
| Nov 2-13     | Phase A and B model training, hyperparameter search, attribution extraction             |
| Nov 16-27    | KAN refinement and ablations, performance and explainability evaluation                 |
| Nov 30-Dec 4 | Final report writing                                                                    |

## References

David Alvarez-Melis and Tommi S. Jaakkola. 2018. On the robustness of interpretability methods. Computing Research Repository, arXiv:1806.08049.

Ilias Chalkidis, Abhik Jana, Dirk Hartung, Michael Bommarito, Ion Androutsopoulos, Daniel Katz, and Nikolaos Aletras. 2022. LexGLUE: A benchmark dataset for legal language understanding in English. In Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 4310-4330.

Jay DeYoung, Sarthak Jain, Nazneen Fatema Rajani, Eric Lehman, Caiming Xiong, Richard Socher, and Byron C. Wallace. 2020. ERASER: A benchmark to evaluate rationalized NLP models. In Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, pages 4443-4458.

- Alon Jacovi and Yoav Goldberg. 2020. Towards faithfully interpretable NLP systems: How should we define and evaluate faithfulness? In Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, pages 4198-4205.
- Pang Wei Koh, Thao Nguyen, Yew Siang Tang, Stephen Mussmann, Emma Pierson, Been Kim, and Percy Liang. 2020. Concept bottleneck models. In Proceedings of the 37th International Conference on Machine Learning, pages 5338-5348.
- Bruce W. Lee and Jason Lee. 2023. LFTK: Handcrafted features in computational linguistics. In Proceedings of the 18th Workshop on Innovative Use of NLP for Building Educational Applications (BEA 2023), pages 1-19.
- Ziming Liu, Yixuan Wang, Sachin Vaidya, Fabian Ruehle, James Halverson, Marin Soljaˇci´c, Thomas Y. Hou, and Max Tegmark. 2025. KAN: KolmogorovArnold networks. In The Thirteenth International Conference on Learning Representations (ICLR).
- Scott M. Lundberg and Su-In Lee. 2017. A unified approach to interpreting model predictions. In Advances in Neural Information Processing Systems 30 (NeurIPS), pages 4765-4774.
- Binny Mathew, Punyajoy Saha, Seid Muhie Yimam, Chris Biemann, Pawan Goyal, and Animesh Mukherjee. 2021. HateXplain: A benchmark dataset for explainable hate speech detection. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 35, pages 14867-14875.
- Harsha Nori, Samuel Jenkins, Paul Koch, and Rich Caruana. 2019. InterpretML: A unified framework for machine learning interpretability. Computing Research Repository, arXiv:1909.09223.
- [Cynthia Rudin. 2019. Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. Nature Machine Intelligence, 1(5):206-215.](https://doi.org/10.1038/s42256-019-0048-x)
- Sowmya Vajjala and Ivana Luˇci´c. 2018. OneStopEnglish corpus: A new corpus for automatic readability assessment and text simplification. In Proceedings of the Thirteenth Workshop on Innovative Use of NLP for Building Educational Applications, pages 297-304.
- Runpeng Yu, Weihao Yu, and Xinchao Wang. 2024. KAN or MLP: A fairer comparison. Computing Research Repository, arXiv:2407.16674.