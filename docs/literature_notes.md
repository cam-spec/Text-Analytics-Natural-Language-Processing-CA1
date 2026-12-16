# CA2 literature notes (verified Nov 2026)

## Measurement error in downstream inference (core of RQ3)
- Angelopoulos, Bates, Fannjiang, Jordan, Zrnic (2023). Prediction-powered inference. *Science* 382, 669–674.
- Zrnic & Candès (2024). Cross-prediction-powered inference. *PNAS* 121(15), e2322083121. doi:10.1073/pnas.2322083121 — train on folds, debias with out-of-fold predictions; more powerful and more stable than split PPI. (Our encoder/TF-IDF/embedding instruments use exactly this.)
- Egami, Hinck, Stewart, Wei (2023). Using imperfect surrogates for downstream inference: design-based supervised learning (DSL). *NeurIPS 36*. Direct use of surrogate labels gives substantial bias and invalid CIs even at 80–90% surrogate accuracy; validity comes from controlling the probability of sampling documents for gold labelling (our stratified / inclusion-weighted design).
- Baumann, Röttger, Urman, Wendsjö, Plaza-del-Arco, Gruber, Hovy (2025). Large language model hacking: quantifying the hidden risks of using LLMs for text annotation. arXiv:2509.08825. 37 tasks / 21 studies / 18 models: incorrect conclusions for ~31% of hypotheses (SOTA LLMs), ~50% (small models); risk persists with accuracy; recommends human annotations + bias-corrected estimators; risk highest near significance thresholds.
- Hopkins & King (2010). A method of automated nonparametric content analysis for social science. *AJPS* 54(1) — classify-and-count bias for proportions.

## LLMs as annotators (RQ2)
- Ziems et al. (2024). Can LLMs transform computational social science? *Computational Linguistics* 50(1), 237–291. Zero-shot LLMs do not beat best fine-tuned models on classification but reach fair agreement with humans.
- Pangakis, Wolken, Fasching (2023). Automated annotation with generative AI requires validation. arXiv:2306.00176. Performance highly task/dataset contingent -> validate per task.
- Pangakis & Wolken (2025). Keeping humans in the loop. *ICWSM* 19, 1471–1492.
- Calderon, Reichart, Dror (2025). The alternative annotator test for LLM-as-a-judge. *ACL 2025*, 16051–16081. Needs >=3 humans; low IAA makes such tests unreliable (we only have 2 -> we report LLM–human vs human–human kappa descriptively, not the alt-test).
- Gilardi, Alizadeh, Kubli (2023). ChatGPT outperforms crowd workers for text-annotation tasks. *PNAS* 120(30).
- Qwen Team (2025). Qwen3 technical report. arXiv:2505.09388. Apache-2.0; thinking/non-thinking modes.

## Framing classification
- Card et al. (2015) Media Frames Corpus (CA1 [8]); Boydstun et al. (2014) Policy Frames Codebook.
- Piskorski et al. (2023). SemEval-2023 Task 3 (genre, framing, persuasion; 14 frames, 9 languages). Top framing systems: fine-tuned RoBERTa/XLM-R ensembles (e.g. Wu et al., SheffieldVeraAI; Liao et al., MarsEclipse).
- Otmakhova, Khanehzar, Frermann (2024) survey (CA1 [7]); Ali & Hassan (2022) survey (CA1 [9]).
- Liu et al. (2019) RoBERTa; Song et al. (2020) MPNet; Reimers & Gurevych (2019) Sentence-BERT.

## Annotator disagreement
- Artstein & Poesio (2008) (CA1 [12]); Plank (2022). The "problem" of human label variation. *EMNLP 2022*.

## Parliamentary / Irish context
- CA1 refs [1]–[6], [11].
