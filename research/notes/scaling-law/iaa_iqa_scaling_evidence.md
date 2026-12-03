# IAA/IQA 中的 Scaling 证据清单（2022 – 2026-12）

Notes compiled 2026-12-03. Labels used below:

- **[EXPLICIT FIT]** = authors fit a functional form (power/log/exp) to a
  scale axis.
- **[ABLATION]** = incidental sweep over sizes/fractions, no law fitted.
- **[UNVERIFIED]** = from memory or a snippet only; full text not read.

Search budget was limited (~18 tool calls); many of the named MLLM scorers
could not be opened. Their absence below means "not checked", not
"no scaling ablation exists". See the Gaps sections.

## Q1. Do MLLM-based IAA/IQA scorers report model-size or data-size ablations?

### Takeaway

Yes, but only as small incidental ablations (2–5 points per axis). No
IAA/IQA paper read here fits a power law. The only fitted curve found is
VisJudge-Bench's log fit of correlation against training data (R² = 0.678),
and that is for chart aesthetics, not photos. Model-size sweeps
(Beyond Pixels, VisJudge baselines) are non-monotonic and flatten quickly.

### Cited Findings

**VisJudge-Bench** (Xie et al., arXiv 2510.22373, v1 2025-10-25, v3
2026-03-02, accepted at ICLR 2026). Task: aesthetics and quality of
*data visualizations* (charts), not photos.

- Dataset: 3,090 expert-annotated samples, split 2,163 train / 279 val /
  648 test — [arXiv HTML v3](https://arxiv.org/html/2510.22373v3)
- **[EXPLICIT FIT, weak]** Appendix E.1 "How Does Training Data Scale Affect
  Model Performance?": one epoch on subsets of increasing size, sampled in
  proportion to chart type and score distribution. Correlation rises from
  0.341 to 0.639 at the largest scale (2,442 samples). MAE falls from 0.847
  to 0.440 and MSE from 1.045 to 0.309 —
  [arXiv HTML v3, App. E.1](https://arxiv.org/html/2510.22373v3)
- Curve shape per the authors: correlation shows "logarithmic growth"
  (R² = 0.678); MAE and MSE show "exponential decay" (R² = 0.964 and 0.981).
  The 500–1,000 sample range gives 41.7% of the total correlation gain.
  "Beyond 1,000 samples, marginal returns diminish but remain valuable" —
  [arXiv HTML v3, App. E.1](https://arxiv.org/html/2510.22373v3)
- E.1 does not name its base model or its smallest subset size. The
  starting correlation (0.341) matches the Qwen2.5-VL-7B zero-shot baseline,
  so the base is probably Qwen2.5-VL-7B (inference, not stated) —
  [arXiv HTML v3](https://arxiv.org/html/2510.22373v3)
- Discrepancy to note: E.1 ends at corr 0.639, but the headline VisJudge-7B
  in the main table reaches 0.687. The difference may be the number of
  epochs (E.1 uses one); this was not resolved —
  [arXiv HTML v3](https://arxiv.org/html/2510.22373v3)
- **[ABLATION, model size, zero-shot only]** Qwen2.5-VL baselines
  (MAE / Corr): 3B 0.821 / 0.272, 7B 0.847 / 0.341, 32B 0.703 / 0.435,
  72B 0.702 / 0.440. MAE is non-monotonic (7B is worse than 3B) and
  32B→72B is flat. Fine-tuned: 3B 0.491 / 0.648, 7B 0.421 / 0.687.
  Fine-tuning cuts error 30–40% across backbones (InternVL3-8B 0.793→0.541,
  LLaVA-1.6-Mistral-7B 0.724→0.496 MAE) —
  [arXiv HTML v3, Table 3](https://arxiv.org/html/2510.22373v3)
- Inference from these numbers: a fine-tuned 3B (corr 0.648) far exceeds a
  zero-shot 72B (0.440). Supervised data matters much more than size here.

**Beyond Pixels / SA-IQA** (Gao et al., arXiv 2512.05098, v1 2025-12-04,
v2 2026-08-09, CVPRW 2026). Task: *visual spatial aesthetics*, on SA-BENCH
(18,000 images, 50,000 annotations) —
[arXiv abs](https://arxiv.org/abs/2512.05098)

- **[ABLATION, model size]** Table 5, overall PLCC / SRCC after fine-tuning:
  Qwen3-VL-2B 0.841 / 0.836, 4B 0.853 / 0.849, 8B 0.849 / 0.846;
  Ovis2.5-2B 0.848 / 0.844, Ovis2.5-9B 0.864 / 0.860 —
  [arXiv HTML v2](https://arxiv.org/html/2512.05098v2)
- Authors' wording: "Moderate scaling improves performance, but gains
  saturate for larger generic backbones." Within Qwen3-VL, 8B is slightly
  below 4B. The whole 2B→9B range spans only about 0.02 PLCC —
  [arXiv HTML v2](https://arxiv.org/html/2512.05098v2)
- The limitations section says compute prevented testing 32B and 72B, so
  "saturation" is supported only up to 9B —
  [arXiv HTML v2](https://arxiv.org/html/2512.05098v2)
- **[ABLATION, data, single point]** Adding 1,500 annotated samples to the
  under-represented distortion dimension raised distortion PLCC from 0.657
  to 0.878 and overall PLCC from 0.864 to 0.876. No curve and no SRCC —
  [arXiv HTML v2](https://arxiv.org/html/2512.05098v2)
- Verdict on the brief's claim: "saturation with model scale" is the
  authors' wording. It rests on 5 points between 2B and 9B and no fit.
  The evidence is weak.

**Q-Align** (Wu et al., arXiv 2312.17090, ICML 2024). mPLUG-Owl2-7B only;
no model-size sweep —
[ar5iv](https://ar5iv.labs.arxiv.org/html/2312.17090)

- **[ABLATION, data fraction]** KonIQ training, SRCC / PLCC at 2K (20%)
  vs 7K (70%) images: KonIQ 0.903 / 0.901 → 0.940 / 0.941; SPAQ cross
  0.871 → 0.887; LIVE-C 0.840 → 0.860; KADID 0.607 → 0.684; AGIQA-3K
  0.740 → 0.735 (flat) —
  [ar5iv](https://ar5iv.labs.arxiv.org/html/2312.17090)
- SPAQ training, 2.2K (20%) vs 8.8K (80%): SPAQ 0.909 → 0.930 SRCC;
  KonIQ cross 0.792 → 0.848 —
  [ar5iv](https://ar5iv.labs.arxiv.org/html/2312.17090)
- **AVA (IAA)**: 26K (10%) gives 0.776 / 0.775; 236K (92%) gives
  0.822 / 0.817. That is +0.046 SRCC for 9× the data. The headline claim is
  that Q-Align needs 1/5 (IQA) or 1/10 (IAA) of the data —
  [ar5iv](https://ar5iv.labs.arxiv.org/html/2312.17090)
- Convergence: KonIQ average 0.931 after 1 epoch, peak 0.942 after 2 —
  [ar5iv](https://ar5iv.labs.arxiv.org/html/2312.17090)
- **[ABLATION, multi-task data]** OneAlign (IQA+IAA+VQA co-training) vs
  single-task: AVA 0.822 → 0.823 (no gain); AGIQA-3K SRCC +6.8%;
  CSIQ +3.6%. In this setup, adding other-task data barely moves
  aesthetics —
  [ar5iv](https://ar5iv.labs.arxiv.org/html/2312.17090)

**LLaVA-Assessor** (Jia, Zhang, Qian, Zhai, Min; arXiv 2609.26205,
2026-08-11, preprint) —
[arXiv abs](https://arxiv.org/abs/2609.26205)

- **[ABLATION, data]** 5 data levels (20K/40K/60K/80K/100K), task mix held
  constant, base LLaVA-OneVision-Chat-7B (Qwen2-7B). Evaluated on SPAQ
  (image scoring), KoNViD-1K (video scoring), LLVisionQA and Q-Bench-Video.
  Results are given only as a figure (Fig. 9) —
  [arXiv HTML v1](https://arxiv.org/html/2609.26205v1)
- Authors: performance "improves progressively" on all four tasks. Image
  interpreting nears saturation earlier; later gains are "relatively
  minimal", suggesting "the model's parameter capacity may have been near
  saturation with respect to the data amount." No model-size sweep and no
  fitted law —
  [arXiv HTML v1](https://arxiv.org/html/2609.26205v1)

### Inferences

- Every data-scaling result found has the same shape: steep early gains,
  then a plateau. VisJudge's ~1K-sample knee, Q-Align's AVA 10%→92% giving
  only +0.046 SRCC, and LLaVA-Assessor's saturation past ~60–80K all fit.
  The fitted forms are log or exponential, not power laws. Nobody checked
  a power law against an irreducible-error floor.
- Model-size results are thin and non-monotonic. Nearby sizes are often
  inverted (Qwen2.5-VL 3B vs 7B MAE; Qwen3-VL 4B vs 8B). In the 2B–9B range
  the differences are about 0.01–0.02 SRCC, which is likely within
  seed/split noise. No paper reports seeds or CIs for these sweeps.
- No paper found varies *number of raters per image* or *label noise* as a
  scaling axis.
- No paper reports compute (FLOPs) as a scaling axis.
- A study that jointly fits data, model size and rater count with a
  noise-ceiling term for photo aesthetics appears **unreported** as of
  2026-12, based on the sources checked. This is a "probably novel"
  judgment, not proof.

### Gaps

- Not opened (scaling ablations unknown; **[UNVERIFIED]**): DeQA-Score,
  Q-Insight, VisualQuality-R1, Q-Instruct, Co-Instruct, Q-SiT, ArtiMuse
  (arXiv 2507.14533), UNIAA, AesExpert (2404.09624), HumanAesExpert
  (2503.23907), AesMMIT, RealQA, Compare2Score, AesCanvas (2608.26713),
  A^3 (2603.24037). Any of these may contain a data-fraction or backbone
  table. Q-Instruct/Co-Instruct are worth checking first for
  instruction-data scaling.
- VisJudge E.1 gives only endpoints, not the intermediate subset sizes or
  the fitted log coefficients.
- LLaVA-Assessor gives numbers only in a figure; exact SRCC values are
  unread.

## Q2. Do CLIP/ViT-based aesthetic predictors report scaling with backbone or pretraining data?

### Takeaway

Only indirectly. A larger, stronger frozen backbone helps (EVA-CLIP ViT-G
vs CLIP ViT on AVA). CLIP features beat ImageNet features. ViT-B vs ViT-L
on ImageNet weights differ very little. No systematic backbone-size sweep
on AVA was found.

### Cited Findings

- Hentschel et al. (Frontiers in AI, Nov 2022): a linear probe on CLIP
  features substantially beats ImageNet features on AVA. It is competitive
  with fully fine-tuned ImageNet models while training only 768 parameters
  (base-size encoder only) —
  [Frontiers](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2022.976235/pdf)
- IAA-LQ (arXiv 2309.02861), frozen backbone on AVA: CLIP ViT gets SRCC
  0.735 (CLS) / 0.774 (learnable queries). EVA-CLIP ViT-G/14 gets 0.743 /
  0.791 — [arXiv](https://arxiv.org/pdf/2309.02861)
- Photo-critique dataset paper (arXiv 2206.08614), AVA linear probe with
  ImageNet weights: ViT-L/16 ~0.542 vs ViT-B/16-21k ~0.533 SRCC. This is
  from a search snippet and the table was partly cut off
  (**[UNVERIFIED]**) — [arXiv](https://arxiv.org/pdf/2206.08614)
- Cherti et al. (CVPR 2023) fit **power laws** for CLIP over model size,
  data and samples seen on downstream tasks. They do not test aesthetics —
  [CVF](https://openaccess.thecvf.com/content/CVPR2023/papers/Cherti_Reproducible_Scaling_Laws_for_Contrastive_Language-Image_Learning_CVPR_2023_paper.pdf)
- "CLIP Brings Better Features to Visual Aesthetics Learners"
  (arXiv 2307.15640) appeared in search results; its backbone ablations
  were not read — [arXiv](https://arxiv.org/pdf/2307.15640)

### Inferences

- Cherti et al.'s OpenCLIP checkpoint grid (B/L/H/g × LAION-80M/400M/2B) is
  a ready-made testbed for frozen-backbone aesthetic scaling. Nobody has
  reported running it on AVA, based on the sources checked.

### Gaps

- LAION aesthetic predictor v1/v2, CLIP-IQA, VILA and QPT were not
  checked for backbone or data sweeps (**[UNVERIFIED]**).

## Q3. Explicit scaling studies in IQA/VQA or image-generation reward models

### Takeaway

The closest explicit "scaling" work is in reward models for generation.
RewardDance scaled reward models from 1B to 26B and UnifiedReward-Flex from
2B to 32B. Both show mostly increasing but non-monotonic curves and fit no
law. In IQA, the only fitted power law found is for learned image
compression, which is an adjacent field.

### Cited Findings

**RewardDance** (Wu et al., ByteDance Seed, arXiv 2509.08826, 2025-09-10)
— [arXiv abs](https://arxiv.org/abs/2509.08826)

- **[ABLATION, model size; titled "scaling" but no fit]** InternVL reward
  models at 1B/2B/4B/8B/26B. In-domain preference accuracy: 64.70 / 69.36 /
  65.37 / 74.92 / 78.44. OOD accuracy: 69.10 / 69.59 / 71.92 / 71.94 /
  80.90 — [arXiv HTML](https://arxiv.org/html/2509.08826v1)
- Downstream Seedream-3.0 RL alignment score (base 74.1): 74.9 / 75.3 /
  79.5 / 81.6 / 84.8, monotonic. Video T2V GSB improvement:
  +28 / 32 / 41 / 45 / 49% — [arXiv HTML](https://arxiv.org/html/2509.08826v1)
- Authors: "no strict positive correlation" for ID accuracy; OOD accuracy
  predicts downstream gains better. Larger reward models keep higher reward
  variance during RL, which the authors read as resistance to reward
  hacking. No fitted law — [arXiv HTML](https://arxiv.org/html/2509.08826v1)
- Context scaling (8B reward model, FLUX): pointwise regressive 70.8,
  pointwise generative 71.6, pairwise with reference 73.0. Chain-of-thought
  fine-tuning lifts Seedream from 81.6 to 83.6 —
  [arXiv HTML](https://arxiv.org/html/2509.08826v1)

**UnifiedReward-Flex** (Wang, Zang, Jin et al., arXiv 2602.02380 v2,
2026-02-10, preprint)

- **[ABLATION, model size]** Table 6 at 2B/4B/8B/32B. GenAI-Bench Image:
  70.3 / 72.1 / 73.4 / 74.8. MMRB2 Image: 64.6 / 68.5 / 69.2 / 69.9.
  GenAI-Bench Video: 77.5 / 80.2 / 82.5 / 82.8. MJBench Video: 65.2 /
  67.8 / 72.0 / 71.3 — [arXiv HTML](https://arxiv.org/html/2602.02380)
- Authors: "consistent improvement", gains "smooth rather than abrupt",
  "smaller models already achieve competitive performance". In the data,
  8B→32B is flat or slightly worse on video —
  [arXiv HTML](https://arxiv.org/html/2602.02380)

**Other reward models**

- VisionReward (arXiv 2412.21059, AAAI) ablates the *number of
  fine-grained questions*, not model size. Preference accuracy "exhibits
  significant improvement as the question scale increases" (search snippet
  only) — [arXiv](https://arxiv.org/pdf/2412.21059)
- HPSv3 trained on 1.3M preference pairs. A 2026 paper argues that scaling
  preference pairs alone has not closed the visual-reasoning gap —
  [arXiv 2611.17585](https://arxiv.org/pdf/2611.17585)
- HPSv3++ (arXiv 2606.14657) is titled "Scaling Reward Models Across the
  Full Spectrum…". The snippet reports a 77.5% human win rate vs HPSv3 and
  more reward hacking under aggressive RL. Whether it contains a scaling
  curve was not verified —
  [arXiv HTML](https://arxiv.org/html/2606.14657)

**Adjacent fields**

- Learned image compression scaled from 68.5M to 1.0B parameters, with a
  **[EXPLICIT FIT]** power law L(N) = 0.7172·N^−0.0147 on Kodak. This is
  rate-distortion loss, not quality assessment —
  [arXiv 2508.09075](https://arxiv.org/pdf/2508.09075)
- A targeted search for "scaling law" + aesthetic/quality assessment
  (2026) returned only general multimodal scaling-law papers (data mixtures,
  arXiv 2610.14423; encoder-free pretraining, arXiv 2609.35457) and
  IAA dataset papers. None fits a scaling law for aesthetics —
  [arXiv 2610.14423](https://arxiv.org/abs/2610.14423)

### Inferences

- The reward-model literature is the nearest precedent. It treats
  "scaling" as monotonic-ish ablation tables, not fitted laws. It reports
  that held-out OOD accuracy tracks scale better than in-domain accuracy.
  This suggests an aesthetic scaling study should report OOD/cross-dataset
  SRCC as well as in-domain SRCC.

### Gaps

- Not checked: ImageReward, PickScore, HPSv2, MPS — for backbone or
  data-size ablations (**[UNVERIFIED]**).
- Not checked: VQA (video quality) scaling papers beyond LLaVA-Assessor.
- HPSv3++ full text not read.

## Q4. Inter-rater agreement and noise ceilings on IAA/IQA datasets

### Takeaway

KonIQ-10k is the only dataset where a split-half ceiling was verified
(SROCC 0.973). Its authors explicitly compared a model (0.918) against a
half-group MOS, so the "noise ceiling as upper bound" idea already exists
in IQA. For AVA, AADB, PARA, TAD66K, EVA, SPAQ and LIVE-itW, no ceiling was
verified within budget.

### Cited Findings

- KonIQ-10k (Hosu et al., TIP 2020): half-vs-half mean SROCC 0.973 over 200
  resamplings. Groups agree above 0.97 SROCC once each image has at least
  57 ratings — [arXiv](https://arxiv.org/html/1910.06180v2)
- KonCept512 vs MOS from a random half of raters: SROCC 0.918. The authors
  frame this as comparable to a group of judges, i.e. ceiling-referenced
  evaluation — [arXiv](https://arxiv.org/html/1910.06180v2)
- A face-IQA study reports about 0.90 self-consistency SRCC for KonIQ-10k
  and KonIQ++ (a different protocol) —
  [arXiv 2207.04904](https://arxiv.org/html/2207.04904.pdf)
- IISA-DB (arXiv 2502.06476) reports inter-group SRCC comparable to
  KonIQ-10k using 200 group pairs —
  [arXiv](https://arxiv.org/pdf/2502.06476)

### Inferences

- A split-half value is not a per-rater ceiling. To compare it with a
  model trained on k raters per image, apply a Spearman-Brown correction.
  This lets "number of raters" become a quantitative scaling axis with a
  known asymptote.
- Model SRCC on KonIQ (Q-Align about 0.94) is now close to the 0.973
  split-half ceiling. Further data or model scaling on KonIQ is therefore
  expected to saturate for label-noise reasons, not capacity reasons.
- AVA SOTA SRCC is about 0.82 (Q-Align). If AVA's ceiling is similar to
  KonIQ's, there is more headroom on aesthetics. This was **not verified**.

### Gaps

- AVA (about 210 votes per image), AADB, PARA, TAD66K, EVA, SPAQ and
  LIVE-itW split-half or ICC numbers were not found in this pass. They need
  a dedicated search of the original dataset papers.
- Whether any IAA paper (as opposed to IQA) normalizes model SRCC by a
  noise ceiling was not found.
- No paper was found that varies raters per image as an experimental
  scaling axis for model training.
