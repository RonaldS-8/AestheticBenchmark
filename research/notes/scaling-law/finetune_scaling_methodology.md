# Scaling-law methodology for fine-tuning / transfer / downstream tasks, with noisy subjective labels and annotation budgets

Scope note: notes target a downstream *regression* study (photo aesthetic
scores; ~5k self-annotated landscape images + public sets up to ~250k;
Qwen-VL 0.8B-9B with LoRA; small CNN/ViT heads). Verification level is
marked per item: "[fetched]" = details checked in this session from the
paper page; "[prior knowledge]" = well-known result cited from memory of
the paper, not re-fetched in this session (writer should treat numeric
details there as needing a spot check).

## Q1. Fine-tuning / transfer scaling laws: functional forms, fitting, number of points

### Takeaway
The fine-tuning literature converges on a saturating power law in
finetune-data size D_f with an additive floor E, joined to model size (or
pretraining data) either additively or multiplicatively
(L = A·X^-α·D_f^-β + E, Zhang et al. 2024); fits use Huber loss on
log-residuals with L-BFGS from an initialization grid, 3-7 points per axis
over 1-2 orders of magnitude, with the largest point held out to test
extrapolation. Downstream metrics (accuracy, BLEU) are predicted in a
second stage from loss via a monotone link, never fit directly with a
power law in N/D.

### Cited Findings

**Zhang et al., ICLR 2024 "When Scaling Meets LLM Finetuning" [fetched]**
- Multiplicative joint law: L̂(X, D_f) = A · X^(-α) · D_f^(-β) + E, where X is
  LLM size, pretraining data size, or PET parameter count; compared against
  additive L̂ = A/X^α + B/D_f^β + E and single-variable L̂(D_f) = A/D_f^β + E —
  [arXiv 2402.17193](https://arxiv.org/html/2402.17193)
- Metric modeled: token-level test perplexity; checkpoints chosen by dev PPL;
  BLEURT/RougeL reported separately and correlate with PPL — [arXiv 2402.17193](https://arxiv.org/html/2402.17193)
- Fitting: Huber loss δ = 0.001, L-BFGS, best of a grid of initializations
  (following Hoffmann et al.); parameters exponentiated (A = e^a, E = e^e);
  β and E fitted jointly across model-size and pretrain-size sweeps then
  frozen; each setting = 3 runs on different random data subsets, averaged —
  [arXiv 2402.17193](https://arxiv.org/html/2402.17193)
- Ranges: LLM sizes 1B, 2B, 4B, 8B, 16B (5 points, ~1.2 orders of
  magnitude); finetune data 100K-4.5M (En-De), 1M-25M (En-Zh), 100K-900K
  (MLSum); prompt/LoRA 8K-100K — [arXiv 2402.17193](https://arxiv.org/html/2402.17193)
- Extrapolation test: fit on 1B-8B, hold out 16B; report mean absolute
  deviation on fit (Δe) vs held-out (Δh). Multiplicative vs additive held-out
  error (En-De): LLM size 0.0048 vs 0.0079; pretrain size 0.0068 vs 0.0069;
  PET size 0.004 vs 0.005. Multiplicative is *not* uniformly better (MLSum
  0.014 vs 0.013), and extrapolation to 16B on En-Zh mismatched notably —
  [arXiv 2402.17193](https://arxiv.org/html/2402.17193)
- Fitted exponents (LoRA): α_model 0.36/0.31/0.11, β_data 0.081/0.025/0.03,
  α_PET ≈ -0.0017/0.0044/0.00022 (En-De/En-Zh/MLSum); FMT has the largest β
  on every task. PET parameter scaling (e.g. LoRA rank) is "generally
  ineffective"; finetuning benefits more from model scaling than from
  pretraining-data scaling — [arXiv 2402.17193](https://arxiv.org/html/2402.17193)
- Critical data size between methods: D_f^c = H·X^γ, H = (A1/A2)^(1/(β1-β2)),
  γ = (α2-α1)/(β1-β2); γ varies wildly across tasks with no clear pattern.
  Practical guidance: few thousand examples → PET; larger → LoRA; million
  scale → full FT — [arXiv 2402.17193](https://arxiv.org/html/2402.17193)

**Hernandez et al. 2021 "Scaling Laws for Transfer" [prior knowledge]**
- Defines "effective data transferred" D_T = (data a from-scratch model
  would need to reach the fine-tuned model's loss) − D_F, and fits
  D_T = k · (D_F)^α · (N)^β (text→Python, small-data regime); reported
  α ≈ 0.18, β ≈ 0.38 for English-text pretraining; pretraining acts as a
  multiplier on finetune data in the low-data regime; also reports
  "ossification" (pretraining can hurt small models when finetune data is
  large) — [arXiv 2102.01293](https://arxiv.org/abs/2102.01293)

**Lin et al., ICML 2024 "Selecting LLM to Fine-tune via Rectified Scaling
Law" [prior knowledge]**
- Observes a "pre-power phase" at small finetune sizes that a plain power
  law misses; rectified form L(D) = B/(D_l + D^β) + E where D_l is the
  "pre-learned data size" contributed by pretraining — [arXiv 2402.02314](https://arxiv.org/abs/2402.02314)

**Yang et al. 2025 "Scaling Laws for Data-Efficient Visual Transfer
Learning" [fetched]**
- Additive downstream laws for error and loss:
  E(D_p, M, D_f) = E∞ + D_p^-α/λ_p + M^-β/λ_m + D_f^-γ/λ_f, and the same form for
  cross-entropy L; distillation variant adds a teacher-size term
  M_t^-η/δ' — [arXiv 2504.13219](https://arxiv.org/html/2504.13219v1)
- Scale is small: DeiT 2.5M-38M params, 7 pretraining-subsample sizes
  (5%-100%), data 1K-1M; TinyImageNet / ImageNet100 / CIFAR-10/100 —
  [arXiv 2504.13219](https://arxiv.org/html/2504.13219v1)
- Methodological weaknesses visible in the paper: fitting procedure, number
  of points, and goodness of fit are not reported; fitted E∞ is ~1e-14 to
  1e-27 (i.e. degenerate floor); exponent outliers (CIFAR-10 α = 10.1, loss
  β'' = 25.4); "distillation boundary" D_p* is derived analytically but no
  numeric crossover is given; arXiv-only, no peer-reviewed venue listed —
  [arXiv 2504.13219](https://arxiv.org/html/2504.13219v1)

**Abnar et al. ICLR 2022 "Exploring the Limits of Large Scale Pre-training"
[prior knowledge]**
- >4,800 experiments (ViT, MLP-Mixer, ResNet; ~10M-10B params; JFT/IN21k
  upstream; 20+ downstream tasks, few-shot and fine-tune). Downstream
  accuracy saturates as upstream accuracy improves; fitted
  e_DS = k·(e_US)^a + c (power law in upstream error with a downstream floor
  c); improving upstream can hurt some downstream tasks — [arXiv 2110.02095](https://arxiv.org/abs/2110.02095)

**Zhai et al. CVPR 2022 "Scaling Vision Transformers" [prior knowledge]**
- Saturating power law in compute: E = a·(C + d)^(-b) + c, with c the
  irreducible error and d capturing the small-compute flattening; fitted on
  few-shot linear-probe and fine-tune error; up to ViT-G/14 (~2B params, 3B
  images); representation quality bottlenecked by model size, saturation
  at both ends of the curve — [arXiv 2106.04560](https://arxiv.org/abs/2106.04560)

**Downstream-metric scaling**
- Gadre et al. 2024 [fetched]: L(C, M) = E + (a·M^η + b·M^-η)·C^-η with
  C ≈ 6ND, M = D/N; fitted by Levenberg-Marquardt (SciPy). Link stage:
  Err(L) = ε − k·exp(−γL). 104 models, 0.011B-6.9B. Loss extrapolation error
  ≈0.7% from ~300× less compute; average top-1 error over 17 tasks
  predicted to 0.05%/3.6%; dropping the 1.4B model from the link fit raised
  the 6.9B error from 0.05% to 10.64% (link fit needs larger models than the
  loss fit) — [arXiv 2403.08540](https://arxiv.org/html/2403.08540)
- Gadre task selection: of 46 tasks, keep 17 where a 0.154B model gets
  ≥10 points above chance ("measuring signal, not noise"); per-task
  predictions are "significantly more noisy" (5%-26% relative error vs
  ~0.05% for the average) — [arXiv 2403.08540](https://arxiv.org/html/2403.08540)
- Isik et al. 2024 "Scaling Laws for Downstream Task Performance" (MT)
  [prior knowledge]: downstream cross-entropy follows L(D_p) = E + A/D_p^α;
  BLEU follows a log-law f(D_p) = (log(A·D_p^α))^β. With well-aligned
  pretrain/finetune distributions both improve monotonically; with
  misalignment, BLEU can fluctuate or degrade while cross-entropy keeps
  improving, so cross-entropy is not a reliable proxy for the task metric —
  [arXiv 2402.04177](https://arxiv.org/abs/2402.04177)
- Ruan et al. 2024 "Observational Scaling Laws" [prior knowledge]: no
  training; ~100 public models; benchmark score matrix is low-rank (a few
  principal "capability" components explain most variance); fit
  σ^-1(metric) = βᵀS + α with S = PCA scores; a cheap way to place many
  public model families on one axis — [arXiv 2405.10938](https://arxiv.org/abs/2405.10938)

**General fitting forms [prior knowledge unless noted]**
- Hestness et al.: three regions (small-data, power-law, irreducible
  error); architecture shifts the floor but not the exponent [fetched via
  Weng summary] — [arXiv 1712.00409](https://arxiv.org/abs/1712.00409); [Weng 2026](https://lilianweng.github.io/posts/2026-06-24-scaling-laws/)
- Separable form L = A/N^α + B/D^β + E (Rosenfeld; Chinchilla approach 3);
  Chinchilla fits Huber(δ=1e-3) on log residuals with L-BFGS [fetched via
  Weng summary] — [Weng 2026](https://lilianweng.github.io/posts/2026-06-24-scaling-laws/); [arXiv 2203.15556](https://arxiv.org/abs/2203.15556)
- Alabdulmohsin et al. NeurIPS 2022: estimator M4
  (ε_x − ε_∞)/(ε_0 − ε_x)^α = β·x^c handles both saturation ends; argues
  forms must be judged by *extrapolation* error, not in-range fit —
  [arXiv 2209.06640](https://arxiv.org/abs/2209.06640)
- Caballero et al. "Broken Neural Scaling Laws":
  y = a + b·x^-c0 · Π_i (1 + (x/d_i)^(1/f_i))^(-c_i f_i), piecewise power law
  with smooth breaks (captures pre-power and saturation phases; many free
  parameters → overfits small grids) — [arXiv 2210.14891](https://arxiv.org/abs/2210.14891)
- Choshen et al. 2024 "A Hitchhiker's Guide to Scaling Law Estimation"
  [fetched abstract]: 485 models, >1,000 fitted laws; fit on intermediate
  checkpoints (substantially improves accuracy); estimates most accurate
  from models near the target size; seed variability is significant, so
  several small models can beat one big one; scaling parameters borrowed
  across families can be combined with one in-family model — [arXiv 2410.11840](https://arxiv.org/abs/2410.11840)

### Inferences
- For our regression task, the natural "loss" is test MSE (or MAE) against
  the *mean* of the evaluation raters, and the natural primary form is
  MSE(N, D_f) = A·N^-α·D_f^-β + E (multiplicative, Zhang) vs
  A/N^α + B/D_f^β + E (additive), compared by held-out extrapolation error.
  SRCC/PLCC should be a second-stage link (e.g. logistic/exponential in MSE
  as in Gadre), not fitted directly in N or D.
- Qwen VL 0.8B/2B/4B/9B gives 4 model points over ~1.05 orders of
  magnitude — the same order as Zhang (5 points, 1.2 OOM) who still saw
  extrapolation mismatch at the top. Model-size exponents from this range
  are only credible with CIs and with the 9B point held out.
- Data axis: 1k → 250k is ~2.4 OOM (good), but it crosses a domain shift
  (public AVA-like data vs own landscape labels). Hernandez's "effective
  data transferred" framing (how many own-domain labels is 1 public label
  worth, as a function of model size) fits this setting better than pooling
  both into one D.
- Zhang's finding that PET-parameter scaling is nearly flat suggests LoRA
  rank should be a nuisance factor (fixed or briefly swept), not a main
  scaling axis.
- The rectified law (D_l pre-learned data) is directly relevant: at 1k-5k
  examples a strong VLM prior puts us in the pre-power phase; fitting a
  pure power law there will bias β.

### Gaps
- Could not verify exact Hernandez/Isik/Ruan coefficients this session.
- No fine-tuning scaling paper found that targets a continuous regression
  head with correlation metrics (aesthetics/IQA); closest analogues are
  classification error and perplexity.

## Q2. Pitfalls: bounded metrics, emergence/saturation, OOM needed, uncertainty, extrapolation, critiques

### Takeaway
Fit in an unbounded, smooth loss; tie bounded metrics through a fitted
link; tune per scale; report bootstrap CIs and held-out extrapolation error;
and expect that a substantial fraction of downstream settings do not scale
smoothly at all (only 39% of tasks in one re-analysis), so the study must
pre-commit to verifying, not assuming, a law.

### Cited Findings
- Lourie, Hu & Cho (EMNLP Findings 2025): re-analysing the 46 tasks of Gadre
  et al., only 18 (39%) show smooth predictable improvement; others are
  inverse, non-monotonic, noisy, trendless, or "breakthrough". Changing the
  validation corpus (C4 vs code) flips which pretraining corpus looks better.
  Conclusion: investigators must verify scaling laws in their own setting —
  [arXiv 2507.00885](https://arxiv.org/abs/2507.00885v2); [ACL Anthology](https://preview.aclanthology.org/dashboard/2025.findings-emnlp.877)
- Besiroglu et al. 2024 (Chinchilla replication): Approach-3 fit in
  Hoffmann et al. was inconsistent with Approaches 1-2; reported CIs
  implausibly narrow; causes included averaging rather than summing Huber
  terms (premature L-BFGS-B termination) and rounding α, β to two digits
  (distorting A, B) — [arXiv 2404.10102](https://arxiv.org/abs/2404.10102); summary in [Weng 2026](https://lilianweng.github.io/posts/2026-06-24-scaling-laws/)
- Fit-region sensitivity: fitting only small, only medium, or all models
  gives different apparent laws; architecture, optimizer, schedule and data
  mix must stay fixed and all configs well tuned — [Weng 2026](https://lilianweng.github.io/posts/2026-06-24-scaling-laws/)
- Porian et al. NeurIPS 2024 "Resolving Discrepancies in Compute-Optimal
  Scaling" [prior knowledge]: Kaplan vs Chinchilla gap explained by
  last-layer compute accounting, warmup length, and scale-dependent
  optimizer tuning (incl. AdamW β2 at small batch); with per-scale tuning the
  laws agree — [arXiv 2406.19146](https://arxiv.org/abs/2406.19146)
- Schaeffer et al. NeurIPS 2023 [prior knowledge]: "emergence" largely
  produced by nonlinear/discontinuous metrics; smooth metrics on the same
  models show smooth scaling — [arXiv 2304.15004](https://arxiv.org/abs/2304.15004)
- Schaeffer et al. 2024 [prior knowledge]: downstream predictability
  degrades through the chain loss → p(correct) → accuracy, because the
  metric depends on probability mass on specific incorrect options —
  [arXiv 2406.04391](https://arxiv.org/abs/2406.04391)
- Gadre: link fits (loss → error) need larger models than loss fits; per-
  task predictions are far noisier than averages; tasks near chance are
  excluded — [arXiv 2403.08540](https://arxiv.org/html/2403.08540)
- Choshen et al.: seed variance is significant; intermediate checkpoints
  help; nearby-size models predict best — [arXiv 2410.11840](https://arxiv.org/abs/2410.11840)
- Zhang et al.: even with 5 sizes, extrapolating one step (8B→16B) showed
  notable mismatch on one task; additive vs multiplicative differences in
  held-out error are small (1e-3 level) — [arXiv 2402.17193](https://arxiv.org/html/2402.17193)
- Yang et al. 2025 (vision transfer) illustrates failure modes reviewers
  flag: degenerate E∞ (~1e-14), unreported fit procedure, implausible
  exponents — [arXiv 2504.13219](https://arxiv.org/html/2504.13219v1)
- Isik et al.: under pretrain/finetune misalignment, task metric can move
  opposite to cross-entropy — [arXiv 2402.04177](https://arxiv.org/abs/2402.04177)

### Inferences
- Orders of magnitude: published fine-tuning laws use ~1-2.5 OOM per axis
  with 3-7 points; anything below ~1 OOM should be called a "trend" not a
  "law". For us: data 1k→250k (5-8 log-spaced points, ≥3 random subsets
  each) is defensible; model size 0.8B→9B is borderline and needs CIs.
- SRCC/PLCC are bounded (≤ reliability ceiling, see Q3) and saturate; fit
  MSE first, then map MSE→SRCC with a fitted monotone link, and report
  whether the link holds on held-out points.
- Uncertainty recipe reviewers will expect: (i) Huber on log residuals,
  summed not averaged; (ii) multi-start L-BFGS (grid over exponents and
  log-amplitudes); (iii) nonparametric bootstrap over runs/seeds/data
  subsets → CIs for α, β, E; (iv) leave-largest-out extrapolation error vs
  in-range error; (v) compare ≥2 functional forms (with/without
  interaction, with/without D_l offset) by held-out error, not R².
- Per-scale hyperparameter tuning (LoRA LR, epochs/early stopping) is
  mandatory — Porian shows untuned scale-dependent optimizers manufacture
  spurious exponents. With small D_f, number of epochs must scale with D_f
  (fixed steps would confound data and compute).
- Report explicitly which settings did *not* scale smoothly (Lourie);
  this pre-empts the most common 2025-26 reviewer objection.

### Gaps
- Porian/Schaeffer details taken from prior knowledge, not re-fetched.
- No consensus quantitative rule (e.g. "N points per parameter") for the
  minimum design; Choshen gives qualitative guidance only in the abstract.

## Q3. Noisy labels, irreducible loss, subjective ceilings, reward-model scaling

### Takeaway
Theory and practice agree that label noise mainly sets the additive floor
E (for squared loss, E ≈ label-noise variance), with weaker and model-
dependent evidence that it can also change exponents. For subjective
tasks the measurable ceiling is inter-rater reliability, which gives an
*independent* estimate of E — the strongest credibility lever available.
Reward/preference-model scaling papers show clean trends on objective or
adversarial metrics but weak or absent trends on subjective ones.

### Cited Findings
- Functional-scaling-law theory: irreducible risk = σ²/2 arising from label
  noise; model-size exponent depends only on intrinsic task difficulty (not
  on noise) in that model (snippet-level, not fully read) — [arXiv 2509.19189](https://arxiv.org/html/2509.19189v1)
- Meta-scaling (2026): models corruption with a type-dependent parameter
  (ν = 1 additive noise, ν = 2 label noise), i.e. noise may move both the
  exponent and the floor (snippet-level) — [arXiv 2605.07546](https://arxiv.org/html/2605.07546v1)
- Maloney et al. solvable model: test loss decomposes into a signal term
  and a label-noise term; loss quadratic in label noise (linear regression
  setting) — [arXiv 2210.16859](https://arxiv.org/pdf/2210.16859)
- Scaling-collapse paper notes CE with non-negligible irreducible loss is
  analogous to regression with label noise; left open — [arXiv 2507.02119](https://arxiv.org/html/2507.02119v1)
- Hestness: final plateau = irreducible error region — [arXiv 1712.00409](https://arxiv.org/abs/1712.00409)
- Gordon et al. CHI 2021 "Disagreement Deconvolution" [prior knowledge]:
  standard metrics on aggregated labels overstate performance on subjective
  tasks; they propose metrics against the distribution of individual
  raters' labels — [ACM DL](https://dl.acm.org/doi/10.1145/3411764.3445423)
- Uma et al. JAIR 2021 "Learning from Disagreement: A Survey" [prior
  knowledge]: soft-label / distribution training and evaluation for
  disagreement-heavy tasks — [JAIR](https://www.jair.org/index.php/jair/article/view/12752)
- Peterson et al. ICCV 2019 (CIFAR-10H) [prior knowledge]: training on human
  label distributions improves generalization and robustness vs hard
  labels — [arXiv 1908.07086](https://arxiv.org/abs/1908.07086)
- Gao, Schulman & Hilton ICML 2023 [prior knowledge]: with d = sqrt(KL(π‖π0)),
  gold reward under best-of-n R_bon(d) = d(α_bon − β_bon·d); under RL
  R_RL(d) = d(α_RL − β_RL·log d); coefficients vary smoothly with proxy RM
  size (≈3M-3B, synthetic 6B gold RM) and RM data size — [arXiv 2210.10760](https://arxiv.org/abs/2210.10760)
- Aouad, El Gadarri & Farias (Sep 2026, arXiv only): gold performance
  scales as Θ(sqrt(min{log M, K})) in number of comparisons M and KL budget
  K; R² 97-99%; claimed robust across preference-noise levels and proxy RM
  sizes 0.6B-4B (70B gold labeler); how noise enters the form not stated in
  abstract — [arXiv 2609.38526](https://arxiv.org/abs/2609.38526)
- WorldPM (Qwen team, May 2025): preference modeling up to 15M pairs and
  1.5B-72B models; adversarial metrics improve with data and model size,
  objective-knowledge metrics show emergent behaviour — [HF papers 2505.10527](https://huggingface.co/papers/2505.10527).
  [prior knowledge, needs check] its abstract also reports that subjective
  metrics show no clear scaling trend.
- Nemotron-Cascade RMs (7B-72B Qwen2.5): RM quality rises with size, larger
  models more robust to stylistic artifacts — [arXiv 2512.13607](https://arxiv.org/pdf/2512.13607)
- Data-centric RLHF study: on RewardBench, larger preference datasets do not
  improve most tasks — [arXiv 2409.09603](https://arxiv.org/pdf/2409.09603)
- "Does RLHF Scale?": prompt diversity matters more than response
  diversity; more diverse data helps RMs — [arXiv 2412.06000](https://arxiv.org/html/2412.06000v1)

### Inferences
- For MSE against observed scores, E[(ŷ − y_obs)²] = E[(ŷ − μ)²] + σ²_r/k,
  where μ is the population-mean score, σ²_r the per-rater noise variance
  and k raters averaged per eval item (standard decomposition). So the
  fitted floor E on the eval set should match σ²_r/k plus a small model-
  bias term. Measuring σ²_r from the 200-image calibration set and the
  multi-rater eval set gives an *a priori* E to compare with the fitted E —
  a falsifiable check that would impress reviewers.
- Correlation ceiling: by classical test theory (Spearman attenuation;
  Spearman-Brown ρ_k = kρ_1/(1 + (k−1)ρ_1)), the max achievable PLCC against
  a k-rater mean is ≈ sqrt(ρ_k). Report SRCC both raw and as a fraction of
  this ceiling; report a "human vs human" split-half baseline.
- If the target is subjective, WorldPM-style "no scaling on subjective
  metrics" is a plausible null result; the study should be designed so that
  "the curve hits the human ceiling early" is a publishable outcome.
- If the aesthetic score is later used for selection (best-of-N photo
  picking, or as a reward for generation), Gao-style overoptimization
  curves are the relevant extension; not needed for the first study.

### Gaps
- No paper found that empirically fits E as a function of measured
  inter-rater noise for a subjective regression task; this is a gap our
  study could fill.
- 2605.07546 and 2509.19189 seen only as search snippets.
- WorldPM subjective-metric claim not re-verified this session.

## Q4. Annotation budget: more items × one rater vs fewer items × many raters

### Takeaway
Classic and recent results mostly favour *more unique items with single
labels for training* once rater quality is above a threshold or the model
is expressive, and *more unique items for evaluation* as well
(Dorner & Hardt), with repeated labels paying off mainly for low-quality
raters, low-capacity learners, or when the eval target is the label
distribution. No paper gives a proper scaling law over (items, raters per
item); the trade-off has been studied by simulation or theory.

### Cited Findings
- Sheng, Provost & Ipeirotis KDD 2008 "Get another label?" [prior
  knowledge; report version fetched in search]: repeated labeling can
  improve label and model quality, but not always; most useful when labels
  are noisy; strategies include round-robin relabeling and selective
  relabeling of uncertain items — [Ipeirotis et al. tech report](https://archive.nyu.edu/bitstream/2451/29799/2/CeDER-10-03.pdf)
- Lin, Mausam & Weld AAAI 2014 "To re(label), or not to re(label)" [prior
  knowledge]: relabeling helps most when workers are inaccurate and the
  learner has low expressiveness (strong inductive bias); for expressive
  learners and decent workers, unilabeling (more items) wins — [AAAI 2014](https://ojs.aaai.org/index.php/AAAI/article/view/8865)
- Khetan, Lipton & Anandkumar ICLR 2018 "Learning from noisy singly-labeled
  data" [prior knowledge]: under a fixed budget it is better to label more
  examples once (with worker-quality modelling) than to collect redundant
  labels, when worker quality exceeds a threshold — [arXiv 1712.04577](https://arxiv.org/abs/1712.04577)
- Dorner & Hardt ICML 2024 "Don't Label Twice": for comparing classifiers on
  a budget, maximizing unique test points beats higher-quality labels per
  point — [summary](https://lacuna.tiptreesystems.com/work/dont-label-twice-quantity-beats-quality-when-comparing-binary-classifiers-on-a/wrk_a53d86e00d984adee686d5b4070ed9ed); [arXiv 2402.02249](https://arxiv.org/abs/2402.02249)
- Kadasi & Singh EMNLP Findings 2023: simulated fixed-budget datasets; the
  split between items and labels per item changes results; no fixed optimum
  — [arXiv 2310.14572](https://arxiv.org/html/2310.14572)
- Golazizian et al. EMNLP Findings 2024: few-shot annotator adaptation
  models individual perspectives at ~25% of typical budget — [ACL Anthology](https://aclanthology.org/2024.findings-emnlp.199/)
- Annotator-centric active learning: choosing *which annotators* label an
  item matters as much as choosing items; more heterogeneous raters need a
  larger pool — [arXiv 2404.15720](https://arxiv.org/html/2404.15720v4)
- Object detection with repeated labels: repeats help most at tight budgets;
  loss from skipping multi-annotator methods was marginal — [arXiv 2309.09742](https://arxiv.org/html/2309.09742)
- 2026 "Deep Active Re-Labeling": per-pass error falls under a Poisson-style
  model, first-order, ignores correlated rater bias (snippet only) —
  [arXiv 2606.08718](https://arxiv.org/html/2606.08718)
- 2026 environmental-vision study fits accuracy vs log(label count) as a
  concave curve, diminishing returns per doubling (snippet only) —
  [arXiv 2611.18706](https://arxiv.org/pdf/2611.18706)
- Practitioner heuristic (not peer reviewed): 1 rater for clear tasks, 3 for
  moderate, ≥5 for highly subjective — [Potato guide](https://www.potatoannotator.com/docs/guides/how-many-annotators)

### Inferences
- Toy model to turn this into a scaling-law treatment: with N items and k
  raters each (budget B = N·k), train-label noise variance σ²_r/k. For a
  roughly linear head the variance term scales ~σ²_r·d_eff/(N·k) (depends
  only on B), while the bias/approximation term A/N^β falls only with N.
  Prediction: for fixed B, k = 1 dominates unless rater noise is large
  relative to the bias term — consistent with Lin/Khetan. Proposed law to
  fit: MSE(N, k) = A·N^-β + C·σ²_r/(N·k)^γ + E_eval, test with a 2D grid
  (N ∈ log-spaced, k ∈ {1, 2, 3, 5} from the calibration/multi-rated pool).
- Evaluation side: eval labels should be multi-rated (to shrink σ²_r/k in
  the eval floor and stabilise SRCC), but Dorner & Hardt suggest not over-
  investing in raters per eval item vs more eval items when the goal is
  model *ranking*. A 200-image eval set limits SRCC precision (SE of SRCC
  at n = 200 is roughly 0.05), which bounds how small an effect the study
  can resolve — report bootstrap CIs on eval SRCC.
- Public large datasets with many votes per image (e.g. AVA-style vote
  distributions) let us simulate k = 1…K by subsampling votes per image —
  a cheap way to fit the (N, k) surface without new annotation.

### Gaps
- No found paper fits a scaling law over (items, raters per item) for a
  regression target; Lin/Khetan/Sheng details from prior knowledge.
- Exact AVA vote counts per image not verified this session.

## Q5. Data-quality / data-mix / data-constrained scaling to adapt

### Takeaway
Three adaptable ideas: (i) Muennighoff's "effective data" under repetition
for our small, multi-epoch own-domain set; (ii) Sorscher's result that
good pruning can beat power-law scaling, with the best pruning policy
flipping with dataset size; (iii) quality-quantity trade-offs that depend
on compute/repetition (Goyal et al.).

### Cited Findings
- Muennighoff et al. NeurIPS 2023: D' = U_D + U_D·R*_D·(1 − exp(−R_D/R*_D)),
  D = U_D·(1 + R_D); repeated data decays in value exponentially; same form
  for excess parameters with R*_N < R*_D [fetched via Weng] — [arXiv 2305.16264](https://arxiv.org/abs/2305.16264); [Weng 2026](https://lilianweng.github.io/posts/2026-06-24-scaling-laws/)
- [prior knowledge] Muennighoff: up to ~4 epochs ≈ as good as unique data;
  value near zero beyond ~16 epochs — [arXiv 2305.16264](https://arxiv.org/abs/2305.16264)
- Lovelace et al. 2026: explicit repetition penalty P·R_D^δ·(N/U_D)^κ; weight
  decay reduces it; Muennighoff underestimates loss for late-diverging runs
  — [arXiv 2605.01640](https://arxiv.org/abs/2605.01640) (via [Weng 2026](https://lilianweng.github.io/posts/2026-06-24-scaling-laws/))
- Sorscher et al. NeurIPS 2022 [prior knowledge]: with a good pruning metric,
  error can fall faster than a power law (toward exponential) in pruned
  dataset size; keep easy examples when data is scarce, hard examples when
  abundant; a self-supervised prototype metric works on ImageNet — [arXiv 2206.14486](https://arxiv.org/abs/2206.14486)
- Goyal et al. CVPR 2024 "Scaling Laws for Data Filtering — Data Curation
  Cannot be Compute Agnostic" [prior knowledge]: high-quality data loses
  utility with repetition; the best filter depends on compute budget —
  [arXiv 2404.07177](https://arxiv.org/abs/2404.07177)
- Hernandez et al. 2022 report double descent when repeated data is
  emphasized [fetched via Weng] — [arXiv 2205.10487](https://arxiv.org/abs/2205.10487)

### Inferences
- Our own-domain set (5k) will be trained for many epochs; fitting D_f as
  "unique images" without an epoch/repetition term will confound data and
  compute. Either fix early-stopping by validation or include Muennighoff's
  D' correction.
- Data mix (public 250k + own 5k): treat public data as pretraining-like
  D_p in the additive/multiplicative law (Yang/Zhang style) or as
  effective transferred data (Hernandez); fit the "exchange rate" between
  public and own labels as a function of model size.
- Sorscher's size-dependent pruning rule maps onto active selection of
  which images to annotate next (easy/typical first at 1k-5k).

### Gaps
- No data-mix scaling paper found specific to vision regression/aesthetics.

## Cross-cutting: what makes a vertical-domain scaling study credible to ICML/CVPR reviewers (inference, built from the above)

- Pre-registered design: axes, ranges, functional forms, and the held-out
  extrapolation points fixed before running (answers Lourie's critique).
- ≥2 OOM on the data axis, 5-8 log-spaced points, ≥3 random subsets/seeds
  per point (Zhang used 3); model axis with all available sizes
  (0.8B-9B) plus a non-Qwen family or the CNN/ViT heads as a second family
  (Choshen: cross-family parameters).
- Per-scale hyperparameter tuning and early stopping (Porian).
- Fit in MSE (unbounded); Huber-on-log residuals, summed; multi-start
  L-BFGS; bootstrap CIs; compare additive vs multiplicative vs rectified
  (D_l) forms by *held-out* error (Alabdulmohsin, Zhang, Besiroglu).
- Two-stage MSE → SRCC/PLCC link, validated on held-out sizes (Gadre).
- Independent estimate of the floor E from inter-rater noise, and SRCC
  reported relative to the human reliability ceiling (Q3 inference).
- A budget experiment over (items, raters per item) using vote subsampling
  on public multi-vote datasets — the most novel, publishable piece (Q4).
- Honest reporting of non-scaling cases and of the regime (pre-power,
  power, saturation) each setting is in (Lin rectified law; Hestness).
- Release of all runs/losses for refitting (Choshen, Besiroglu precedents).
