# Venues and reviewer taste for "Scaling laws for photo aesthetic assessment"

Research date: 2026-12-03. Notes in English; final report is Chinese.
Tool budget limited this pass to ~20 searches/fetches; OpenReview review
text itself could not be retrieved (see Gaps).

## Q1. Which domain-specific / downstream scaling-law papers got accepted (2024–2026), which were rejected, and what do reviewers criticise?

### Takeaway
Vertical scaling-law papers do get into top venues (ICLR oral, ICCV,
CVPR, NeurIPS main), but the accepted ones either train hundreds of
models or collect a large new dataset, and pair the fitted law with an
actionable recipe (data collection strategy, optimal hyperparameters,
data-mix choice). The methodological climate in 2025–2026 is
increasingly sceptical of downstream / narrow-metric power-law fits, and
there is a published finding that model-size scaling is "not evident"
for quality understanding with general LMMs — directly relevant to an
aesthetics scaling paper.

### Cited Findings
Accepted examples (verified venue):
- ICLR 2025 **Oral**: "Data Scaling Laws in Imitation Learning for
  Robotic Manipulation" (Lin, Hu et al.). Collected >40,000
  demonstrations, ran >15,000 real-robot rollouts; generalization follows
  a roughly power-law relation with number of environments and objects;
  paper also proposes a data-collection strategy (4 collectors, one
  afternoon -> ~90% success on two tasks in novel environments). —
  [ICLR oral page](https://iclr.cc/virtual/2025/oral/31769);
  [paper PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/88b7b2c896506daabc8d3fd587055167-Paper-Conference.pdf)
- ICCV 2025 (main): "Scaling Laws for Native Multimodal Models" (Shukor
  et al.). Fit over **457 trained models** with different architectures
  and data mixtures; loss modelled vs parameters and tokens; finds the
  share of image-caption data changes scaling exponents. —
  [CVF open access](https://openaccess.thecvf.com/content/ICCV2025/papers/Shukor_Scaling_Laws_for_Native_Multimodal_Models_ICCV_2025_paper.pdf)
- CVPR 2025 (main): "Towards Precise Scaling Laws for Video Diffusion
  Transformers" (Yin et al.). Shows video diffusion is more sensitive to
  LR and batch size than LMs and proposes a law for optimal
  hyperparameters for any model size / compute budget (actionable
  output). —
  [CVF open access](https://openaccess.thecvf.com/content/CVPR2025/html/Yin_Towards_Precise_Scaling_Laws_for_Video_Diffusion_Transformers_CVPR_2025_paper.html)
- NeurIPS 2024 (main): "Scaling Law for Time Series Forecasting" (Shi,
  Ma, Ma, Li). Proposes a *theory* explaining seemingly abnormal scaling
  behaviour, then validates across datasets vs dataset size and model
  complexity. —
  [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/97c2f0fac182353062d304d0322ae285-Abstract.html)
- CVPR 2025 **Workshop** (WAD, not main): "Data Scaling Laws for
  End-to-End Autonomous Driving" (Naumann et al.). Data 16 -> 8,192
  hours (~2.7 orders of magnitude); model only 18.4M -> 31.5M params;
  roughly log-linear gains. Narrow model range landed it at a workshop. —
  [CVF open access](https://openaccess.thecvf.com/content/CVPR2025W/WAD/papers/Naumann_Data_Scaling_Laws_for_End-to-End_Autonomous_Driving_CVPRW_2025_paper.pdf)
- ICLR 2025 (main): "(Mis)fitting: A Survey of Scaling Laws" — surveyed
  >50 scaling-law papers, 45 use power laws; "most under-report crucial
  details needed to reproduce their findings"; fitted form, training
  setup and optimiser choice can change conclusions; proposes a
  reporting checklist. A methodology paper at ICLR signals reviewers now
  look for fit-procedure rigour. —
  [arXiv 2502.18969](https://arxiv.org/abs/2502.18969)
- ICLR 2025 submission (OpenReview PDF) on downstream scaling: proposes
  a perplexity -> downstream power law, but authors themselves note
  downstream predictions are "significantly more noisy" and leave
  accurate per-task prediction to future work. —
  [OpenReview PDF](https://openreview.net/pdf/d156fc6d0139089cea16acc6dea9cfdecf1f2527.pdf)

Critical / sceptical literature reviewers are likely to cite:
- "Scaling Laws Are Unreliable for Downstream Tasks: A Reality Check"
  (Findings of EMNLP 2025). —
  [arXiv 2507.00885](https://arxiv.org/pdf/2507.00885)
- Power-law scaling laws often do not suit narrower, task-specific
  metrics, which can show inflection points or non-monotonic behaviour
  (from "Foundational Challenges in Assuring Alignment and Safety of
  LLMs"). — [arXiv 2404.09932](https://arxiv.org/pdf/2404.09932)
- "Scaling Laws Do Not Scale" (Diaz & Madaio): scaling assumptions break
  down for heterogeneous populations — relevant because aesthetic taste
  is subjective/heterogeneous. — [arXiv 2307.03201](https://arxiv.org/pdf/2307.03201)
- 2026 arXiv follow-ups on fitting fragility: "Ambiguous Fits: The
  Rashomon Effect and Challenges in Scaling Law Estimation" and
  "Domain-Aware Scaling Laws Uncover Data Synergy" (venue not
  verified). — [arXiv 2610.34514](https://arxiv.org/pdf/2610.34514);
  [arXiv 2607.11052](https://arxiv.org/pdf/2607.11052)
- Directly in-domain: SJTU "Scaling-up Perceptual Video Quality
  Assessment" (2026) reports that for open-source general LMMs "the
  model-size scaling law is not evident in quality understanding
  tasks". (Venue not verified; PDF too large to fetch fully.) —
  [PDF](https://jhc.sjtu.edu.cn/~xiaohongliu/papers/2026scaleassessment.pdf)

### Inferences
- Recurring reviewer concerns to pre-empt (synthesised from the above
  critiques; not quoted from specific reviews): (1) too few model sizes
  / narrow parameter range (cf. Naumann 18M–32M -> workshop); (2) no
  held-out extrapolation check (fit on small, predict largest);
  (3) fit-procedure sensitivity — functional form, loss, optimiser,
  confidence intervals (the (Mis)fitting checklist); (4) downstream /
  bounded metrics (SRCC/PLCC are bounded in [-1,1] and saturate) are
  noisy and non-power-law; (5) "just curve fitting" with no
  explanation or actionable recipe; (6) narrow domain -> "why should ML
  community care".
- Accepted vertical papers share a pattern: a law **plus** a decision
  it enables (data-collection strategy, optimal LR/batch, data-mix
  choice) or a theory. A photo-aesthetics paper should output e.g.
  "how many labelled photos vs model size to reach X SRCC", label-noise
  ceiling (human agreement as irreducible loss), or LoRA vs head vs
  full-FT compute-optimal frontier.
- The SJTU VQA finding is double-edged: a reviewer may say "already
  known that model size does not scale for quality"; but it also
  motivates a careful study that separates pretrained-model size,
  fine-tune data size and annotation noise.
- Human inter-rater agreement as a natural irreducible-error term is a
  domain-specific hook that pure LM scaling papers lack.

### Gaps
- Could not retrieve actual OpenReview review text for a rejected
  vertical scaling-law paper (searches returned no forum pages with
  decisions). Reviewer concerns above are inferred from published
  critiques, not quoted reviews. Suggest manual OpenReview search
  (ICLR 2025/2026, venue filter "Submitted to ICLR", keyword "scaling
  law").
- Did not verify venues/scale for other candidates from background
  knowledge (e.g. scaling laws for downstream MT, dense retrieval,
  sequential recommendation, time-series foundation models, medical
  imaging, vision encoders in MLLMs, image compression, reward-model
  overoptimisation). Treat as unverified.
- No accepted paper found whose title is a scaling-law study for
  image quality or aesthetics at a main venue (search returned only
  "scale"-in-title IQA papers such as ICCV 2025 Image Intrinsic Scale
  Assessment). —
  [CVF](https://openaccess.thecvf.com/content/ICCV2025/papers/Hosu_Image_Intrinsic_Scale_Assessment_Bridging_the_Gap_Between_Quality_and_ICCV_2025_paper.pdf)

## Q2. What experimental scale did accepted vertical scaling papers use?

### Takeaway
Main-conference acceptances cluster at "hundreds of runs" or "a large
new dataset": 457 models (ICCV 2025), 40k demos + 15k real rollouts
(ICLR 2025 oral). A study with ~2–3 OOM of data but only a <2x model
range ended up at a CVPR workshop.

### Cited Findings
- ICCV 2025 native multimodal scaling: 457 trained models. —
  [CVF](https://openaccess.thecvf.com/content/ICCV2025/papers/Shukor_Scaling_Laws_for_Native_Multimodal_Models_ICCV_2025_paper.pdf)
- ICLR 2025 oral imitation-learning scaling: >40,000 demonstrations,
  >15,000 real-world rollouts, axes = environments, objects,
  demonstrations. — [ICLR](https://iclr.cc/virtual/2025/oral/31769)
- CVPR 2025 WAD workshop driving: data 16–8,192 h (~512x), models
  18.4M–31.5M (~1.7x). —
  [CVF](https://openaccess.thecvf.com/content/CVPR2025W/WAD/papers/Naumann_Data_Scaling_Laws_for_End-to-End_Autonomous_Driving_CVPRW_2025_paper.pdf)

### Inferences
- Practical bar for a main-venue aesthetics scaling paper: >=4–5 model
  sizes spanning >=1 OOM (e.g. 0.5B/1B/2B/4B/8B Qwen-VL family, plus
  CNN/ViT heads), data spanning >=2 OOM (e.g. 100 -> 10k+ labelled
  photos; current plan of 5k self-labelled is ~1.7 OOM from 100, so
  public sets like AVA ~250k would be needed to reach 3 OOM), multiple
  seeds, and a held-out extrapolation point.
- With an A10 (24 GB) budget, 7B–9B LoRA is feasible but a 457-run
  sweep is not; the paper would need to be framed as data/annotation
  scaling + small model sweep, which fits workshop or CVPR-with-strong-
  insight rather than ICML.

### Gaps
- GPU-hours for the above papers not extracted (PDFs not fully read).
- Did not find model counts for the CVPR 2025 video-DiT paper or the
  NeurIPS 2024 time-series paper.

## Q3. IQA/IAA presence at top venues (2024–2026); what kinds get in

### Takeaway
IQA/IAA is a small but steady presence: by one curated list, roughly
1 paper per venue in 2024–2025 at ICML/NeurIPS/ICCV and a jump to ~5 each
at ICLR 2026 and CVPR 2026, with 4 aesthetics-specific papers (3 at
CVPR 2026). Accepted types: MLLM scorers (Q-Align), RL/reasoning
scorers (VisualQuality-R1, Aes-R1/RAPO, Reasoning-as-Representation
oral), fine-grained aesthetics with ranking, and MLLM aesthetic
benchmarks. No scaling-law IQA/IAA paper found.

### Cited Findings
Counts from the curated Awesome-IQA list (curated, incomplete —
lower bound): CVPR 2025: 1 (Charm, aesthetics); CVPR 2026: 5 (incl.
Venus aesthetic-guidance MLLM benchmark, "Fine-grained Image Aesthetic
Assessment: Learning Discriminative Scores from Relative Ranks" (Oral),
ArtiMuse); ICCV 2025: 1; NeurIPS 2025: 1 (VisualQuality-R1,
Spotlight); ICML 2025: 1 (QMamba); ICML 2026: 0; ICLR 2025: 0;
ICLR 2026: 5 (AgenticIQA, Grounding-IQA, Panoptic Pairwise Distortion
Graph, Reasoning as Representation (Oral), Self-Evolving VLMs for IQA);
NeurIPS 2024: 1; ICML 2024: 1 (Q-Align). —
[Awesome-Image-Quality-Assessment](https://github.com/chaofengc/Awesome-Image-Quality-Assessment)
- Aes-R1 / RAPO ("Unlocking the Essence of Beauty: Advanced Aesthetic
  Reasoning with Relative-Absolute Policy Optimization") accepted at
  ICLR 2026; RL jointly optimising absolute score regression and
  relative ranking. —
  [ICLR 2026 proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/93397b489222f1e66a862f795fc32b96-Paper-Conference.pdf)
- "Reasoning as Representation" (ICLR 2026 oral per list): RL reasoning
  acts mainly as representation; matches reasoning models with <5% of
  params and inference time — an efficiency/"what actually matters"
  angle, close in spirit to a scaling analysis. —
  [arXiv 2510.11369](https://arxiv.org/pdf/2510.11369)
- Q-Insight: GRPO-based IQA (venue not verified here). —
  [alphaXiv 2503.22679](https://www.alphaxiv.org/abs/2503.22679)

### Inferences
- CVPR is the most aesthetics-friendly main venue (3 IAA papers in
  2026 incl. an oral); ICLR 2026 accepted RL/reasoning IQA; ICML has
  almost none -> ICML reviewers would judge the paper as a general
  scaling-science contribution, where a single narrow domain is weak.
- Rising "less reasoning / smaller model is enough" narrative at ICLR
  2026 makes a scaling study that quantifies *when* bigger VLMs stop
  helping for aesthetics timely.

### Gaps
- Curated list undercounts (e.g. it lists only 1 CVPR 2025 paper,
  whereas CVPR 2025 likely had more IQA papers such as DeQA-Score —
  not verified). Exact per-venue counts need a title-keyword scrape of
  CVF open access / OpenReview.
- NeurIPS 2025 Datasets & Benchmarks track IQA/IAA count not checked.

## Q4. Workshops (2026 and announced 2027) and archival status

### Takeaway
The natural workshop homes are CVPR NTIRE (has QA challenges, CVF
archival proceedings) and ICCV VQualA (QA challenges, ICCV workshop
proceedings). CVPR 2027 workshop decisions come 2026-12-22, so NTIRE
2027 / AI4CC 2027 calls are not yet public. NeurIPS 2026 has no scaling-
law or creative/aesthetics workshop; on-device workshops exist.

### Cited Findings
- CVPR 2027 workshop proposals: deadline Nov 4, 2026 AOE, decision
  Dec 22, 2026; via OpenReview; organisers limited to 3 workshops;
  challenge organisers should not require citing unrelated papers. —
  [CVPR 2027 Call for Workshops](https://cvpr.thecvf.com/Conferences/2027/CallForWorkshops)
- NTIRE 2026 (with CVPR 2026): paper deadline March 2026,
  challenge-paper deadline March 24, 2026; QA-related tracks included
  X-AIGC Quality Assessment and Professional IQA under the RAIM
  challenge. NTIRE 2027 call not found. —
  [visionlist CFP (search snippet)](http://visionscience.com/pipermail/visionlist_visionscience.com/2026/020723.html);
  NTIRE challenge reports e.g.
  [arXiv 2604.17669](https://arxiv.org/pdf/2604.17669)
- VQualA workshop at ICCV 2025: challenges on face IQA, SR content
  quality, short-video engagement, document IQA, AIGC video quality,
  LMM visual quality comparison; reports published in ICCV 2025
  Workshops proceedings. — [VQualA site](https://vquala.github.io);
  [CVF ICCV2025W VQualA](https://openaccess.thecvf.com/ICCV2025_workshops/VQualA);
  [challenge report arXiv 2509.09190](https://arxiv.org/html/2509.09190)
- CVPR 2025 WAD workshop accepted a data-scaling-law paper, showing CVPR
  workshops accept vertical scaling studies (archival in CVF). —
  [CVF](https://openaccess.thecvf.com/content/CVPR2025W/WAD/papers/Naumann_Data_Scaling_Laws_for_End-to-End_Autonomous_Driving_CVPRW_2025_paper.pdf)
- NeurIPS 2026: 102 workshops across Sydney (48), Paris (28), Atlanta
  (26), Dec 11–13, 2026; none titled on scaling laws or creative
  AI/aesthetics; relevant adjacent: "On-Device Intelligence: Foundation
  Models under Real-World Constraints" (Sydney), "LIGHT: Deployable
  Small Foundation Models" (Paris), "AXIOM: Foundations of Efficient
  Deep Learning" (Paris), "Transitioning from Pre-Training to
  Post-Training" (Sydney). These are past (Dec 2026). —
  [NeurIPS blog](https://blog.neurips.cc/2026/08/10/announcing-the-neurips-2026-workshops/)

### Inferences
- Best-fit workshop for 2027: NTIRE 2027 at CVPR 2027 (if renewed;
  it has run every year) — likely paper deadline ~March 2027
  (estimated from 2026). AI4CC at CVPR is plausible for a generative-
  reward angle but unverified.
- ICML 2027 workshops (Aug 5–6, 2027, Rio) — call typically ~3 months
  before; topics unknown. A "science of scaling" or "data-centric"
  workshop there would be the ML-side non-archival option.
- Non-archival workshops allow later resubmission to main venues;
  CVF workshop papers (NTIRE, VQualA, WAD) are archival, which counts
  as prior publication for CVPR/ICCV dual-submission rules.

### Gaps
- AI4CC (CVPR) and AI4VA (ECCV) 2026/2027 editions not verified; no
  search results.
- ECCV 2026 workshop list (quality / aesthetics) not checked.
- NeurIPS 2026 Datasets & Benchmarks deadlines not checked; NeurIPS
  2027 D&B unknown.

## Q5. Upcoming main-conference deadlines (as of 2026-12-03)

### Takeaway
CVPR 2027 (Nov 16, 2026) and ICLR 2027 (Sep 25, 2026) have already
passed. Next realistic targets: **ICML 2027 (abstract Jan 14, paper
Jan 22, 2027 — announced)**, ICCV 2027 (~early March 2027 —
estimated), NeurIPS 2027 (~May 2027 — estimated), CVPR 2028 (~Nov 2027
— estimated).

### Cited Findings
- **CVPR 2027 — announced, PASSED.** Enrollment Nov 10, 2026;
  submission Nov 16, 2026; supplementary Nov 23, 2026; reviews Jan 25,
  2027; rebuttal Jan 25–Feb 1; decisions Feb 25, 2027; authors must
  review if invited; LLM policy "being finalized". —
  [CVPR 2027 CFP](https://cvpr.thecvf.com/Conferences/2027/CallForPapers)
- **ICLR 2027 — announced, PASSED.** Abstract Sep 18, 2026; paper
  Sep 25, 2026; reviews Nov 5; decisions Dec 16, 2026; main conf Apr
  26–28, workshops Apr 29–30, 2027. Note: the author-guidelines page
  reportedly lists conflicting dates (Sep 11 / Sep 16). —
  [ICLR 2027 Dates](https://www.iclr.cc/Conferences/2027/Dates)
- **ICML 2027 — announced.** Rio de Janeiro (Riocentro), Jul 31–Aug 6,
  2027 (main conf Aug 2–4; workshops Aug 5–6). Submission site opens
  Jan 8, abstract Jan 14, full paper Jan 22, 2027 (AOE); two-stage
  review with first-stage rejection Feb 23, 2027; final notification
  May 3, 2027; quota of <=20 submissions per author. —
  [ICML 2027 CFP](https://icml.cc/Conferences/2027/CallForPapers);
  [ICML 2027 Dates](https://icml.cc/Conferences/2027/Dates)
- **ICCV 2027 — estimated.** Hong Kong, Oct 2–8, 2027; trackers give
  paper deadline ~Mar 5 or Mar 8, 2027; no CVF CFP yet. —
  [trybibby CV deadlines](https://trybibby.com/conference-deadlines/cv);
  [paperrush tracker](https://awsaf49.github.io/paperrush/)
- **NeurIPS 2027 — estimated.** Official site lists only region
  (Europe) for 2027; aggregator gives abstract May 14 / paper May 21,
  2027 as indicative; NeurIPS 2026 was May 4 / May 6. —
  [NeurIPS future meetings](https://neurips.cc/Conferences/FutureMeetings);
  [OpenCurious NeurIPS 2027](https://www.opencurious.com/ai-conference-deadlines/neurips-2027);
  [NeurIPS 2026 dates](https://neurips.cc/Conferences/2026/Dates)

### Inferences
- ICML 2027 is ~7 weeks away; with first-stage desk/early rejection,
  a narrow-domain empirical paper without a broad ML lesson is at high
  risk of stage-1 rejection.
- ICCV 2027 (~March 2027) is the realistic first CV main-venue target
  given the self-annotated 5k dataset timeline; NTIRE 2027 (~March,
  estimated) is a parallel low-risk option but archival, so it blocks
  a same-content ICCV submission.
- CVPR 2028 (~Nov 2027, estimated) suits a version with full five-score
  annotations and multiple VLM sizes.

### Gaps
- ICCV 2027 and NeurIPS 2027 dates unofficial.
- ECCV next edition is 2028 (biennial); not checked.
