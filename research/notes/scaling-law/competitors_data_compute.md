# Competitors, Public Datasets, and Compute for an IAA Scaling-Law Study

Research date: 2026-12-03. Items marked **[unverified]** come from the
researcher's background knowledge and were not confirmed against a
primary source during this session. URLs are kept even when they make
a line long.

## (a) Who might scoop this, and how fast?

### Takeaway

No paper in this search fits a scaling law (model size x data size x
raters per image) for image aesthetic assessment (IAA) or IQA. The
nearest work treats scale as a dataset-building slogan. Q-Future/SJTU
run "Scaling-up VQA" (2025) and LLaVA-Assessor (2026) with data
sweeps. The reward-model side has RewardDance (ByteDance Seed, 2025),
which scales reward-model size up to 26B for generation. The
raters-per-image axis looks least crowded. A dedicated
"scaling laws for IAA" paper could still come from Q-Future within
months: they have the data pipelines and publish on a 1–3 month
cadence.

### Cited Findings

**Explicit scaling work in quality, aesthetics, and reward modeling**

- **Scaling-up Perceptual Video Quality Assessment** (arXiv 2505.22543,
  28 May 2025). Authors: Jia, Zicheng Zhang, ..., Haoning Wu, ...,
  Guangtao Zhai, Xiongkuo Min (SJTU / Q-Future group).
  - It builds OmniVQA-Chat-400K, called the largest instruction set in
    VQA, plus OmniVQA-MOS-20K and the OmniVQA-FG benchmark.
  - It scales data only. The abstract describes no fitted scaling law
    and no model-size sweep.
  - Its motivation: in VQA, "the potential of scaling law remains
    unprecedented" because labeled data is scarce.
  - [arXiv](https://arxiv.org/abs/2505.22543)
- **LLaVA-Assessor** (arXiv 2609.26205, v1 dated 11 Aug 2026). Authors:
  Jia, Zicheng Zhang, Qian, Zhai, Min.
  - It is an all-in-one image and video quality LMM ("GIGA" variant)
    trained on data from a "machine-synthesis-dominated data expansion
    pipeline". [arXiv](https://arxiv.org/abs/2609.26205)
  - A search snippet says it sweeps training data from 20K to 100K and
    finds image-quality interpreting saturates earlier than video.
    [arXiv html](https://arxiv.org/html/2609.26205)
  - Not checked in full text: whether it fits a law or varies model
    size.
- **RewardDance: Reward Scaling in Visual Generation** (arXiv
  2509.08826, Sep 2025, ByteDance Seed).
  - It scales VLM reward models up to 26B parameters, plus "context
    scaling" (instructions, reference examples, chain of thought).
  - It reports that generation quality tracks reward-model size and
    that larger reward models reduce reward hacking.
  - It covers preference rewards for generation, not photo-aesthetic
    regression, and does not vary data size or raters.
  - [arXiv](https://arxiv.org/abs/2509.08826)
- **Follow-Your-Preference** (arXiv 2509.23082) reports consistent
  trends in candidate scaling and sample scaling of preference data for
  inpainting. Biases in HPSv2 cause reward hacking.
  [arXiv](https://arxiv.org/html/2509.23082v1)
- **AesTest** (arXiv 2511.06360, Nov 2025; Wang, Huang, ..., Xin Jin).
  - A benchmark of aesthetic perception and production.
    [arXiv](https://arxiv.org/abs/2511.06360)
  - A search summary says it reports scale effects that are clear on
    Perception and Appreciation and weak on Creation and Photography.
    The abstract page did not confirm this, so treat it as
    **[unverified]**.
- **Scaling Up Personalized IAA via Task Vector Customization** (arXiv
  2407.07176, 2024). Here "scaling" means reusing GIAA and IQA
  databases for personalization, not a scaling law.
  [arXiv](https://arxiv.org/pdf/2407.07176)
- **Exploring Instruction Data Quality for Explainable IQA** (arXiv
  2510.03880, 2025). A 5% subset of Q-Instruct roughly matches
  full-data fine-tuning. Data size is not the bottleneck past a small
  curated set, which is useful context for a data-scaling axis.
  [arXiv](https://arxiv.org/html/2510.03880)
- **MedQ-Engine** (arXiv 2603.19863, 2026). Its 7B/8B models beat
  32B/72B and closed models on medical IQA, which suggests data curation
  can offset model size. [arXiv](https://arxiv.org/html/2603.19863)
- General multimodal scaling: "Scaling Laws for Native Multimodal
  Models" (Shukor et al., ICCV 2025) fits power laws for pretraining,
  not for downstream assessment.
  [arXiv](https://arxiv.org/html/2504.07951v4)

**Large-scale aesthetic and quality data releases, 2025–2026**

- **PhotoCritique / PhotoEye** (arXiv 2509.18582; Qi, Handong Zhao,
  Jing Shi, Simon Jenni, ..., Scott Cohen, Sheng Li; Adobe-linked
  authors; CVPR 2025 per the arXiv journal-ref).
  - Mined from photographer discussions. [arXiv](https://arxiv.org/abs/2509.18582)
  - A search summary gives about 450K images and 2.63M instruction
    pairs, around 20x prior datasets. The abstract page gives no
    counts. [arXiv html](https://arxiv.org/html/2509.18582v2)
- **ArtiMuse / ArtiMuse-10K** (arXiv 2507.14533, Jul 2025; Shuo Cao,
  ..., Yu Qiao, Yihao Liu; Shanghai AI Lab-linked authors).
  - 10,000 images in 5 main categories and 15 subcategories, with an
    8-dimension attribute analysis and a holistic score from experts.
  - The abstract gives no license and no expert count. The GitHub URL
    tried (thu-nics/ArtiMuse) returned 404.
  - [arXiv](https://arxiv.org/abs/2507.14533)
- **HumanAesExpert** (arXiv 2503.23907, 2025) is a foundation model for
  human-image aesthetics. [arXiv](https://arxiv.org/html/2503.23907v1)
- **HPSv3 / HPDv3** (ICCV 2025; MizzenAI / ModelTC).
  - 1.08M text-image pairs and 1.17M annotated pairwise comparisons,
    mixing real photos with generated images.
  - VLM backbone with an uncertainty-aware ranking loss. Training code
    and weights were released in Aug 2025.
  - Sources disagree on the backbone: PyPI says Qwen2-VL, the HF card
    says Qwen2.5-7B-Instruct.
  - [arXiv](https://arxiv.org/html/2508.03789v1),
    [GitHub](https://github.com/ModelTC/HPSv3)
- **VisionReward** (arXiv 2412.21059, AAAI).
  - 81K samples and 5.0M binary annotations. Images: 5 dimensions,
    18 sub-dimensions, 61 checklist questions.
  - Image training split: 40,743 images and 97,680 judgment questions.
  - The Zhipu/THUDM affiliation was not confirmed in this search.
  - [arXiv](https://arxiv.org/html/2412.21059v3)
- **RAD / ArtQuant**: about 70K refined aesthetic descriptions for art.
  **AesGuide** (Feb 2026): 10,748 photos with scores, analyses, and
  guidance. Both surfaced only in search snippets.
  [arXiv 2602.23980](https://arxiv.org/html/2602.23980)
- No "million-scale" photo-aesthetic dataset with human scores turned
  up. The largest found was PhotoCritique (~450K, text critiques
  rather than scores).
  [arXiv](https://arxiv.org/html/2509.18582v2)

**Q-Future / SJTU 2026 output**

- **VideoAesBench** (arXiv 2601.21915, Jan 2026; Yunhao Li, Haoning Wu,
  ..., Min, Zhai). 1,641 videos and 1,804 QA pairs. It finds LMMs have
  only basic video-aesthetics perception.
  [arXiv](https://arxiv.org/abs/2601.21915)
- **Q-Bench-Portrait** (arXiv 2601.18346, Jan 2026). 2,765 portrait
  QA triplets, including an aesthetics dimension.
  [arXiv](https://arxiv.org/abs/2601.18346)
- 2026 challenges: LoViF 2026 semantic IQA and NTIRE 2026 RAIM
  professional IQA. An NTIRE X-AIGC entry reached SOTA with 8B-scale
  models and no extra data.
  [arXiv 2604.11207](https://arxiv.org/html/2604.11207),
  [arXiv 2604.12512](https://arxiv.org/pdf/2604.12512),
  [arXiv 2604.12175](https://arxiv.org/html/2604.12175)

**RL-based IQA (compute references for section c)**

- **Q-Insight** (NeurIPS 2025; ByteDance code release): GRPO-based IQA
  reasoning. [arXiv](https://arxiv.org/html/2503.22679v2)
- **VisualQuality-R1** (arXiv 2505.14460): RL-to-rank on
  Qwen2.5-VL-7B. [arXiv](https://arxiv.org/pdf/2505.14460)

**Rater-count / individual-difference work**

- **Higashi** (Kansai Univ.), arXiv 2611.22440, Nov 2026, "The shape of
  individual differences in judgment". [arXiv](https://arxiv.org/html/2611.22440)
  - Reanalyzes per-rater data from LAPIS, AADB, EVA, SCUT-FBP5500,
    XPASS-Vis (which has a 2,099-image landscape domain), and others.
  - A person's judgment space can be recovered from 10–20 judgments.
  - On LAPIS, about 28% of raters sit on the opposite side of the
    population on the abstract–figurative axis.
  - Photographs are intermediate: EVA shows a weaker spread, and AADB
    shows no reversal advantage.
  - It is about personalization, not model or data scaling.
- **KonVid-150k** (arXiv 1912.07966) states the budget trade-off: going
  from 25 to 200 ratings per stimulus costs the same as rating 8x more
  stimuli 25 times each. The precision gain per vote is highest at the
  first few votes. It frames this as a consideration and does not
  measure it. [arXiv](https://arxiv.org/pdf/1912.07966)
- **KonCept512** performs roughly like having 9 subjective scores per
  test image, a classic "model equals k raters" framing.
  [KonIQ-10k arXiv](https://arxiv.org/abs/1910.06180v2)
- No study surfaced that sweeps ratings per image against image count
  for IQA or IAA training.
  [search summary; KonVid-150k closest](https://arxiv.org/pdf/1912.07966)

### Inferences

- **Model size x data size:** the most likely scoop comes from Q-Future
  (Zhai / Min / Zicheng Zhang / Ziheng Jia). The LLaVA-Assessor sweep
  and the Scaling-up VQA framing show they are one step from a formal
  "scaling law for visual quality / aesthetics" paper. They release
  roughly monthly and train at 8–32 A100 scale.
  - A 2027 CVPR/ICCV submission from them is plausible
    **[speculation]**.
- **Raters-per-image**, combined with a "model equivalent to k raters"
  metric, looks uncrowded. KonCept512's "about 9 raters" framing is the
  only close precedent found. This axis is the team's most defensible
  niche, and their 200-image multi-rater calibration set feeds it
  directly.
- A **domain-specific (landscape) study with 5 sub-scores** at small
  data (<=5k) is unlikely to be scooped directly. Big labs scale up
  (100K–1M); the small-data, few-rater regime is underexplored.
- **Reward-model scaling** (RewardDance, HPSv3) uses pairwise
  preferences on generated images. It overlaps in narrative ("bigger
  evaluators are better") but not in task. Cite it as related work.

### Gaps

- No exhaustive arXiv listing for Oct–Dec 2026 was checked. A recent
  explicit "scaling law for IAA/IQA" preprint could have been missed.
  Re-search arXiv for "scaling law" + "aesthetic" / "quality
  assessment" before committing.
- Team pages at Google (UniAR, rich human feedback), Kuaishou, Tencent,
  Alibaba, CUHK, NTU (Weisi Lin), and LAION were not checked for
  2025–2026 scaling work, for lack of time. KonIQ++ and Q-Align scaling
  ablations were also not checked.
- AesTest's model-size findings and PhotoCritique's dataset counts were
  not confirmed from primary text.
- Not confirmed: LLaVA-Assessor's full results (base models, sizes,
  any fitted law).

## (b) Public datasets: size, raters, sub-attributes, raw votes, license

### Takeaway

Only a few datasets have per-rater raw votes with rater IDs, which is
what rater-count experiments need: EVA (CC0, 30+ raters per image,
attribute scores), LAPIS (CC BY-NC 4.0, 24 per image, artworks), AADB
(research only, 5 per image, raw MTurk worker IDs), and PARA (about 25
per image, terms unconfirmed). AVA and KonIQ ship per-image vote
histograms, not per-rater IDs. Histograms can still be resampled to
simulate k raters by drawing from the empirical distribution, but rater
identity effects are lost.

Almost every dataset is research-only or non-commercial, or has unclear
terms on third-party photos (Flickr, DPChallenge). For a commercial NAS
product, public data is fine for a published study but should not ship
in product weights without legal review.

### Cited Findings

| Dataset | Size | Raters/image | Sub-attributes | Per-rater raw | License |
| --- | --- | --- | --- | --- | --- |
| EVA | 4,070 photos (AVA subset) | 30+ | visual, composition, quality, semantic (1–4), overall 0–10, difficulty; 6 content categories | Yes (`votes.csv` with `user_id`) | CC0-1.0 repo (images from AVA) |
| LAPIS | 11,723 artworks | ~24 (553 raters analyzed) | rater personal attributes | Yes | CC BY-NC 4.0 (one source says BY-NC-SA) |
| AADB | 9,958 photos | 5 | 11 attributes **[unverified]** | Yes (raw MTurk, worker IDs) | Research use only |
| PARA | 31,220 images, 438 subjects | ~25 | 4 subjective + 9 objective attributes, rater personality | Likely; link not confirmed | Not confirmed; Flickr CC + Unsplash sources |
| AVA | ~255K (DPChallenge) | avg ~210 (78–549) **[unverified]** | semantic tags, style labels | No: 1–10 vote histogram only | No formal license found; HF mirrors say Apache-2.0 (not authoritative) |
| TAD66K | ~66K, 47 themes | not stated; ">=1200 effective annotations" per image | theme-specific criteria | Not stated | Repo Apache-2.0; dataset license not stated |
| KonIQ-10k | 10,073 **[unverified count]** | 120 (1,459 workers) | quality only | Histogram (ACR distributions), no IDs | Not captured; recalled as CC BY-NC-ND **[unverified]** |
| SPAQ | 11,125 smartphone photos **[unverified]** | ~15 **[unverified]** | MOS, EXIF, 5 attributes, scene labels incl. landscape **[unverified]** | No **[unverified]** | Not checked |
| ArtiMuse-10K | 10,000; 5 categories / 15 subcategories | experts (count not stated) | 8 dimensions + holistic | Not stated | Not stated |
| AesMMIT / AesBench | 409K instructions (AesMMIT) | text, not ratings | perception dimensions | N/A | Not checked |
| HPDv3 | 1.08M pairs, 1.17M comparisons | pairwise | preference | pairwise | Not checked |
| VisionReward | 81K (48K images) | binary checklist | 61 image questions | binary | Not checked |
| XPASS-Vis | 2,345 art, 2,082 fashion, 2,099 landscape | 184–247 ratings per domain, 129 raters | — | Yes | Not stated; password-protected |

Sources:

- EVA (repo): [GitHub](https://github.com/kang-gnak/eva-dataset)
- Rater counts and per-rater licenses for LAPIS, AADB, EVA, XPASS-Vis,
  and SCUT, from Table 1 of Higashi 2026:
  [arXiv html](https://arxiv.org/html/2611.22440)
- LAPIS: [arXiv](https://arxiv.org/abs/2504.07670v1),
  [CVPRW](https://openaccess.thecvf.com/content/CVPR2025W/CVEU/html/Maerten_LAPIS_A_novel_dataset_for_personalized_image_aesthetic_assessment_CVPRW_2025_paper.html).
  The BY-NC-SA variant comes from fugumt. Authoritative source:
  github.com/Anne-SofieMaerten/LAPIS (not fetched).
- PARA: [arXiv](https://arxiv.org/pdf/2203.16754). Project page
  cv-datasets.institutecv.com (not fetched).
- AVA: [HF mirror](https://huggingface.co/datasets/Iceclear/AVA/blob/main/README.md),
  [survey](https://arxiv.org/pdf/2103.11616)
- TAD66K: [GitHub](https://github.com/woshidandan/TANet-image-aesthetics-and-quality-assessment)
- KonIQ-10k: [Dundee record](https://discovery.dundee.ac.uk/en/datasets/koniq-10k-iqa-database/)
  says raw ACR distributions are in
  `koniq10k_scores_and_distributions.tab`; also
  [arXiv](https://arxiv.org/abs/1910.06180v2)
- ArtiMuse: [arXiv](https://arxiv.org/abs/2507.14533)
- HPDv3: [arXiv](https://arxiv.org/html/2508.03789v1)
- VisionReward: [arXiv](https://arxiv.org/html/2412.21059v3)
- AesExpert/AesMMIT: [arXiv](https://arxiv.org/html/2404.09624v3)

### Inferences

- **Recommended public data for the raters-per-image axis:**
  - EVA: CC0, per-rater, attribute scores close to the team's
    sub-scores. It is small (4k) and drawn from AVA. The team already
    used EVA in the pre-run.
  - AADB: per-rater with worker IDs, but only 5 raters, so its k range
    is 1–5.
  - KonIQ-10k and AVA: histograms, good for simulating k = 1..100
    raters by resampling.
  - LAPIS: art, not photos; keep it only as a cross-domain check.
- **Data-size axis beyond 5k:** AVA (~255K) is the only large photo set
  with dense votes. TAD66K adds theme labels and might include a
  landscape-like theme (not confirmed). SPAQ has scene labels including
  landscape **[unverified]**. AVA semantic tags (e.g. "Landscape",
  "Nature") could carve out a landscape subset **[unverified]**.
- **License risk:** a published study using research-only data is
  normal academic practice. Product deployment should rely on the
  team's own 5k annotations. EVA's CC0 covers annotations, but the
  images come from AVA/DPChallenge, whose image rights are not CC0.

### Gaps

- Not read from primary pages: license files for AVA, TAD66K, KonIQ-10k
  (DaRUS DOI 10.18419/DARUS-2435), SPAQ, PARA, ICAA17K, APDD,
  ArtiMuse-10K, AesMMIT, KonCept512, and LAION-Aesthetics.
- ICAA17K (ICCV 2023 color aesthetics, ~17K images **[unverified]**)
  and APDD (painting aesthetics, CVPR 2024 **[unverified]**) were not
  checked. Both are off-domain for landscape photos anyway.
- LAION-Aesthetics is a predictor-filtered subset of LAION-5B, with no
  human per-image ratings. LAION-5B was withdrawn in Dec 2023 and
  re-released as Re-LAION-5B in 2024 **[unverified]**. It cannot
  support rater-count experiments.
- Not checked: whether AVA vote counts per image and AADB attribute
  definitions match the numbers above.

## (c) Compute estimate

### Takeaway

The full grid on the team's own data (4 model sizes x 6 data sizes x
3 seeds) costs roughly 60–100 single-A10 GPU-hours, under $100
on-demand. A public-data arm that scales to all of AVA (~250K) costs
roughly 800–1,200 A10-hours (~$1k). Both numbers are estimates.

A 9B LoRA in bf16 on a 24 GB A10 is borderline: about 18–20 GB goes to
frozen weights, leaving ~4 GB for activations. Rent a 48 GB L40S
(g6e) or an A100 for the 9B points rather than switching to QLoRA,
which would confound the model-size axis.

### Cited Findings

**Reported training compute for IQA/IAA MLLMs**

| Work | Hardware and time |
| --- | --- |
| VisualQuality-R1 (Qwen2.5-VL-7B, GRPO) | 16 x A100, ~5 h for 10 epochs (~80 A100-h) |
| Q-Insight (GRPO) | 16 x A100, ~20 h for 8 epochs (~320 A100-h; arXiv appendix) |
| DeQA-Score (mPLUG-Owl2, LLaMA-2-7B) | 8 x RTX A6000: KonIQ ~1.5 h (~12 A6000-h); KonIQ + SPAQ + KADID ~4 h |
| Q-Align | needs at least 4 x A6000 or 2 x A100 to train (no timing given) |
| Q-Instruct on mPLUG-Owl2 | 32 x A100-80G, 8 h (mix); repo script: 8 x A100, 11 h mix / 1.5 h "after" |

Sources:
[VisualQuality-R1](https://arxiv.org/pdf/2505.14460),
[Q-Insight](https://arxiv.org/html/2503.22679v2),
[DeQA-Score supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/You_Teaching_Large_Language_CVPR_2025_supplemental.pdf),
[Q-Align repo](https://GitHub.com/Q-Future/Q-Align),
[Q-Instruct supplement](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Wu_Q-Instruct_Improving_Low-level_CVPR_2024_supplemental.pdf),
[Q-Instruct script](https://q-future.github.io/Q-Instruct/scripts/mplug_owl_2)

**Memory on 24 GB cards**

- Qwen2.5-VL-7B LoRA (r8, frozen vision tower, batch 2 with gradient
  accumulation) on a single 24 GB GPU. Full fine-tuning of a 7B model
  needs >60 GB.
  [arXiv 2611.27355](https://arxiv.org/pdf/2611.27355)
- Qwen3-VL-4B on a 24 GB card peaks at ~21 GB with gradient
  checkpointing and FlashAttention-2, and OOMs without checkpointing.
  Checkpointing costs ~30% more time. This comes from a search snippet
  and was not verified in full text. It is likely
  [arXiv 2605.09679](https://arxiv.org/pdf/2605.09679).
- Text-only Qwen2.5-7B fp16 LoRA peaks at 19.1 GiB; QLoRA about 10 GiB.
  This is a search snippet whose source paper was not pinned down.
  [AQLoRA arXiv 2608.23816](https://arxiv.org/pdf/2608.23816) is a
  candidate.

**In-repo anchor**

- The team's own pre-run on EVA ran 3 epochs and 612 steps for Qwen3.5
  4B LoRA. The repo estimates 1–2 h of training on one A10 (not
  measured), plus a few minutes of val decoding at each of 6 checkpoint
  evaluations and 10–20 min of final eval.
  `lora/docs/cloud-training.md`, lines 117–131 (local file).

**AWS prices (us-east-1 on-demand, third-party aggregators unless
noted)**

| Instance | GPUs | Price |
| --- | --- | --- |
| g5.xlarge | 1 x A10G 24 GB | ~$1.006/h; spot ~$0.494/h |
| p4d.24xlarge | 8 x A100-40G | ~$21.96/h (~$2.75/GPU-h), after the Jun 2025 cut from ~$32.77 |
| p5.48xlarge | 8 x H100 | ~$55.04/h (~$6.9/GPU-h) as of Jul 2026 |

- The AWS official notice (Jun 2025) cut P5 by up to 45%, P5en by up to
  26%, and P4d/P4de by up to 33%, effective 1 Jun 2025.
- Capacity Blocks (official page): p4d ~$11.80/instance-h and p5
  ~$34.61 in N. Virginia. These are block rates, not on-demand.
- AWS raised some GPU prices (incl. p5e/p5en Capacity Blocks) by ~15%
  in Jan 2026 (press reports).
- Single-GPU P5 instances became generally available in Aug 2025.

Sources:
[DoiT g5.xlarge](https://www.doit.com/compute/spot/us-east-1/g5.xlarge),
[Vantage g5.xlarge](https://instances.vantage.sh/aws/ec2/g5.xlarge?region=us-east-1),
[Holori p4d](https://calculator.holori.com/aws/ec2/p4d.24xlarge),
[DoiT p4d](https://www.doit.com/compute/spot/us-east-1/p4d.24xlarge),
[Holori p5](https://calculator.holori.com/aws/ec2/p5.48xlarge/us-east-1),
[AWS price-cut notice](https://aws.amazon.com/about-aws/whats-new/2025/06/pricing-usage-model-ec2-instances-nvidia-gpus),
[AWS blog](https://aws.amazon.com/blogs/aws/announcing-up-to-45-price-reduction-for-amazon-ec2-nvidia-gpu-accelerated-instances),
[AWS Capacity Blocks](https://aws.amazon.com/ec2/capacityblocks/pricing),
[The Register](https://www.theregister.com/2026/01/05/aws_price_increase/),
[DCD](https://www.datacenterdynamics.com/en/news/aws-quietly-increases-prices-for-h200-ec2-instances-by-15/),
[AWS single-GPU P5](https://aws.amazon.com/ru/about-aws/whats-new/2025/08/amazon-p5-single-gpu-instances-now-available/)

### Inferences

All numbers here are back-of-envelope estimates, not measurements.

**Throughput model**

- Per-sample training cost for LoRA with a frozen base is about
  4–5 x N x T FLOPs. Backward still runs through activations, and
  gradient checkpointing adds a recompute pass. N is parameter count;
  T is the token count.
- With T ~ 600 tokens (a ~448 px image, the prompt, and a short JSON
  reply) and ~25 TFLOPS effective on an A10/A10G:
  - 4B: ~0.5 s per sample
  - 9B: ~1.1 s per sample
  - 0.8B–2B: ~0.1–0.25 s per sample, dominated by overhead
- This matches the repo's 1–2 h estimate for ~3.2K images x 3 epochs at
  4B.
- Note: AWS g5 uses the A10G, whose bf16 tensor throughput is lower
  than the data-center A10 **[unverified spec]**.

**Grid A: team's own data**

- Setup: model sizes {0.8B, 2B, 4B, 9B}; data sizes {156, 312, 625,
  1.25K, 2.5K, 5K}; 3 seeds; fixed epochs (or fixed steps for the small
  sizes).
- Total image-epochs per (model, seed) are about 2x the 5K run.
- Per seed: 0.8B ~1 h, 2B ~2 h, 4B ~5 h, 9B ~12 h. Times 3 seeds gives
  ~60 GPU-hours.
- Add ~30–50% for val decoding, checkpoint selection, and test eval on
  the 200-image eval set. Total ~80–100 A10-h, about $80–100
  on-demand.
- The 9B runs on g6e (L40S 48 GB, ~$1.9/h **[unverified price]**) add
  only ~$50.
- A rater-count axis on the 200-image calibration set adds only eval
  cost. Training with k-rater labels needs multi-rater training data
  (EVA, AADB, or AVA resampling), so it multiplies Grid B instead.

**Grid B: public AVA arm**

- Setup: data sizes 4K–250K, geometric x2 steps, summing to ~500K
  images; 1 epoch; 3 seeds; 4 model sizes.
- Per seed: 0.8B ~15–20 h, 2B ~30 h, 4B ~70 h, 9B ~150 h. Times
  3 seeds gives ~800–1,000 A10-h.
- A raters axis (e.g. k in {1, 3, 10, 30, all}) at 2–3 fixed data sizes
  adds roughly 30–50%.
- Total ~$1–1.5K on g5 on-demand, or ~half that on spot. Equivalently
  ~300–400 A100-h (~$1K at ~$2.75/A100-h).
- Easy cuts: run seeds only at 3 of 6 data points, or skip 9B at the
  largest data sizes.

**CNN/ViT heads**

- ConvNeXt-T/S/B and CLIP/ViT regression heads are cheap: minutes to a
  few hours per run on an A10, even at 250K images and 224–512 px.
- Adding them to the grid costs a small fraction of the VLM arm.

**9B on A10 (24 GB)**

- Memory budget: bf16 weights ~18 GB (9B x 2 bytes) plus the vision
  tower, ~0.5–1 GB CUDA context, LoRA r16 params and Adam state <1 GB.
  That leaves ~3–4 GB for activations.
- It is feasible only with:
  - gradient checkpointing
  - micro-batch 1
  - capped image tokens
  - chunked or logits-to-keep loss (already in the repo)
  - a frozen vision tower
- Risk of OOM on long sequences, e.g. the rubric prompt that doubles
  sequence length.
- QLoRA would fit comfortably, but it changes precision across the
  model-size axis. Avoid it in a scaling study, or quantize every size.
  The project memory already prefers staying at 4B without
  quantization.

### Gaps

- No measured A10 throughput for Qwen3.5 0.8B–9B in this repo. The
  cloud-training doc says "未实测" (not measured). One profiled 4B run
  would calibrate every number above.
- The A10G vs A10 bf16 spec, and g6e/L40S on-demand pricing, were not
  verified this session.
- No authoritative late-2026 AWS on-demand price was pulled from AWS's
  own EC2 pricing page. Aggregator figures are mid-2026 and may predate
  the Jan 2026 increase.
- Not found: Q-Align and DeQA-Score GPU-hours on A100 specifically;
  Q-Align's paper or repo gives only minimum hardware.
