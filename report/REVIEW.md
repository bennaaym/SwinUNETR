# Critical Review — `report.md` (Revision 2)

*Reviewed: 2026-04-08*

---

## What Improved Since the Previous Draft


| #   | Issue from Rev 1                                                                     | Status                                                             |
| --- | ------------------------------------------------------------------------------------ | ------------------------------------------------------------------ |
| 5   | Problem formulation described 5-class softmax; implementation uses 3-channel sigmoid | **Fixed** — §2.1 now correctly describes multilabel sigmoid output |
| 7   | Missing modality setting never formally defined                                      | **Fixed** — modality mask **m** ∈ {0,1}^4 defined in §2.1          |
| 8   | HD95 not mentioned                                                                   | **Partially fixed** — acknowledged in §2.4, noted as not reported  |
| 9   | Label combination patterns not shown                                                 | **Fixed** — frequency table in §3.5                                |
| 10  | BraTS 2023 not mentioned                                                             | **Fixed** — referenced in §3.1                                     |
| 11  | Sample size for statistics unstated                                                  | **Fixed** — 50-case sample explicitly noted                        |
| 6   | Dice on empty predictions scored as zero                                             | **Fixed** — MONAI `get_not_nans=True` behavior explained           |
| 1   | Novelty claim overly broad                                                           | **Fixed** — narrowed to post-treatment BraTS 2024                  |
| 13  | Taxonomy has only one axis                                                           | **Fixed** — secondary axis for modality handling added             |
| 19  | §4.5 and §5.7 redundant                                                              | **Fixed** — §4.5 is now a pointer to §5.7                          |
| 16  | No quantitative comparison                                                           | **Partially fixed** — table added in §5.6                          |
| 18  | Gap statement vague                                                                  | **Fixed** — explicit in final paragraph of §5.7                    |


The writing quality is strong. The report reads like a well-prepared conference paper draft.

---

## Remaining Issues

### HIGH Severity

#### H1 — Quantitative Comparison Table Is Incomplete (§5.6)

Four cells in the Dice score table contain `—`. The note explains that 3D U-Net and Attention U-Net were not evaluated on standardized BraTS splits. This is true for 3D U-Net (2016, predates standardized splits), but Attention U-Net has been evaluated on BraTS 2018 in multiple subsequent papers.

**Recommendation:** Either fill in approximate values from reproductions or subsequent papers, or remove the two rows entirely. A table with 40% missing data weakens rather than strengthens the comparison. Showing only methods with comparable numbers is preferable.

#### H2 — Missing-Modality Literature Still Thin (§5.7)

The section covers: RFNet (1 statistic), generative synthesis (generic), knowledge distillation (generic), modality dropout (generic), MMCFormer, SFusion. That is **3 specific papers + 3 generic strategy descriptions**. For a report whose proposed contribution targets missing-modality robustness, this is insufficient. Key omissions:


| Paper                             | Venue       | Why it matters                                                                                          |
| --------------------------------- | ----------- | ------------------------------------------------------------------------------------------------------- |
| **mmFormer** (Zhang et al., 2022) | MICCAI 2022 | Most cited missing-modality transformer; inter/intra-modal attention. Not citing it is conspicuous.     |
| **M3AE** (Liu et al., 2023)       | AAAI 2023   | Masked autoencoder pretraining for missing modality — conceptually relevant to your proposed direction. |
| **ShaSpec** (Wang et al., 2023)   | CVPR 2023   | Shared-specific feature disentanglement; high-visibility venue.                                         |
| **TMFormer** (Zhang et al., 2024) | AAAI 2024   | Token merging for missing modality; very recent.                                                        |


At minimum, **mmFormer** and one 2023–2024 paper should be added. A missing-modality literature review with only 3 named methods will not satisfy an examiner.

#### H3 — All Citations Are Still Placeholders

Every citation reads `[REF: ...]`. This is the **single most visible indicator that the report is unfinished**. A reviewer or examiner will notice immediately. Replace with proper numbered `[1]` or author-year `(Liu et al., 2023)` citations, backed by a references section. The report needs at minimum ~25 distinct references.

#### H4 — Sections 6, 7, 8 Do Not Exist

The report acknowledges this at the end but forward-references Section 6 (three times) and Section 7 (twice). These sections contain:

- **Section 6:** Swin UNETR architecture detail — your baseline
- **Section 7:** Proposed modality dropout method + experiments — your contribution
- **Section 8:** Conclusion

Until written, the report is **structurally incomplete**. The experimental sections are where the actual contribution lives.

---

### MEDIUM Severity

#### M1 — No Loss Function Discussion

"Soft Dice loss" is mentioned once in §2.1. No section explains:

- Why Dice loss rather than cross-entropy
- What the squared variant (`--squared_dice` in your training command) does
- How the loss handles the severe class imbalance and partial label absence described in §2.3 and §3.5

Given that loss function choice directly affects the partial-label-absence problem, a brief discussion (3–4 sentences in §2.4 or a dedicated §2.5) is warranted.

#### M2 — No Figures Anywhere in the Report

Not a single diagram, architecture figure, or visualization appears. At minimum the report needs:

1. **Taxonomy diagram** — referenced as "Figure [X]" in §4.1 but absent
2. **Swin UNETR architecture diagram** — essential for Section 6 when written
3. **Sample BraTS 2024 case** — showing 4 modalities + segmentation overlay, illustrating the label schema described in §3.4

Figures dramatically improve readability and are expected in a report of this type.

#### M3 — Modality Dropout Description Too Generic (§5.7)

> "input channels are randomly zeroed out during training with a fixed probability"

This single sentence is the only technical description of your **proposed method**. Even as a preview (with full detail in Section 7), the reader needs more:

- What dropout probability?
- Per-sample or per-batch?
- Drop one channel at a time or multiple?
- At test time, how is the missing channel represented (zero-fill)?
- Why is this preferable to generative synthesis or knowledge distillation for your setting?

#### M4 — No Mention of Self-Supervised Pretraining

Swin UNETR was pretrained using a self-supervised contrastive learning task on 5,050 unlabeled CT volumes before BraTS fine-tuning. This pretraining is relevant for:

- Understanding the baseline's strength (pretrained features vs. random init)
- The missing-modality setting (does pretraining improve robustness?)
- Reproducibility (readers need to know if you use pretrained weights)

This should appear in Section 6 and be referenced in the training setup.

---

### LOW Severity

#### L1 — "Figure [X]" Placeholder in §4.1

Line 132: `"Figure [X] illustrates this taxonomy."` Either create the figure or remove the reference.

#### L2 — Narrative Repetition Between §4 and §5

§4.2 briefly describes U-Net, 3D U-Net, Attention U-Net, nnU-Net. §5.1–5.2 describes them again in more detail. The taxonomy section could be shortened to one paragraph per category that points the reader to Section 5 for detail, eliminating the partial duplication.

#### L3 — RFNet Numbers Need Primary Citation

> "RFNet, evaluated on BraTS 2020, reported a whole tumor Dice score of 91.11%..."

This is attributed to `[REF: Recent deep survey]`, meaning the numbers come from a survey rather than the original paper. Cite the original: Ding et al., "RFNet: Region-aware Fusion Network for Incomplete Multi-modal Brain Tumor Segmentation," ICCV 2021.

#### L4 — BraTS 2024 Volume Shape Claim

§3.2 states `182 × 218 × 182` at 1mm isotropic. Verify this against the actual data headers — some BraTS 2024 cases have different shapes. If there is variation, report the range or most common shape.

---

## Priority Action List


| Priority | Action                                                                        | Section           | Effort  |
| -------- | ----------------------------------------------------------------------------- | ----------------- | ------- |
| **1**    | Replace all `[REF: ...]` with real numbered citations; add References section | All               | High    |
| **2**    | Add mmFormer, M3AE, ShaSpec or TMFormer to §5.7                               | §5.7              | Medium  |
| **3**    | Write Section 6 (Swin UNETR architecture)                                     | New §6            | High    |
| **4**    | Write Section 7 (proposed method + experiments)                               | New §7            | High    |
| **5**    | Fill or remove empty cells in comparison table                                | §5.6              | Low     |
| **6**    | Add taxonomy diagram and at least one BraTS 2024 sample figure                | §4.1, §3          | Medium  |
| **7**    | Add loss function discussion                                                  | §2.4 or §2.5      | Low     |
| **8**    | Mention self-supervised pretraining of Swin UNETR                             | §6 (when written) | Low     |
| **9**    | Remove or replace "Figure [X]" placeholder                                    | §4.1              | Trivial |


---

## Overall Assessment

The report has **improved markedly** from the first draft. The formulation now matches the implementation, the novelty claim is defensible, the dataset section is thorough, the taxonomy is well-structured, and the gap statement in §5.7 is clear and well-argued.

**Strengths:**

- Writing quality is consistently high — precise, technical, and well-structured
- The BraTS 2024 dataset section (§3) is excellent — better than most published dataset descriptions
- The label mismatch discussion (§3.4) is a genuine practical contribution worth highlighting
- The narrative flow from CNNs → bottleneck transformers → full encoder transformers → hierarchical transformers (§5.1–5.5) is logical and well-paced

**Two critical gaps remain:**

1. The missing-modality literature review needs 3–5 more specific papers to be credible as the foundation of your contribution
2. Sections 6, 7, 8 are unwritten — these contain your actual experimental contribution

Once those are addressed and citations are formalized, this will be a strong submission.