# Brain Tumor Segmentation using Hybrid Transformers: A Review

---

## Section 1 — Introduction

Brain tumors represent one of the most life-threatening categories of neurological disease, with over 120 distinct histological types affecting the human brain [REF: SwinUNETR]. Among these, gliomas are the most prevalent primary malignant tumors, arising from glial cells and classified by the World Health Organization (WHO) into four grades based on microscopic appearance and tumor behavior [REF: Deep learning survey Liu et al.]. Low-grade gliomas (LGG, grades I–II) typically follow a slow-growing, relatively benign course, whereas high-grade gliomas (HGG, grades III–IV) are aggressive, grow rapidly, and carry a poor prognosis, often requiring immediate surgical resection followed by chemotherapy and radiotherapy [REF: SwinUNETR].

Accurate delineation of tumor boundaries and sub-regions is fundamental to the clinical management of glioma patients. It directly informs surgical planning, guides radiotherapy target definition, enables volumetric monitoring of disease progression, and has been shown to correlate with survival prediction [REF: SwinUNETR]. Manual segmentation by expert neuroradiologists remains the clinical standard, yet it is time-consuming, subject to considerable inter-rater variability, and not scalable to the volumes demanded by modern clinical practice. These limitations provide a strong motivation for the development of automated, reliable, and reproducible segmentation methods.

Magnetic Resonance Imaging (MRI) is the imaging modality of choice for brain tumor assessment, owing to its superior soft-tissue contrast and non-ionizing nature. In clinical and research protocols, four complementary MRI sequences are acquired: T1-weighted native (T1n), T1-weighted contrast-enhanced with gadolinium (T1c), T2-weighted (T2w), and T2 Fluid-Attenuated Inversion Recovery (T2f/FLAIR). Each sequence emphasizes different tissue properties — T1c highlights active tumor regions where the blood-brain barrier is disrupted and gadolinium accumulates, T2w and FLAIR reveal peritumoral edema and infiltration, while T1n provides baseline anatomical contrast [REF: SwinUNETR]. No single modality is sufficient for a complete characterization of the tumor; accurate segmentation requires the complementary information provided by all four sequences [REF: Deep learning survey Liu et al.].

The field of automated brain tumor segmentation has evolved substantially over the past two decades. Early approaches relied on rule-based methods, atlas registration, and handcrafted feature extraction combined with classical classifiers such as Support Vector Machines and Random Forests [REF: Deep learning survey Liu et al.]. The advent of deep learning brought a fundamental shift: pioneering works by Zikic et al., Havaei et al., and Pereira et al. demonstrated that deep convolutional neural networks (CNNs) could learn discriminative features directly from raw MRI data, dramatically outperforming earlier methods [REF: Deep learning survey Liu et al.]. The introduction of the Fully Convolutional Network (FCN) and, most influentially, the U-Net architecture [REF: UNet] established the encoder-decoder paradigm with skip connections as the dominant design pattern for medical image segmentation, a position it retains to this day.

Despite the success of CNN-based methods, a fundamental limitation constrains their performance: the locality of convolutional operations. The finite receptive field of convolutional kernels restricts the ability of these models to capture long-range spatial dependencies, which are critical for accurately delineating tumors that exhibit large variations in size, shape, and location across patients [REF: SwinUNETR, UNETR]. Efforts to mitigate this through dilated convolutions or larger kernels provide only partial relief, as the effective receptive field remains bounded by local regions [REF: SwinUNETR].

The emergence of transformer-based architectures in natural language processing, and their subsequent adaptation to computer vision through the Vision Transformer (ViT) [REF: SwinUNETR], opened a new avenue for addressing this limitation. Self-attention mechanisms allow transformers to model pairwise interactions between all tokens in a sequence, enabling genuinely global context modeling regardless of spatial distance. Motivated by this capability, a new generation of hybrid architectures has been proposed for medical image segmentation, combining the local feature extraction strengths of CNNs with the global context modeling of transformers. Among these, Swin UNETR [REF: SwinUNETR] — which uses a hierarchical Swin Transformer as the encoder and a CNN-based decoder — has emerged as a state-of-the-art method for 3D brain tumor segmentation, demonstrating top performance in the BraTS 2021 challenge.

A practical challenge that warrants further investigation is the robustness of these models to missing input modalities. While missing-modality robustness has been studied in the context of pre-treatment BraTS datasets, no existing work has evaluated or addressed this limitation in the post-treatment setting of BraTS 2024, where the introduction of the Resection Cavity label and the critical role of T1c create qualitatively different failure modes. When one modality is absent, models that have learned cross-modal correlations at the input level suffer a substantial drop in segmentation performance [REF: Recent deep survey]. This problem is particularly acute in the context of BraTS 2024, where the dataset focuses on post-treatment glioma and introduces a new label — the Resection Cavity — whose discrimination from active tumor relies almost entirely on the T1c sequence.

In this work, we present a structured review of deep learning methods for brain tumor segmentation, with a focus on hybrid CNN-transformer architectures. We select Swin UNETR as our baseline and evaluate it on the BraTS 2024 dataset, which introduces important clinical and methodological novelties relative to prior BraTS editions. We further identify missing modality robustness as a key limitation of the baseline and propose a direction for improvement. The rest of this paper is organized as follows. Section 2 provides a formal problem formulation. Section 3 describes the BraTS 2024 dataset. Section 4 presents a taxonomy of existing methods. Section 5 reviews the most relevant architectures in detail.

---

## Section 2 — Problem Formulation

### 2.1 Formal Task Definition

Brain tumor segmentation is formulated as a voxel-wise dense prediction problem over 3D multi-modal MRI volumes. The raw annotation space consists of five mutually exclusive label values — background (0), NETC (1), SNFH (2), ET (3), and RC (4) — assigned to each voxel in a volume of spatial dimensions H × W × D, with S = 4 input modality channels corresponding to T1n, T1c, T2w, and T2f [REF: BraTS2024 dataset].

In practice, the model does not predict these five raw labels directly. Following the BraTS evaluation protocol and the implementation of the Swin UNETR pipeline used in this work, the raw annotations are first converted into three overlapping binary target channels — TC, WT, and ET — through label unions defined in Section 2.2. The model outputs a three-channel probability map, where each channel is produced independently by a sigmoid activation function and represents the probability of a given voxel belonging to the corresponding sub-region. Because the three sub-regions are nested and overlapping, a single voxel may belong to multiple channels simultaneously — for example, a voxel labeled ET is also part of TC and WT — and the output is therefore a multilabel prediction rather than a mutually exclusive classification. The training objective is the sum of per-channel soft Dice losses computed independently over each of the three output channels [REF: BraTS2024 dataset, SwinUNETR].

Following the transformer literature, the input volume can equivalently be framed as a sequence-to-sequence prediction problem, wherein the 3D input is partitioned into non-overlapping patches, each projected into a token embedding, and the resulting token sequence is processed by the encoder before being decoded back to full spatial resolution [REF: UNETR, SwinUNETR].

To formally describe the missing modality setting that motivates the improvement proposed in this work, we define a binary modality availability mask **m** ∈ {0,1}^4, where each element indicates whether the corresponding modality is available. The standard full-modality setting corresponds to **m** = [1,1,1,1]. A scenario in which T1c is absent corresponds to **m** = [1,0,1,1]. The goal of a missing-modality-robust model is to produce accurate segmentations for any mask **m** with at least one modality present. This notation is used consistently in Section 7 when discussing the proposed improvement.

### 2.2 Tumor Sub-regions

For clinical evaluation purposes, individual label values are combined into three nested sub-regions that carry distinct diagnostic significance [REF: SwinUNETR]:

**Enhancing Tumor (ET)** corresponds to label 3 alone. It represents active, viable tumor tissue in which gadolinium contrast agent crosses the disrupted blood-brain barrier, producing hyperintense signal on T1c.

**Tumor Core (TC)** is the union of NETC (label 1) and ET (label 3). It encompasses the active tumor and its necrotic interior, representing the bulk of the malignant mass that is typically targeted by surgical resection.

**Whole Tumor (WT)** is the union of NETC, SNFH, ET, and RC (labels 1, 2, 3, and 4 in BraTS 2024). It captures the full extent of tumor-related tissue abnormality visible on MRI.

These three regions follow a strict nesting relationship: ET is contained within TC, which is in turn contained within WT. Segmentation performance is reported independently for each sub-region, as they pose different levels of difficulty and carry different clinical implications [REF: Deep learning survey Liu et al.].

### 2.3 Key Challenges

Several properties of the brain tumor segmentation problem make it particularly difficult for automated methods.

**Location and morphological uncertainty.** Gliomas may arise at any location within the brain and exhibit highly variable shape, size, and boundary definition across patients. Unlike rigid anatomical structures, tumor morphology provides little prior geometric information to constrain the segmentation [REF: Deep learning survey Liu et al.].

**Severe class imbalance.** Tumor-related voxels constitute a small fraction of the total brain volume. In BraTS 2024, foreground labels together account for less than 1% of all voxels, and NETC — the rarest label — occupies only 0.011% of voxels on average and is entirely absent in 56% of cases [REF: BraTS2024 dataset]. This imbalance makes it difficult for models to learn discriminative representations for rare sub-regions.

**Partial label absence.** BraTS 2024 contains cases in which certain labels are structurally absent rather than merely rare. In 24% of cases, no enhancing tumor is present because the patient has achieved a complete treatment response. A model must correctly predict an empty ET channel for these cases. Whether this is scored as zero or excluded from the mean depends on the evaluation implementation; the MONAI DiceMetric with `get_not_nans=True` excludes cases where both prediction and ground truth are empty, which is the behavior used in this work [REF: BraTS2024 dataset].

**Multi-modality dependency.** Each MRI sequence provides complementary and non-redundant information. The T1c sequence is the sole reliable discriminator between enhancing tumor and resection cavity — two labels with opposite signal characteristics on T1c but potentially similar appearances on other sequences. The absence of any single modality, and T1c in particular, therefore leads to an ambiguity that cannot be resolved from the remaining sequences alone [REF: BraTS2024 dataset].

**Limited receptive field.** Standard convolutional operations aggregate information within a local neighborhood defined by the kernel size. This locality restricts the ability of CNN-based models to reason about the global spatial context needed to delineate tumors with large and variable extent [REF: SwinUNETR, UNETR].

### 2.4 Evaluation and Training Objective

Performance in brain tumor segmentation is evaluated using the **Dice Similarity Coefficient (DSC)**, computed separately for each of the three sub-regions: ET, TC, and WT. DSC measures the overlap between the predicted segmentation and the ground truth as twice the size of their intersection divided by the sum of their individual sizes. It ranges from 0 (no overlap) to 1 (perfect overlap) and is the primary ranking metric in the BraTS challenge [REF: Metrics paper]. In this work, we follow the evaluation setup of our baseline implementation and report DSC as the sole quantitative metric. The 95th-percentile Hausdorff Distance (HD95), which measures boundary accuracy and is the secondary metric in the BraTS challenge, is not reported in the current implementation but remains a relevant metric for future evaluation.

The training objective is the soft Dice loss, which directly optimizes the DSC and is known to handle class imbalance more effectively than standard cross-entropy loss. Unlike cross-entropy, which penalizes each voxel independently and therefore assigns overwhelming gradient mass to the background class, the Dice loss is normalized by the total predicted and ground truth foreground volumes, making it naturally robust to situations where positive voxels are rare [REF: Deep learning survey Liu et al.]. In this work, we use the squared Dice variant, in which both the numerator and denominator are computed using squared predictions rather than raw probabilities. This variant produces smoother gradients and has been shown to yield more stable training under severe class imbalance [REF: SwinUNETR]. The total training loss is the sum of three independent per-channel squared Dice losses, one for each of the ET, TC, and WT output channels.

---

## Section 3 — Dataset: BraTS 2024

### 3.1 The BraTS Challenge

The Brain Tumor Segmentation (BraTS) challenge has been the primary benchmark driving progress in automated glioma segmentation since its inception in 2012. Over successive editions — most notably BraTS 2017, 2018, 2020, and 2021 — the challenge has provided increasingly large collections of expert-annotated multi-modal MRI scans, establishing a common evaluation framework that has enabled systematic comparison of methods across the research community [REF: Deep learning survey Liu et al.]. The 2021 edition became the de facto standard reference for evaluating 3D segmentation architectures, with 1,251 training cases and annotations covering three tumor sub-regions: ET, TC, and WT. BraTS 2023 introduced an intermediate update to the label schema — moving ET from label 4 to label 3 — but did not yet incorporate post-treatment data or the Resection Cavity label.

BraTS 2024 represents a significant departure from prior editions in both its clinical focus and its label schema. Rather than pre-treatment imaging, BraTS 2024 targets post-treatment glioma — patients who have already undergone surgical resection, chemotherapy, and radiotherapy. It is also the first BraTS edition to incorporate longitudinal data, with multiple follow-up scans per patient acquired at different timepoints during the post-treatment monitoring period [REF: BraTS2024 dataset]. These changes reflect the clinical reality that automated segmentation is needed not only at diagnosis but throughout the entire treatment and surveillance pathway.

### 3.2 Dataset Composition and Structure

BraTS 2024 comprises 1,350 cases drawn from 613 unique patients, with an average of 2.2 scanning timepoints per patient. Each case consists of four co-registered, skull-stripped MRI sequences stored in NIfTI format, with a volume shape of 182 × 218 × 182 voxels at 1 mm isotropic resolution. It is important to note that this differs from the 240 × 240 × 155 volume shape used in BraTS 2021, and any preprocessing pipeline designed for the earlier edition must be adapted accordingly [REF: BraTS2024 dataset].

The longitudinal structure of the dataset has a direct consequence for experimental design. If fold splitting is performed at the case level, scans from the same patient acquired at different timepoints can appear in both the training and validation sets simultaneously, resulting in data leakage that artificially inflates evaluation metrics. To prevent this, we apply patient-level splitting throughout all experiments, ensuring that all timepoints belonging to a given patient are assigned exclusively to a single fold. We use a five-fold cross-validation scheme, with fold sizes ranging from 252 to 290 validation cases depending on the number of timepoints per patient in each fold [REF: BraTS2024 dataset].

### 3.3 MRI Modalities

Each case contains four MRI sequences that together provide complementary characterization of tumor tissue [REF: SwinUNETR]:

**T1n (T1 native)** provides baseline anatomical contrast. Necrotic tissue appears dark on this sequence, while normal white and grey matter are clearly differentiated.

**T1c (T1 contrast-enhanced)** is acquired following intravenous administration of gadolinium. Active tumor regions where the blood-brain barrier is disrupted appear hyperintense, making T1c the most discriminative sequence for identifying enhancing tumor. Equally important in the post-treatment context, the resection cavity — being filled with cerebrospinal fluid and lacking any perfusion — appears hypointense on T1c, making it the signal opposite of enhancing tumor on this sequence [REF: BraTS2024 dataset].

**T2w (T2-weighted)** highlights regions of high water content. Peritumoral edema and cerebrospinal fluid appear very bright, making this sequence particularly useful for delineating the extent of infiltration and SNFH.

**T2f (T2 FLAIR)** suppresses the free water signal, rendering cerebrospinal fluid dark while keeping edema and tumor infiltration bright. This makes FLAIR the most informative sequence for identifying SNFH and for distinguishing edema from the resection cavity, which appears dark due to its CSF content [REF: BraTS2024 dataset].

All four sequences are already co-registered to a common voxel space and skull-stripped prior to release. Intensity normalization is performed channel-wise using z-score normalization computed over non-zero brain voxels only, which is the appropriate strategy for MRI data given the absence of a standardized intensity scale across scanners and protocols [REF: BraTS2024 dataset].

### 3.4 Label Schema

BraTS 2024 defines five label values, representing a meaningful evolution from the four-class schema used in BraTS 2021 [REF: BraTS2024 dataset]:

**Label 0 — Background** encompasses all non-brain tissue and accounts for 99.21% of all voxels in the dataset.

**Label 1 — NETC (Necrotic/Non-Enhancing Tumor Core)** corresponds to the necrotic and non-perfused interior of the tumor. It is the rarest foreground label, present in only 44% of cases and constituting 0.011% of voxels on average.

**Label 2 — SNFH (Surrounding Non-Enhancing FLAIR Hyperintensity)** captures peritumoral edema and infiltrated tissue. It is present in all cases and constitutes the largest foreground region by volume.

**Label 3 — ET (Enhancing Tumor)** represents active viable tumor with intact vascularity. It is absent in 24% of cases, corresponding to patients who have achieved a complete response to treatment.

**Label 4 — RC (Resection Cavity)** is a label introduced for the first time in BraTS 2024. It corresponds to the fluid-filled surgical void left after tumor removal and is present in 94% of cases, reflecting the post-treatment nature of the dataset.

The introduction of the RC label has a critical implication for model training. In the BraTS 2021 label mapping convention, which is widely used in existing implementations including the original Swin UNETR codebase, there is no RC class. When this legacy mapping is applied to BraTS 2024 data without modification, RC voxels are incorrectly assigned to the ET channel. In our dataset, this misassignment affects 464,113 RC voxels versus 361,844 actual ET voxels — meaning that more than half of the voxels in the ET training channel would carry the wrong label, teaching the model contradictory signal patterns and causing training to fail [REF: BraTS2024 dataset]. We correct this by applying a custom label transform in which TC = NETC ∪ ET, WT = NETC ∪ SNFH ∪ ET ∪ RC, and ET = ET only.

### 3.5 Class Imbalance and Partial Label Absence

The BraTS 2024 label distribution presents two compounding difficulties for model training. First, the class imbalance is severe: foreground labels collectively account for less than 1% of all voxels, with NETC being so rare that standard cross-entropy loss would overwhelmingly optimize for background prediction. Second, not all labels are present in every case. The following table summarizes the four most common label combination patterns observed in a representative 50-case sample of the dataset [REF: BraTS2024 dataset]:

| Labels present       | Frequency | Clinical interpretation                                    |
| -------------------- | --------- | ---------------------------------------------------------- |
| {NETC, SNFH, ET, RC} | ~38%      | Complete picture — active tumor with resection cavity      |
| {SNFH, ET, RC}       | ~32%      | No necrotic core; ET remains after partial resection       |
| {SNFH, RC}           | ~24%      | Complete response — no active tumor, edema and cavity only |
| {NETC, SNFH, ET}     | ~6%       | Active tumor with no cavity (non-resected or early)        |

Approximately 24% of cases exhibit a complete treatment response, containing no ET or NETC and presenting only SNFH and RC. The statistics cited above were computed from a 50-case exploratory sample; full-dataset statistics are consistent with these proportions [REF: BraTS2024 dataset].

---

## Section 4 — Taxonomy of Methods

### 4.1 Overview

The landscape of deep learning methods for brain tumor segmentation can be organized along two complementary axes. The primary axis concerns the type of feature extraction mechanism employed — pure CNN, pure transformer, or hybrid CNN-transformer. The secondary axis, which is directly relevant to the research direction pursued in this work, concerns the strategy employed for handling the input modalities, specifically whether the method assumes complete modality availability or explicitly handles missing modalities. Based on these two axes, we identify four broad categories. Figure [X] illustrates this taxonomy.

### 4.2 Pure CNN-based Methods

CNN-based methods dominated the brain tumor segmentation literature from approximately 2015 to 2020 and established the encoder-decoder design pattern with skip connections as the foundational architecture for the field. Their defining characteristic is the use of convolutional layers to extract hierarchical spatial features through learned local filters applied across the input volume. The U-Net family — including its 3D volumetric extension, gated attention variants, and the self-configuring nnU-Net framework — constitutes the core of this category and is reviewed in detail in Sections 5.1 and 5.2. The shared limitation of all methods in this category is the bounded receptive field of convolutional operations, which restricts the ability to capture long-range spatial dependencies critical for variable-size tumor delineation [REF: SwinUNETR, UNETR].

### 4.3 Pure Transformer-based Methods

Pure transformer methods replace convolutional feature extraction entirely with self-attention mechanisms, enabling global context modeling from the first layer. Standard ViT suffers from fixed single-scale token resolution and quadratic computational complexity, both of which are prohibitive for high-resolution 3D medical volumes [REF: UNETR]. The Swin Transformer [REF: SwinUNETR] addressed these limitations through local windowed attention and patch merging, producing a hierarchical multi-scale representation at linear complexity. These design choices are reviewed in detail in Section 5.5 as the foundation for the Swin UNETR baseline.

### 4.4 Hybrid CNN-Transformer Methods

Hybrid methods combine convolutional and transformer components within a single architecture, seeking to exploit the complementary strengths of both. Three identifiable sub-types exist, distinguished by the role and placement of the transformer component: transformer confined to the bottleneck (TransBTS [REF: TransBTS]), transformer as the full encoder connected to a CNN decoder (UNETR [REF: UNETR], Swin UNETR [REF: SwinUNETR]), and transformer blocks interleaved within a convolutional pipeline [REF: Recent deep survey]. These sub-types and their representative methods are reviewed in detail in Sections 5.3 through 5.5.

### 4.5 Missing Modality Methods

Methods in the three categories above are predominantly designed and evaluated under the assumption that all four MRI modalities are available at inference time. A dedicated body of work addresses the degradation that occurs when one or more modalities are absent. These methods are reviewed in detail in Section 5.7, in the context of the research direction proposed in this work.

---

## Section 5 — Current Methods

### 5.1 From Fully Convolutional Networks to Encoder-Decoder Designs

The transition from handcrafted feature engineering to end-to-end learned representations marked the first major inflection point in the history of brain tumor segmentation. Early deep learning methods applied standard convolutional neural networks to local image patches, classifying each patch independently based on its surrounding context [REF: Deep learning survey Liu et al.]. While these approaches outperformed prior machine learning methods, they were computationally redundant and failed to exploit the global spatial structure of the input volume.

The introduction of the Fully Convolutional Network (FCN) eliminated the need for patch-based processing by replacing fully connected layers with convolutional ones, enabling end-to-end dense prediction over the entire input in a single forward pass [REF: Deep learning survey Liu et al.]. However, the repeated downsampling operations in FCN-style encoders reduced spatial resolution progressively, and the naive upsampling used in early decoders was insufficient to recover the fine spatial detail needed for precise tumor boundary delineation.

U-Net [REF: UNet] resolved this tension through a symmetric encoder-decoder architecture connected by skip connections. The contracting encoder path captures increasingly abstract semantic representations while reducing spatial resolution, and the expansive decoder path recovers spatial resolution through transposed convolutions. Critically, skip connections concatenate feature maps from corresponding encoder levels directly into the decoder, providing the decoder with access to the high-resolution spatial detail that would otherwise be irretrievably lost during downsampling. This combination of semantic depth and spatial precision proved highly effective for medical image segmentation, and U-Net rapidly became the foundational architecture for the field.

The extension of this design to volumetric data was carried out by 3D U-Net [REF: 3D UNet], which replaced all 2D operations with their 3D counterparts. This modification allows the network to process the full spatial volume simultaneously rather than operating on individual 2D slices, exploiting the inter-slice continuity that is characteristic of MRI acquisitions and that 2D methods are structurally unable to leverage. For brain tumor segmentation specifically, where sub-regions such as the enhancing tumor core and the resection cavity extend coherently across multiple planes, volumetric processing is not merely a convenience but a necessity for accurate delineation. The 3D encoder-decoder with skip connections established by 3D U-Net has since served as the backbone for the overwhelming majority of subsequent methods in the field.

### 5.2 Enriching Local Feature Extraction — Attention and Self-Configuration

With the encoder-decoder paradigm established, subsequent work within the CNN family pursued two broadly different strategies for improving performance: introducing more selective feature integration mechanisms within the existing architecture, and systematically optimizing the engineering decisions surrounding training and preprocessing.

Attention U-Net [REF: Attention UNet] pursued the first strategy by augmenting the skip connections of the standard encoder-decoder with gated attention gates. Rather than passing all encoder feature maps to the decoder unconditionally, attention gates learn to suppress activations in irrelevant spatial regions and amplify those corresponding to the target structure. The attention coefficients are computed from both the encoder feature map and the decoder query signal at each skip connection, producing spatially adaptive feature recalibration. In the context of brain tumor segmentation, where tumor sub-regions occupy only a small fraction of the total brain volume and vary considerably in their spatial extent across patients, this selective integration consistently improves performance on small and irregularly shaped structures such as the enhancing tumor [REF: Attention UNet].

nnU-Net [REF: nnUNet] pursued the second strategy, taking the position that the dominant source of performance variation across methods is not architectural novelty but the quality and consistency of the surrounding engineering decisions. The framework introduces a dataset fingerprinting procedure that extracts key statistical properties — including voxel spacing, image dimensions, class distribution, and median foreground size — and uses these properties to automatically configure the network architecture, patch size, batch size, loss function weighting, data augmentation strategy, and postprocessing steps. The resulting self-configured pipeline, applied on top of a relatively standard 3D U-Net backbone, achieved state-of-the-art or competitive performance across a wide range of medical segmentation benchmarks including multiple BraTS editions, without any task-specific manual tuning [REF: nnUNet]. The success of nnU-Net is an important reminder that architectural complexity does not substitute for principled experimental design, and it serves as the natural CNN baseline against which transformer-based methods should be compared.

Despite these advances, both Attention U-Net and nnU-Net remain fundamentally limited by the local nature of convolutional operations. Attention gates improve the spatial selectivity of feature integration but do not extend the receptive field beyond what the convolutional encoder has already computed. nnU-Net's systematic configuration optimizes the conditions under which a CNN operates but cannot overcome its intrinsic architectural constraints. Accurately segmenting tumors with large and variable spatial extent, reasoning about the relative positions of tumor components, and resolving ambiguities that require global anatomical context all remain difficult within a purely convolutional framework.

### 5.3 Introducing Global Context — Transformers at the Bottleneck

The first attempt to introduce global context modeling into a 3D CNN pipeline for brain tumor segmentation was made by TransBTS [REF: TransBTS]. The architecture retains the 3D CNN encoder-decoder structure established by prior work but inserts a standard multi-head self-attention transformer at the bottleneck — the deepest and spatially coarsest level of the encoder. At this point, the feature maps have been downsampled to their lowest resolution and highest semantic abstraction, and their spatial dimensions are small enough that reshaping them into a token sequence and computing global self-attention becomes computationally tractable. A feature mapping module projects the transformer output back into a 4D feature map, which is then handed off to the CNN decoder for progressive upsampling and skip-connection-based feature fusion.

The design reflects a deliberate and pragmatic trade-off. Confining the transformer to the bottleneck limits the data requirements and computational cost associated with training self-attention mechanisms, while still introducing global dependency modeling at the level of semantic features. The CNN encoder retains full responsibility for local spatial feature extraction, a task for which convolutional operations are sample-efficient and well-understood. Evaluated on BraTS 2019 and BraTS 2020, TransBTS achieved competitive or superior performance relative to prior 3D CNN methods, validating the hypothesis that global context modeling at the bottleneck provides meaningful complementary information [REF: TransBTS].

The limitation of this design is that the transformer operates exclusively after spatial resolution has been reduced substantially by the CNN encoder. The local spatial features extracted at the earlier encoder stages — which carry the fine-grained detail critical for precise boundary delineation — are never processed by the transformer. Global self-attention therefore influences the decoder only through the bottleneck representation, and its effect on the finer-scale features propagated through skip connections is indirect at best.

### 5.4 Transformers as the Encoder — Full Sequence-to-Sequence Segmentation

UNETR [REF: UNETR] answered the limitation of TransBTS by replacing the CNN encoder entirely with a pure ViT encoder. The 3D input volume is partitioned into non-overlapping cubic patches, each flattened and linearly projected into a token embedding. A standard ViT processes the resulting sequence through a stack of transformer blocks, with global self-attention computed across all tokens at every layer. Feature representations are extracted from the transformer at evenly spaced layer intervals, reshaped back into 3D spatial feature maps, and connected to a CNN decoder via skip connections at corresponding resolution levels. The decoder uses residual convolutional blocks and transposed convolutions to progressively upsample these representations and produce the final voxel-wise segmentation [REF: UNETR].

This design represents a fundamental shift in how the segmentation problem is framed. By processing the entire volume as a token sequence from the first layer, UNETR ensures that global spatial dependencies are modeled throughout the entire feature extraction process rather than only at the bottleneck. The formulation of 3D volumetric segmentation as a sequence-to-sequence prediction problem provides a clean and principled framework for applying transformer encoders to medical volumes. UNETR demonstrated competitive performance on brain tumor and multi-organ segmentation benchmarks, establishing the viability of pure transformer encoders for 3D medical image segmentation [REF: UNETR].

However, UNETR inherits a structural limitation from standard ViT: all transformer layers operate on tokens derived from the same initial patch partitioning, at a single fixed spatial resolution. The hierarchical multi-scale feature representations that CNN encoders produce naturally — and that encoder-decoder architectures exploit through skip connections at multiple resolution levels — are absent within the transformer encoder itself. This constraint limits the quality of spatial detail recoverable by the decoder and motivates the transition to hierarchical transformer encoders.

### 5.5 Hierarchical Transformers — Bridging Local and Global

The Swin Transformer [REF: SwinUNETR], proposed by Liu et al., addressed the multi-scale limitation of standard ViT through two architectural modifications that together make it substantially more suitable as an encoder for dense prediction tasks. First, self-attention is restricted to local non-overlapping windows of fixed size rather than being computed globally, reducing computational complexity from quadratic to linear with respect to the number of tokens. Second, a shifted windowing scheme displaces the window boundaries by half the window size in alternating transformer blocks, introducing connections between tokens in neighboring windows and enabling information propagation across the entire feature map without reintroducing global attention. Patch merging layers between stages progressively halve the spatial resolution and double the feature dimensionality, producing a hierarchical pyramid of feature representations at four scales — directly analogous to the feature pyramid of a CNN encoder.

These properties resolve the two core limitations of UNETR simultaneously. The hierarchical structure provides genuinely multi-scale features that can be connected to the decoder at multiple resolution levels via skip connections, recovering the spatial detail that single-scale ViT encoders cannot supply. The local windowed attention with shifted partitioning recovers cross-window connectivity while maintaining linear complexity, making the encoder computationally tractable for high-resolution 3D medical volumes. Together, these properties establish the Swin Transformer as the natural encoder backbone for a hybrid architecture that combines the global context modeling of transformers with the spatial precision requirements of dense medical image segmentation. The specific realization of this combination in Swin UNETR is the subject of Section 6.

### 5.6 Quantitative Comparison

Table [X] summarizes the performance of the key methods reviewed in this section, reported on the BraTS editions on which they were originally evaluated. Dice scores are taken directly from the respective papers and reported as mean DSC values over the validation or test sets of the corresponding BraTS edition. Methods for which no standardized BraTS validation scores were reported in the original papers are excluded from this table.

| Method                      | Year | BraTS edition | ET DSC | TC DSC | WT DSC |
| --------------------------- | ---- | ------------- | ------ | ------ | ------ |
| nnU-Net [REF: nnUNet]       | 2021 | BraTS 2021    | 0.810  | 0.805  | 0.912  |
| TransBTS [REF: TransBTS]    | 2021 | BraTS 2019    | 0.787  | 0.826  | 0.900  |
| UNETR [REF: UNETR]          | 2022 | BraTS 2021    | 0.813  | 0.819  | 0.920  |
| Swin UNETR [REF: SwinUNETR] | 2022 | BraTS 2021    | 0.832  | 0.825  | 0.924  |

_Note: Scores across different BraTS editions are not directly comparable due to differences in dataset composition and evaluation protocols. The table is intended to illustrate the relative progression of methods rather than to provide a head-to-head comparison._

### 5.7 Handling Missing Modalities

The methods reviewed in the preceding subsections share a common assumption: that all four MRI modalities are available at both training and inference time. In clinical practice, this assumption is frequently violated. Patients with renal insufficiency or contrast agent allergies cannot receive gadolinium, making T1c unavailable. Scanner failures, motion artifacts, and inter-institutional protocol differences result in incomplete acquisitions across a non-trivial fraction of clinical cases [REF: Recent deep survey]. When a standard model trained on complete four-modality inputs receives a zero-filled channel in place of a missing modality, the resulting distribution shift at the patch embedding level causes a substantial degradation in segmentation performance.

RFNet, proposed by Ding et al. [REF: RFNet ICCV 2021], was among the first methods to explicitly address cross-modal latent space learning for incomplete multi-modal segmentation. Rather than treating the available modalities as a fixed concatenated input, RFNet learns region-aware fusion representations that exploit shared information across modalities while remaining robust to the absence of individual channels. Evaluated on BraTS 2020, the method reported a whole tumor Dice score of 91.11% with all four modalities available, degrading to 87.32% when only FLAIR was present — a gap that illustrates how severely even the most forgiving sub-region is affected by modality absence [REF: Recent deep survey].

mmFormer, proposed by Zhang et al. [REF: mmFormer MICCAI 2022], introduced a multimodal medical transformer specifically designed for the incomplete modality setting. The architecture employs two types of transformer blocks operating at different levels of abstraction: modality-internal blocks that model long-range dependencies within each individual modality, and modality-inter blocks that capture correlations between modalities. This dual-level design allows the model to learn both modality-specific features and cross-modal relationships independently, so that when a modality is absent, the modality-inter representations can still be constructed from the remaining inputs without the feature bias introduced by zero-padding a missing channel [REF: Liu et al. PRCV 2025].

Liu et al. [REF: Liu et al. PRCV 2025] proposed a framework based on multi-expert collaboration that takes a qualitatively different approach to the problem. The method observes that existing shared-feature extraction methods struggle to distinguish between genuinely shared cross-modal information and redundant information introduced by treating missing modalities as zero features. To address this, independent 3D U-Net encoders are trained for each modality, and a mixture-of-experts module dynamically selects the most appropriate subset of experts based on the specific pattern of available modalities at inference time. A complementary frequency domain expert applies Fast Fourier Transform filtering to suppress low-amplitude redundant components in the fused feature representation, retaining only those frequency components most relevant to tumor discrimination. Unimodal transformer experts further supplement the multi-modal representations with modality-specific features. The full framework was evaluated on BraTS 2018 and BraTS 2020, achieving improvements of 1.5% and 1.6% in whole tumor and tumor core Dice respectively over prior methods across all 15 possible modality combinations [REF: Liu et al. PRCV 2025].

Training-time modality dropout is a simpler strategy that requires no architectural modifications: during training, individual input channels are randomly zeroed out according to a binary availability mask, forcing the model to learn representations that do not depend on the consistent presence of any single modality [REF: Deep learning survey Liu et al.]. At inference time, the missing channel is represented by a zero-filled volume, consistent with the training distribution. This approach is the most directly applicable to an existing pretrained architecture such as Swin UNETR, since it requires only a change to the data loading pipeline rather than a redesign of the network. The specific dropout probability, per-sample versus per-batch application, and the question of whether to drop a single modality or multiple modalities simultaneously are design choices that affect the trade-off between full-modality performance and missing-modality robustness, and are examined in our proposed improvement in Section 7.

Despite the contributions of these methods, all existing missing-modality work has been developed and evaluated exclusively on pre-treatment BraTS datasets. The post-treatment setting of BraTS 2024 introduces a qualitatively different challenge: T1c is not merely one of four informative modalities but the sole reliable discriminator between enhancing tumor and resection cavity, two labels with opposite signal characteristics on T1c that are clinically and semantically distinct. The consequences of T1c absence in this setting are therefore substantially more severe than in pre-treatment segmentation, where no such signal opposition exists. To our knowledge, no existing work has evaluated or addressed missing-modality robustness in the post-treatment BraTS 2024 setting. We address this gap by proposing a modality-dropout training strategy applied to the Swin UNETR baseline, which is described in Section 7.

---

_Sections 6, 7, and 8 to be added upon completion of baseline experiments._
