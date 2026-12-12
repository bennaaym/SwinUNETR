"""Model construction shared by training and configurable evaluation."""

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from monai.networks.blocks import PatchEmbed, UnetrUpBlock
from monai.networks.blocks.dynunet_block import UnetOutBlock, UnetResBlock
from monai.networks.nets import SwinUNETR
from monai.networks.nets.swin_unetr import BasicLayer
from c4 import MultiPrototypeLoss, OnlineHardMiner, ProjectionHead3d, SampledSupConLoss


SWINUNETR = "swinunetr"
SWINUNETR_B2 = "swinunetr_b2"
SWINUNETR_B3 = "swinunetr_b3"

# MONAI 1.1.0 SwinUNETR.forward names the output of encoder10 ``dec4`` and
# passes it directly to decoder5 as the decoder's deepest input.
DEEPEST_ENCODER_FEATURE_LEVEL = "deepest_encoder"
DEEPEST_ENCODER_FEATURE_TENSOR = "dec4 (encoder10 output)"
C4_FEATURE_LEVEL = "48"
C4_FEATURE_TENSOR = "enc1 (encoder2 output)"


def _module_output_channels(module):
    """Infer a module's output width from its actual final convolution."""
    convolution_channels = [
        child.out_channels
        for child in module.modules()
        if isinstance(child, (nn.Conv1d, nn.Conv2d, nn.Conv3d))
    ]
    if not convolution_channels:
        raise ValueError("Could not infer the deepest encoder channel count")
    return convolution_channels[-1]


class LesionPresenceSwinUNETR(SwinUNETR):
    """SwinUNETR with a training-only ET/TC crop-presence classifier."""

    allows_missing_compensation_weights = True
    compensation_state_prefixes = ("presence_head.",)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        channels = _module_output_channels(self.encoder10)
        self.presence_feature_channels = channels
        self.presence_head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(1),
            nn.Linear(channels, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 2),
        )

    def forward(self, x_in, return_presence=False):
        if not return_presence:
            return super().forward(x_in)
        captured = []

        def capture_deep_feature(_module, _inputs, output):
            captured.append(output)

        handle = self.encoder10.register_forward_hook(capture_deep_feature)
        try:
            logits = super().forward(x_in)
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError(f"Expected one deepest encoder feature, captured {len(captured)}")
        return logits, self.presence_head(captured[0])


class C4SwinUNETR(SwinUNETR):
    """Opt-in C4 specialist; ordinary forward remains stock SwinUNETR."""

    allows_missing_compensation_weights = True
    report_initialized_checkpoint_parameters = True
    compensation_state_prefixes = ("prototype_head.", "supcon_head.", "prototype_loss.")

    def __init__(self, *args, contrastive, **kwargs):
        feature_size = int(kwargs.get("feature_size", 48))
        super().__init__(*args, **kwargs)
        if str(contrastive.get("feature_level", "48")) != C4_FEATURE_LEVEL:
            raise ValueError("C4 currently supports contrastive.feature_level='48'")
        embedding_dim = int(contrastive.get("embedding_dim", 64))
        self.c4_feature_channels = feature_size
        self.prototype_head = ProjectionHead3d(feature_size, embedding_dim)
        self.supcon_head = ProjectionHead3d(feature_size, embedding_dim)
        prototype_config = contrastive.get("prototypes", {})
        self.prototype_loss = MultiPrototypeLoss(
            embedding_dim=embedding_dim,
            classes=int(prototype_config.get("classes", 4)),
            prototypes_per_class=int(prototype_config.get("prototypes_per_class", 2)),
            temperature=float(prototype_config.get("temperature", 0.1)),
        )
        supcon_config = contrastive.get("supcon", {})
        self.supcon_loss = SampledSupConLoss(
            temperature=float(supcon_config.get("temperature", 0.1)),
            prototype_aware_positives=bool(
                supcon_config.get("prototype_aware_positives", True)
            ),
            class_balanced_anchors=supcon_config.get("class_balanced_anchors", False),
        )
        mining = contrastive.get("mining", {})
        self.c4_miner = OnlineHardMiner(
            samples_per_crop=int(mining.get("samples_per_crop", 1024)),
            random_fraction=float(mining.get("random_fraction", 0.5)),
            hard_fraction=float(mining.get("hard_fraction", 0.5)),
            et_core_hard_fraction=mining.get("et_core_hard_fraction", 0.0),
            fair_random_allocation=contrastive.get("image_support") == "pre_intensity_bbox",
        )

    def forward(self, x_in, return_c4=False):
        if not return_c4:
            return super().forward(x_in)
        return self.forward_c4(x_in)

    def forward_c4(self, x_in):
        captured = []
        handle = self.encoder2.register_forward_hook(
            lambda _module, _inputs, output: captured.append(output)
        )
        try:
            logits = super().forward(x_in)
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError(f"Expected one encoder2 feature, captured {len(captured)}")
        feature = captured[0]
        return {
            "logits": logits,
            "feature": feature,
            "prototype_embedding": self.prototype_head(feature),
            "supcon_embedding": self.supcon_head(feature),
        }


class T1cReconRefineSwinUNETR(SwinUNETR):
    """Three-channel specialist with auxiliary T1c reconstruction and ET/TC refinement."""

    allows_missing_compensation_weights = True
    report_initialized_checkpoint_parameters = True
    compensation_state_prefixes = ("t1c_decoder", "t1c_out_", "refinement_")

    def __init__(
        self,
        *args,
        enable_t1c_reconstruction=True,
        enable_refinement=True,
        reconstruction_deep_supervision=True,
        use_reconstruction_features_for_refinement=False,
        **kwargs,
    ):
        feature_size = kwargs.get("feature_size", 24)
        super().__init__(*args, **kwargs)
        self.enable_t1c_reconstruction = bool(enable_t1c_reconstruction)
        self.enable_refinement = bool(enable_refinement)
        self.reconstruction_deep_supervision = bool(reconstruction_deep_supervision)
        self.use_reconstruction_features_for_refinement = bool(
            use_reconstruction_features_for_refinement
        )
        if self.use_reconstruction_features_for_refinement and not (
            self.enable_t1c_reconstruction and self.enable_refinement
        ):
            raise ValueError(
                "Reconstruction-guided refinement requires both reconstruction and refinement"
            )

        if self.enable_t1c_reconstruction:
            up_kwargs = dict(
                spatial_dims=3,
                kernel_size=3,
                upsample_kernel_size=2,
                norm_name="instance",
                res_block=True,
            )
            self.t1c_decoder5 = UnetrUpBlock(
                in_channels=feature_size * 16, out_channels=feature_size * 8, **up_kwargs
            )
            self.t1c_decoder4 = UnetrUpBlock(
                in_channels=feature_size * 8, out_channels=feature_size * 4, **up_kwargs
            )
            self.t1c_decoder3 = UnetrUpBlock(
                in_channels=feature_size * 4, out_channels=feature_size * 2, **up_kwargs
            )
            self.t1c_decoder2 = UnetrUpBlock(
                in_channels=feature_size * 2, out_channels=feature_size, **up_kwargs
            )
            self.t1c_decoder1 = UnetrUpBlock(
                in_channels=feature_size, out_channels=feature_size, **up_kwargs
            )
            self.t1c_out_low = UnetOutBlock(3, feature_size * 4, 1)
            self.t1c_out_mid = UnetOutBlock(3, feature_size, 1)
            self.t1c_out_full = UnetOutBlock(3, feature_size, 1)

        if self.enable_refinement:
            refinement_input_channels = feature_size + 3
            if self.use_reconstruction_features_for_refinement:
                refinement_input_channels += feature_size
            self.refinement_block1 = UnetResBlock(
                spatial_dims=3,
                in_channels=refinement_input_channels,
                out_channels=feature_size,
                kernel_size=3,
                stride=1,
                norm_name="instance",
            )
            self.refinement_block2 = UnetResBlock(
                spatial_dims=3,
                in_channels=feature_size,
                out_channels=feature_size,
                kernel_size=3,
                stride=1,
                norm_name="instance",
            )
            self.refinement_out = UnetOutBlock(3, feature_size, 2)

    def forward(self, x_in, return_aux=False, reconstruction_only=False, coarse_only=False):
        # MONAI 1.1.0 SwinUNETR's encoder and segmentation decoder.
        hidden_states_out = self.swinViT(x_in, self.normalize)
        enc0 = self.encoder1(x_in)
        enc1 = self.encoder2(hidden_states_out[0])
        enc2 = self.encoder3(hidden_states_out[1])
        enc3 = self.encoder4(hidden_states_out[2])
        dec4 = self.encoder10(hidden_states_out[4])

        dec3 = self.decoder5(dec4, hidden_states_out[3])
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, enc2)
        dec0 = self.decoder2(dec1, enc1)
        high_resolution_feature = self.decoder1(dec0, enc0)
        coarse_logits = self.out(high_resolution_feature)
        if coarse_only:
            return coarse_logits

        reconstructions = {}
        recon_full = None
        reconstruction_features_required = (
            return_aux
            or reconstruction_only
            or self.use_reconstruction_features_for_refinement
        )
        if self.enable_t1c_reconstruction and reconstruction_features_required:
            recon3 = self.t1c_decoder5(dec4, hidden_states_out[3])
            recon2 = self.t1c_decoder4(recon3, enc3)
            recon1 = self.t1c_decoder3(recon2, enc2)
            recon0 = self.t1c_decoder2(recon1, enc1)
            recon_full = self.t1c_decoder1(recon0, enc0)
            if return_aux or reconstruction_only:
                reconstructions = {
                    "low": self.t1c_out_low(recon2),
                    "mid": self.t1c_out_mid(recon0),
                    "full": self.t1c_out_full(recon_full),
                }
            if reconstruction_only:
                return reconstructions["full"]
        elif reconstruction_only:
            raise RuntimeError("T1c reconstruction is disabled")

        refined_logits = coarse_logits[:, (0, 2)]
        if self.enable_refinement:
            hierarchy_probabilities = torch.sigmoid(coarse_logits[:, (1, 0, 2)])
            refinement_features = [high_resolution_feature]
            if self.use_reconstruction_features_for_refinement:
                refinement_features.append(recon_full)
            refinement_features.append(hierarchy_probabilities)
            refinement_input = torch.cat(refinement_features, dim=1)
            correction = self.refinement_out(
                self.refinement_block2(self.refinement_block1(refinement_input))
            )
            refined_logits = refined_logits + correction

        final_logits = torch.cat(
            (refined_logits[:, 0:1], coarse_logits[:, 1:2], refined_logits[:, 1:2]),
            dim=1,
        )
        if not return_aux:
            return final_logits
        return {
            "final_logits": final_logits,
            "coarse_logits": coarse_logits,
            "refined_tc_et_logits": refined_logits,
            "t1c_reconstructions": reconstructions,
            "t1c_reconstruction_feature": recon_full,
        }


class LatentAttentionBlock(nn.Module):
    """Shape-preserving spatial/channel attention used inside latent completion."""

    def __init__(self, channels):
        super().__init__()
        reduced = max(channels // 4, 8)
        self.spatial = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
            nn.GELU(),
            nn.Conv3d(channels, channels, kernel_size=1, bias=False),
        )
        self.channel = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, reduced, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(reduced, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, feature):
        attended = self.spatial(feature)
        return feature + attended * self.channel(attended)


class LatentT1cMapper(nn.Module):
    """Deep residual/attention mapper predicting one teacher-aligned latent feature."""

    def __init__(self, channels, hidden_channels):
        super().__init__()
        self.input_projection = nn.Conv3d(channels, hidden_channels, kernel_size=1, bias=False)
        self.residual1 = UnetResBlock(3, hidden_channels, hidden_channels, 3, 1, "instance")
        self.attention1 = LatentAttentionBlock(hidden_channels)
        self.attention2 = LatentAttentionBlock(hidden_channels)
        self.residual2 = UnetResBlock(3, hidden_channels, hidden_channels, 3, 1, "instance")
        self.output_projection = nn.Conv3d(hidden_channels, channels, kernel_size=1)

    def forward(self, feature):
        hidden = self.input_projection(feature)
        hidden = self.residual1(hidden)
        hidden = self.attention1(hidden)
        hidden = self.attention2(hidden)
        hidden = self.residual2(hidden)
        return self.output_projection(hidden)


class LatentConvRefinement(nn.Module):
    """Residual 3D convolutional refinement, with an optional 96^3 bottleneck."""

    def __init__(self, channels, memory_efficient=False):
        super().__init__()
        self.memory_efficient = bool(memory_efficient)
        if memory_efficient:
            hidden_channels = max(channels // 2, 24)
            self.block = nn.Sequential(
                nn.Conv3d(channels, hidden_channels, kernel_size=1, bias=False),
                nn.InstanceNorm3d(hidden_channels, affine=True),
                nn.GELU(),
                nn.Conv3d(
                    hidden_channels,
                    hidden_channels,
                    kernel_size=3,
                    padding=1,
                    groups=hidden_channels,
                    bias=False,
                ),
                nn.InstanceNorm3d(hidden_channels, affine=True),
                nn.GELU(),
                nn.Conv3d(hidden_channels, channels, kernel_size=1, bias=False),
            )
        else:
            self.block = UnetResBlock(3, channels, channels, 3, 1, "instance")

    def forward(self, feature):
        refined = self.block(feature)
        return feature + refined if self.memory_efficient else refined


class WindowedSwinLatentT1cMapper(nn.Module):
    """Teacher-aligned latent mapper using genuine shifted-window 3D self-attention."""

    def __init__(
        self,
        in_channels,
        hidden_channels,
        depth,
        num_heads,
        window_size,
        mlp_ratio,
        use_checkpoint=True,
        memory_efficient_refinement=False,
    ):
        super().__init__()
        if hidden_channels % num_heads:
            raise ValueError("Latent mapper hidden_channels must be divisible by num_heads")
        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.out_channels = int(in_channels)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.window_size = tuple(int(value) for value in window_size)
        self.mlp_ratio = float(mlp_ratio)
        self.use_checkpoint = bool(use_checkpoint)
        self.input_projection = nn.Conv3d(
            self.in_channels, self.hidden_channels, kernel_size=1, bias=False
        )
        self.transformer = BasicLayer(
            dim=self.hidden_channels,
            depth=self.depth,
            num_heads=self.num_heads,
            window_size=self.window_size,
            drop_path=[0.0] * self.depth,
            mlp_ratio=self.mlp_ratio,
            qkv_bias=True,
            drop=0.0,
            attn_drop=0.0,
            downsample=None,
            # MONAI 1.1 checkpoints individual blocks in reentrant mode, which
            # is incompatible with the first-batch torch.autograd.grad path
            # verification.  The complete layer is checkpointed below with
            # the modern non-reentrant implementation instead.
            use_checkpoint=False,
        )
        self.conv_refinement = LatentConvRefinement(
            self.hidden_channels, memory_efficient=memory_efficient_refinement
        )
        self.output_projection = nn.Conv3d(
            self.hidden_channels, self.out_channels, kernel_size=1
        )

    def forward(self, feature):
        hidden = self.input_projection(feature)
        if self.use_checkpoint and self.training:
            hidden = checkpoint(self.transformer, hidden, use_reentrant=False)
        else:
            hidden = self.transformer(hidden)
        hidden = self.conv_refinement(hidden)
        return self.output_projection(hidden)


class HierarchicalWindowedT1cMapper(nn.Module):
    """Windowed mapper with learned coarse-to-fine pseudo-T1c conditioning."""

    def __init__(self, in_channels, context_channels=None, **mapper_kwargs):
        super().__init__()
        self.in_channels = int(in_channels)
        self.context_channels = int(context_channels or 0)
        if self.context_channels:
            self.context_projection = nn.Sequential(
                nn.Conv3d(self.context_channels, self.in_channels, kernel_size=1, bias=False),
                nn.InstanceNorm3d(self.in_channels, affine=True),
                nn.GELU(),
            )
            self.fusion_projection = nn.Sequential(
                nn.Conv3d(self.in_channels * 2, self.in_channels, kernel_size=1, bias=False),
                nn.InstanceNorm3d(self.in_channels, affine=True),
                nn.GELU(),
            )
        else:
            self.context_projection = None
            self.fusion_projection = None
        self.mapper = WindowedSwinLatentT1cMapper(
            in_channels=self.in_channels, **mapper_kwargs
        )
        for attribute in (
            "hidden_channels", "out_channels", "depth", "num_heads", "window_size",
            "mlp_ratio", "use_checkpoint",
        ):
            setattr(self, attribute, getattr(self.mapper, attribute))

    @property
    def input_projection(self):
        return self.mapper.input_projection

    @property
    def output_projection(self):
        return self.mapper.output_projection

    @property
    def transformer(self):
        return self.mapper.transformer

    def forward(self, observed, coarse_context=None):
        aligned_context = None
        mapper_input = observed
        if self.context_projection is not None:
            if coarse_context is None:
                raise RuntimeError("Hierarchical mapper requires its upsampled coarse context")
            aligned_context = self.context_projection(coarse_context)
            mapper_input = self.fusion_projection(
                torch.cat((observed, aligned_context), dim=1)
            )
        pseudo = self.mapper(mapper_input)
        return pseudo, aligned_context, mapper_input


class UncertaintyRegionFusion(nn.Module):
    """Reliability- and tumor-core-aware residual pseudo-T1c injection."""

    def __init__(
        self,
        channels,
        alpha_init=0.1,
        logvar_min=-6.0,
        logvar_max=3.0,
        mode="region_multiplicative",
        beta_region=1.0,
    ):
        super().__init__()
        region_channels = max(channels // 4, 16)
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)
        self.mode = str(mode)
        self.beta_region = float(beta_region)
        if self.mode not in {"region_multiplicative", "region_enhanced"}:
            raise ValueError(f"Unsupported uncertainty-region fusion mode '{self.mode}'")
        # One spatial uncertainty value is shared across latent channels. This
        # preserves heteroscedastic weighting while avoiding several additional
        # C-channel 96^3 tensors at the highest-resolution scale.
        self.uncertainty_head = nn.Conv3d(channels, 1, kernel_size=1)
        self.region_head = nn.Sequential(
            nn.Conv3d(channels, region_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(region_channels, affine=True),
            nn.GELU(),
            nn.Conv3d(region_channels, 1, kernel_size=1),
        )
        self.pseudo_projection = nn.Conv3d(channels, channels, kernel_size=1, bias=False)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, observed, pseudo):
        log_variance = self.uncertainty_head(pseudo).clamp(
            min=self.logvar_min, max=self.logvar_max
        )
        variance = torch.exp(log_variance)
        reliability = torch.exp(-variance).clamp(0.0, 1.0)
        region_logits = self.region_head(observed)
        region_attention = torch.sigmoid(region_logits)
        projected_pseudo = self.pseudo_projection(pseudo)
        if self.mode == "region_enhanced":
            # A=0 preserves the base correction; A=1 enhances it by
            # 1 + beta_region in tumor-core-relevant locations.
            effective_gate = reliability * (1.0 + self.beta_region * region_attention)
        else:
            effective_gate = region_attention * reliability
        unscaled_correction = effective_gate * projected_pseudo
        correction = self.alpha * unscaled_correction
        return observed + correction, {
            "log_variance": log_variance,
            "variance": variance,
            "reliability": reliability,
            "region_attention": region_attention,
            "region_logits": region_logits,
            "effective_gate": effective_gate,
            "raw_correction": unscaled_correction,
            "correction": correction,
            "alpha": self.alpha,
        }


class ReliabilityGatedFusion(nn.Module):
    """Channel- and spatial-aware residual fusion of pseudo-T1c features."""

    def __init__(self, channels):
        super().__init__()
        gate_channels = max(channels // 4, 16)
        reduced = max(gate_channels // 2, 8)
        self.pseudo_projection = nn.Conv3d(channels, channels, kernel_size=1, bias=False)
        self.gate_features = nn.Sequential(
            nn.Conv3d(channels * 2, gate_channels, kernel_size=1, bias=False),
            nn.InstanceNorm3d(gate_channels, affine=True),
            nn.GELU(),
            nn.Conv3d(
                gate_channels,
                gate_channels,
                kernel_size=3,
                padding=1,
                groups=gate_channels,
                bias=False,
            ),
            nn.InstanceNorm3d(gate_channels, affine=True),
            nn.GELU(),
        )
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(gate_channels, reduced, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(reduced, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv3d(gate_channels, 1, kernel_size=1), nn.Sigmoid()
        )

    def forward(self, observed, pseudo):
        gate_features = self.gate_features(torch.cat((observed, pseudo), dim=1))
        gate = self.channel_gate(gate_features) * self.spatial_gate(gate_features)
        correction = gate * self.pseudo_projection(pseudo)
        return observed + correction, gate, correction


class LatentT1cFusionSwinUNETR(SwinUNETR):
    """Frozen specialist backbone with learned T1c completion on 24/48/96 skips."""

    allows_missing_compensation_weights = True
    report_initialized_checkpoint_parameters = True
    compensation_state_prefixes = ("latent_mappers.", "latent_fusions.")
    latent_scale_channels = {"24": 96, "48": 48, "96": 48}

    def __init__(self, *args, latent_config=None, **kwargs):
        feature_size = kwargs.get("feature_size", 24)
        super().__init__(*args, **kwargs)
        latent_config = latent_config or {}
        self.latent_mapper_architecture = latent_config.get(
            "architecture", "residual_attention"
        )
        channels = {"24": feature_size * 2, "48": feature_size, "96": feature_size}
        self.latent_scale_channels = channels
        if self.latent_mapper_architecture == "residual_attention":
            self.latent_mappers = nn.ModuleDict(
                {
                    scale: LatentT1cMapper(width, max(width // 2, 24))
                    for scale, width in channels.items()
                }
            )
        elif self.latent_mapper_architecture == "swin_windowed":
            mapper_configs = latent_config["mapper_configs"]
            self.latent_mappers = nn.ModuleDict(
                {
                    scale: WindowedSwinLatentT1cMapper(
                        in_channels=width,
                        hidden_channels=mapper_configs[scale]["hidden_channels"],
                        depth=mapper_configs[scale]["depth"],
                        num_heads=mapper_configs[scale]["num_heads"],
                        window_size=mapper_configs[scale]["window_size"],
                        mlp_ratio=mapper_configs[scale]["mlp_ratio"],
                        use_checkpoint=mapper_configs[scale].get("use_checkpoint", True),
                        memory_efficient_refinement=(scale == "96"),
                    )
                    for scale, width in channels.items()
                }
            )
        elif self.latent_mapper_architecture == "hierarchical_uncertainty_region":
            mapper_configs = latent_config["mapper_configs"]
            context_channels = {"24": None, "48": channels["24"], "96": channels["48"]}
            self.latent_mappers = nn.ModuleDict(
                {
                    scale: HierarchicalWindowedT1cMapper(
                        in_channels=width,
                        context_channels=context_channels[scale],
                        hidden_channels=mapper_configs[scale]["hidden_channels"],
                        depth=mapper_configs[scale]["depth"],
                        num_heads=mapper_configs[scale]["num_heads"],
                        window_size=mapper_configs[scale]["window_size"],
                        mlp_ratio=mapper_configs[scale]["mlp_ratio"],
                        use_checkpoint=mapper_configs[scale].get("use_checkpoint", True),
                        memory_efficient_refinement=(scale == "96"),
                    )
                    for scale, width in channels.items()
                }
            )
        else:
            raise ValueError(
                f"Unsupported latent mapper architecture '{self.latent_mapper_architecture}'"
            )
        if self.latent_mapper_architecture == "hierarchical_uncertainty_region":
            uncertainty = latent_config["uncertainty"]
            fusion_config = latent_config.get("fusion", {})
            self.latent_fusions = nn.ModuleDict(
                {
                    scale: UncertaintyRegionFusion(
                        width,
                        alpha_init=latent_config.get("alpha_init", 0.1),
                        logvar_min=uncertainty["logvar_min"],
                        logvar_max=uncertainty["logvar_max"],
                        mode=fusion_config.get("mode", "region_multiplicative"),
                        beta_region=latent_config.get("beta_region", 1.0),
                    )
                    for scale, width in channels.items()
                }
            )
        else:
            self.latent_fusions = nn.ModuleDict(
                {scale: ReliabilityGatedFusion(width) for scale, width in channels.items()}
            )

    def forward(self, x_in, return_latent=False):
        hidden_states_out = self.swinViT(x_in, self.normalize)
        enc0 = self.encoder1(x_in)
        enc1 = self.encoder2(hidden_states_out[0])
        enc2 = self.encoder3(hidden_states_out[1])
        enc3 = self.encoder4(hidden_states_out[2])
        dec4 = self.encoder10(hidden_states_out[4])
        observed = {"24": enc2, "48": enc1, "96": enc0}
        pseudo, fused, gates, corrections = {}, {}, {}, {}
        hierarchy = {}
        fusion_states = {}
        if self.latent_mapper_architecture == "hierarchical_uncertainty_region":
            pseudo["24"], hierarchy["24"], _input24 = self.latent_mappers["24"](
                observed["24"]
            )
            up24 = F.interpolate(
                pseudo["24"], size=observed["48"].shape[2:], mode="trilinear", align_corners=False
            )
            pseudo["48"], hierarchy["48"], _input48 = self.latent_mappers["48"](
                observed["48"], up24
            )
            up48 = F.interpolate(
                pseudo["48"], size=observed["96"].shape[2:], mode="trilinear", align_corners=False
            )
            pseudo["96"], hierarchy["96"], _input96 = self.latent_mappers["96"](
                observed["96"], up48
            )
            hierarchy.update(up_P24=up24, up_P48=up48)
            for scale in ("24", "48", "96"):
                fused[scale], fusion_states[scale] = self.latent_fusions[scale](
                    observed[scale], pseudo[scale]
                )
                gates[scale] = fusion_states[scale]["effective_gate"]
                corrections[scale] = fusion_states[scale]["correction"]
        else:
            for scale in ("24", "48", "96"):
                pseudo[scale] = self.latent_mappers[scale](observed[scale])
                fused[scale], gates[scale], corrections[scale] = self.latent_fusions[scale](
                    observed[scale], pseudo[scale]
                )
        dec3 = self.decoder5(dec4, hidden_states_out[3])
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, fused["24"])
        dec0 = self.decoder2(dec1, fused["48"])
        out = self.decoder1(dec0, fused["96"])
        logits = self.out(out)
        if not return_latent:
            return logits
        return logits, {
            "observed": observed,
            "pseudo": pseudo,
            "fused": fused,
            "gates": gates,
            "corrections": corrections,
            "hierarchy": hierarchy,
            "fusion_states": fusion_states,
        }


class DeepFeatureCompensation(nn.Module):
    """Small shape-preserving residual predictor used only by B4c."""

    def __init__(self, channels, zero_init_output=True):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
            nn.GELU(),
            nn.Conv3d(channels, channels, kernel_size=1, bias=True),
        )
        if zero_init_output:
            nn.init.zeros_(self.layers[-1].weight)
            nn.init.zeros_(self.layers[-1].bias)

    def forward(self, feature):
        return self.layers(feature)


class FeatureCompensatedSwinUNETR(SwinUNETR):
    """B4c student that replaces ``dec4`` by ``dec4 + C(dec4)`` for no-T1c.

    With no modality mask (or any mask other than no-T1c), ``forward`` calls
    MONAI's stock implementation. Thus legacy model construction and forward
    contracts remain unchanged, and B4c's non-no-T1c path is stock too.
    """

    supports_modality_mask = True
    allows_missing_compensation_weights = True

    def __init__(self, *args, zero_init_output=True, **kwargs):
        feature_size = kwargs.get("feature_size", 24)
        super().__init__(*args, **kwargs)
        self.feature_compensation = DeepFeatureCompensation(
            feature_size * 16, zero_init_output=zero_init_output
        )

    @staticmethod
    def _active_mask(modality_mask, batch_size, device):
        if modality_mask is None:
            return torch.zeros(batch_size, dtype=torch.bool, device=device)
        mask = torch.as_tensor(modality_mask, device=device)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.ndim != 2 or mask.shape[1] != 4:
            raise ValueError(f"Expected modality mask [B, 4], got {tuple(mask.shape)}")
        if mask.shape[0] == 1 and batch_size != 1:
            mask = mask.expand(batch_size, -1)
        if mask.shape[0] != batch_size:
            raise ValueError(
                f"Modality mask batch size {mask.shape[0]} does not match input batch {batch_size}"
            )
        no_t1c = mask.new_tensor([1, 0, 1, 1])
        return mask.eq(no_t1c).all(dim=1)

    def forward(self, x_in, modality_mask=None, return_compensation=False):
        active = self._active_mask(modality_mask, x_in.shape[0], x_in.device)
        if not active.any():
            logits = super().forward(x_in)
            if return_compensation:
                return logits, None
            return logits

        # MONAI 1.1.0 SwinUNETR.forward verbatim through encoder10.
        hidden_states_out = self.swinViT(x_in, self.normalize)
        enc0 = self.encoder1(x_in)
        enc1 = self.encoder2(hidden_states_out[0])
        enc2 = self.encoder3(hidden_states_out[1])
        enc3 = self.encoder4(hidden_states_out[2])
        dec4 = self.encoder10(hidden_states_out[4])

        active_indices = torch.nonzero(active, as_tuple=False).flatten()
        active_feature = dec4.index_select(0, active_indices)
        active_delta = self.feature_compensation(active_feature)
        delta_pred = torch.zeros_like(dec4).index_copy(0, active_indices, active_delta)
        compensated_feature = dec4 + delta_pred

        # B4c's sole architectural change: decoder5 consumes Fcomp, not Fs.
        dec3 = self.decoder5(compensated_feature, hidden_states_out[3])
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, enc2)
        dec0 = self.decoder2(dec1, enc1)
        out = self.decoder1(dec0, enc0)
        logits = self.out(out)
        if not return_compensation:
            return logits
        return logits, {
            "active_mask": active,
            "student_feature": dec4,
            "delta_pred": delta_pred,
            "compensated_feature": compensated_feature,
            "decoder5_input": compensated_feature,
        }


class MultiScaleFeatureCompensatedSwinUNETR(SwinUNETR):
    """B5 student with T1c-only residual compensation on the 24/48/96 skips."""

    supports_modality_mask = True
    allows_missing_compensation_weights = True
    compensation_state_prefixes = ("comp_24.", "comp_48.", "comp_96.")

    def __init__(self, *args, zero_init_output=True, **kwargs):
        feature_size = kwargs.get("feature_size", 24)
        super().__init__(*args, **kwargs)
        self.comp_24 = DeepFeatureCompensation(feature_size * 2, zero_init_output)
        self.comp_48 = DeepFeatureCompensation(feature_size, zero_init_output)
        self.comp_96 = DeepFeatureCompensation(feature_size, zero_init_output)

    @staticmethod
    def _active_mask(modality_mask, batch_size, device):
        return FeatureCompensatedSwinUNETR._active_mask(modality_mask, batch_size, device)

    @staticmethod
    def _compensate(feature, module, active_indices):
        if active_indices.numel() == feature.shape[0]:
            active_delta = module(feature)
            return feature + active_delta, active_delta
        active_delta = module(feature.index_select(0, active_indices))
        delta = torch.zeros_like(feature).index_copy(0, active_indices, active_delta)
        return feature + delta, delta

    def forward(self, x_in, modality_mask=None, return_compensation=False):
        active = self._active_mask(modality_mask, x_in.shape[0], x_in.device)
        if not active.any():
            logits = super().forward(x_in)
            if return_compensation:
                return logits, None
            return logits

        hidden_states_out = self.swinViT(x_in, self.normalize)
        enc0 = self.encoder1(x_in)
        enc1 = self.encoder2(hidden_states_out[0])
        enc2 = self.encoder3(hidden_states_out[1])
        enc3 = self.encoder4(hidden_states_out[2])
        dec4 = self.encoder10(hidden_states_out[4])

        active_indices = torch.nonzero(active, as_tuple=False).flatten()
        enc2_used, delta_24 = self._compensate(enc2, self.comp_24, active_indices)
        enc1_used, delta_48 = self._compensate(enc1, self.comp_48, active_indices)
        enc0_used, delta_96 = self._compensate(enc0, self.comp_96, active_indices)

        dec3 = self.decoder5(dec4, hidden_states_out[3])
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, enc2_used)
        dec0 = self.decoder2(dec1, enc1_used)
        out = self.decoder1(dec0, enc0_used)
        logits = self.out(out)
        if not return_compensation:
            return logits
        return logits, {
            "active_mask": active,
            "student_features": {"24": enc2, "48": enc1, "96": enc0},
            "delta_preds": {"24": delta_24, "48": delta_48, "96": delta_96},
            "compensated_features": {"24": enc2_used, "48": enc1_used, "96": enc0_used},
            "decoder_skips": {"24": enc2_used, "48": enc1_used, "96": enc0_used},
        }


class CrossScaleCompensationStage(nn.Module):
    """Spatial feature extractor used at one level of the top-down hierarchy."""

    def __init__(self, in_channels, hidden_channels=48):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.InstanceNorm3d(hidden_channels, affine=True),
            nn.GELU(),
            nn.Conv3d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(hidden_channels, affine=True),
            nn.GELU(),
            nn.Conv3d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(hidden_channels, affine=True),
            nn.GELU(),
        )

    def forward(self, feature):
        return self.layers(feature)


class CrossScaleSpatialCompensator(nn.Module):
    """Hierarchical H24 -> H48 -> H96 residual predictor."""

    def __init__(self, channels_24=96, channels_48=48, channels_96=48, hidden_channels=48):
        super().__init__()
        self.stage24 = CrossScaleCompensationStage(channels_24, hidden_channels)
        self.stage48 = CrossScaleCompensationStage(hidden_channels + channels_48, hidden_channels)
        self.stage96 = CrossScaleCompensationStage(hidden_channels + channels_96, hidden_channels)
        self.head24 = nn.Conv3d(hidden_channels, channels_24, kernel_size=1, bias=True)
        self.head48 = nn.Conv3d(hidden_channels, channels_48, kernel_size=1, bias=True)
        self.head96 = nn.Conv3d(hidden_channels, channels_96, kernel_size=1, bias=True)
        for head in (self.head24, self.head48, self.head96):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, feature24, feature48, feature96):
        hidden24 = self.stage24(feature24)
        delta24 = self.head24(hidden24)
        up24 = F.interpolate(hidden24, size=feature48.shape[2:], mode="trilinear", align_corners=False)
        hidden48 = self.stage48(torch.cat((up24, feature48), dim=1))
        delta48 = self.head48(hidden48)
        del up24
        up48 = F.interpolate(hidden48, size=feature96.shape[2:], mode="trilinear", align_corners=False)
        hidden96 = self.stage96(torch.cat((up48, feature96), dim=1))
        delta96 = self.head96(hidden96)
        del up48
        return {
            "hidden_features": {"24": hidden24, "48": hidden48, "96": hidden96},
            "delta_preds": {"24": delta24, "48": delta48, "96": delta96},
        }


class FrozenCrossScaleCompensatedSwinUNETR(SwinUNETR):
    """Frozen B1 backbone with exact-no-T1c hierarchical spatial compensation."""

    supports_modality_mask = True
    allows_missing_compensation_weights = True
    compensation_state_prefixes = ("cross_scale_compensator.",)

    def __init__(self, *args, hidden_channels=48, **kwargs):
        feature_size = kwargs.get("feature_size", 24)
        super().__init__(*args, **kwargs)
        self.cross_scale_compensator = CrossScaleSpatialCompensator(
            channels_24=feature_size * 2,
            channels_48=feature_size,
            channels_96=feature_size,
            hidden_channels=hidden_channels,
        )

    @staticmethod
    def _active_mask(modality_mask, batch_size, device):
        return FeatureCompensatedSwinUNETR._active_mask(modality_mask, batch_size, device)

    def freeze_backbone(self):
        """Freeze every original B1 tensor and leave only the new compensator trainable."""
        self.requires_grad_(False)
        self.cross_scale_compensator.requires_grad_(True)

    def train(self, mode=True):
        """Keep the frozen B1 network in eval mode while training the new branch."""
        super().train(False)
        self.cross_scale_compensator.train(mode)
        return self

    def forward(self, x_in, modality_mask=None, return_compensation=False):
        active = self._active_mask(modality_mask, x_in.shape[0], x_in.device)
        if not active.any():
            logits = super().forward(x_in)
            return (logits, None) if return_compensation else logits

        # Do not use no_grad here: segmentation gradients must traverse the
        # frozen decoder back to the compensated skip tensors.
        hidden_states_out = self.swinViT(x_in, self.normalize)
        enc0 = self.encoder1(x_in)
        enc1 = self.encoder2(hidden_states_out[0])
        enc2 = self.encoder3(hidden_states_out[1])
        enc3 = self.encoder4(hidden_states_out[2])
        dec4 = self.encoder10(hidden_states_out[4])

        active_indices = torch.nonzero(active, as_tuple=False).flatten()
        selected = {
            "24": enc2.index_select(0, active_indices),
            "48": enc1.index_select(0, active_indices),
            "96": enc0.index_select(0, active_indices),
        }
        predicted = self.cross_scale_compensator(selected["24"], selected["48"], selected["96"])
        all_features = {"24": enc2, "48": enc1, "96": enc0}
        compensated = {}
        full_deltas = {}
        for scale in ("24", "48", "96"):
            delta = predicted["delta_preds"][scale]
            if active_indices.numel() == x_in.shape[0]:
                full_delta = delta
            else:
                full_delta = torch.zeros_like(all_features[scale]).index_copy(0, active_indices, delta)
            full_deltas[scale] = full_delta
            compensated[scale] = all_features[scale] + full_delta

        dec3 = self.decoder5(dec4, hidden_states_out[3])
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, compensated["24"])
        dec0 = self.decoder2(dec1, compensated["48"])
        out = self.decoder1(dec0, compensated["96"])
        logits = self.out(out)
        if not return_compensation:
            return logits
        return logits, {
            "active_mask": active,
            "student_features": all_features,
            "delta_preds": full_deltas,
            "compensated_features": compensated,
            "decoder_skips": compensated,
            "hidden_features": predicted["hidden_features"],
        }


class T1cResidualCorrectionHead(nn.Module):
    """B6a spatial logit correction head for TC and ET."""

    def __init__(self, in_channels=48, hidden_channels=(32, 32, 16)):
        super().__init__()
        channels = (in_channels, *hidden_channels)
        layers = []
        for input_channels, output_channels in zip(channels, channels[1:]):
            layers.extend(
                (
                    nn.Conv3d(input_channels, output_channels, kernel_size=3, padding=1),
                    nn.InstanceNorm3d(output_channels),
                    nn.GELU(),
                )
            )
        self.features = nn.Sequential(*layers)
        self.out = nn.Conv3d(hidden_channels[-1], 2, kernel_size=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, feature):
        return self.out(self.features(feature))


class FrozenT1cResidualHeadSwinUNETR(SwinUNETR):
    """Frozen B1 with an exact-no-T1c TC/ET logit residual branch."""

    supports_modality_mask = True
    allows_missing_compensation_weights = True
    compensation_state_prefixes = ("correction_head.",)

    def __init__(self, *args, hidden_channels=(32, 32, 16), **kwargs):
        feature_size = kwargs.get("feature_size", 48)
        super().__init__(*args, **kwargs)
        self.correction_head = T1cResidualCorrectionHead(feature_size, tuple(hidden_channels))

    @staticmethod
    def _active_mask(modality_mask, batch_size, device):
        return FeatureCompensatedSwinUNETR._active_mask(modality_mask, batch_size, device)

    def freeze_backbone(self):
        self.requires_grad_(False)
        self.correction_head.requires_grad_(True)

    def train(self, mode=True):
        super().train(False)
        self.correction_head.train(mode)
        return self

    def forward(self, x_in, modality_mask=None, return_correction=False):
        active = self._active_mask(modality_mask, x_in.shape[0], x_in.device)
        if not active.any():
            logits = super().forward(x_in)
            return (logits, None) if return_correction else logits

        # MONAI 1.1.0 SwinUNETR.forward: encoder1(x_in) is enc0, the
        # [B, feature_size, 96, 96, 96] full-resolution decoder skip.
        hidden_states_out = self.swinViT(x_in, self.normalize)
        enc0 = self.encoder1(x_in)
        enc1 = self.encoder2(hidden_states_out[0])
        enc2 = self.encoder3(hidden_states_out[1])
        enc3 = self.encoder4(hidden_states_out[2])
        dec4 = self.encoder10(hidden_states_out[4])
        dec3 = self.decoder5(dec4, hidden_states_out[3])
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, enc2)
        dec0 = self.decoder2(dec1, enc1)
        out = self.decoder1(dec0, enc0)
        base_logits = self.out(out)

        active_indices = torch.nonzero(active, as_tuple=False).flatten()
        active_delta = self.correction_head(enc0.index_select(0, active_indices))
        delta = torch.zeros(
            (x_in.shape[0], 2, *base_logits.shape[2:]),
            dtype=base_logits.dtype,
            device=base_logits.device,
        ).index_copy(0, active_indices, active_delta)
        # Repository convention is [TC, WT, ET]. WT is passed through directly.
        logits = torch.cat(
            (
                base_logits[:, 0:1] + delta[:, 0:1],
                base_logits[:, 1:2],
                base_logits[:, 2:3] + delta[:, 1:2],
            ),
            dim=1,
        )
        if not return_correction:
            return logits
        return logits, {
            "active_mask": active,
            "feature_96": enc0,
            "base_logits": base_logits,
            "delta_logits": delta,
        }


class ModalitySpecificPatchEmbed(nn.Module):
    """Four independent MONAI patch embeddings followed by fixed concatenation."""

    def __init__(self, patch_size, feature_size, num_modalities=4, spatial_dims=3, norm_layer=None):
        super().__init__()
        if feature_size % num_modalities != 0:
            raise ValueError(
                f"feature_size ({feature_size}) must be divisible by num_modalities ({num_modalities})"
            )
        self.num_modalities = num_modalities
        self.per_modality_feature_size = feature_size // num_modalities
        self.patch_size = tuple(patch_size)
        self.embeddings = nn.ModuleList(
            [
                PatchEmbed(
                    patch_size=self.patch_size,
                    in_chans=1,
                    embed_dim=self.per_modality_feature_size,
                    norm_layer=norm_layer,
                    spatial_dims=spatial_dims,
                )
                for _ in range(num_modalities)
            ]
        )
        self._modality_mask = None

    def set_modality_mask(self, modality_mask):
        self._modality_mask = modality_mask

    def _broadcast_mask(self, x):
        if self._modality_mask is None:
            return x.new_ones((x.shape[0], self.num_modalities, *([1] * (x.ndim - 2))))
        mask = torch.as_tensor(self._modality_mask, device=x.device, dtype=x.dtype)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.ndim > 2:
            mask = mask.reshape(mask.shape[0], mask.shape[1])
        if mask.ndim != 2 or mask.shape[1] != self.num_modalities:
            raise ValueError(
                f"Expected modality mask [B, {self.num_modalities}], got {tuple(mask.shape)}"
            )
        if mask.shape[0] == 1 and x.shape[0] != 1:
            mask = mask.expand(x.shape[0], -1)
        if mask.shape[0] != x.shape[0]:
            raise ValueError(f"Modality mask batch size {mask.shape[0]} does not match input batch {x.shape[0]}")
        return mask.view(mask.shape[0], self.num_modalities, *([1] * (x.ndim - 2)))

    def forward(self, x):
        if x.ndim not in (4, 5) or x.shape[1] != self.num_modalities:
            raise ValueError(
                f"Expected input [B, {self.num_modalities}, ...], got {tuple(x.shape)}"
            )
        mask = self._broadcast_mask(x)
        features = []
        for index, embedding in enumerate(self.embeddings):
            feature = embedding(x[:, index : index + 1])
            feature = feature * mask[:, index : index + 1]
            features.append(feature)
        return torch.cat(features, dim=1)


class ModalitySpecificSwinUNETR(SwinUNETR):
    """B2 SwinUNETR with modality-specific input embeddings and fixed fusion."""

    supports_modality_mask = True

    def __init__(self, *args, **kwargs):
        in_channels = kwargs.get("in_channels")
        feature_size = kwargs.get("feature_size", 24)
        spatial_dims = kwargs.get("spatial_dims", 3)
        if in_channels != 4:
            raise ValueError("swinunetr_b2 requires in_channels=4")
        if feature_size % in_channels != 0:
            raise ValueError(f"feature_size ({feature_size}) must be divisible by in_channels ({in_channels})")
        super().__init__(*args, **kwargs)
        original = self.swinViT.patch_embed
        norm_layer = type(original.norm) if original.norm is not None else None
        self.swinViT.patch_embed = ModalitySpecificPatchEmbed(
            patch_size=original.patch_size,
            feature_size=feature_size,
            num_modalities=in_channels,
            spatial_dims=spatial_dims,
            norm_layer=norm_layer,
        )

    def forward(self, x_in, modality_mask=None):
        patch_embed = self.swinViT.patch_embed
        patch_embed.set_modality_mask(modality_mask)
        try:
            return super().forward(x_in)
        finally:
            patch_embed.set_modality_mask(None)


class ExpertFusionBlock(nn.Module):
    """Shape-preserving residual 3D expert at the patch-embedding level."""

    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
            nn.GELU(),
            nn.Conv3d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
        )

    def forward(self, x):
        return x + self.block(x)


class ExpertFusionPatchEmbed(ModalitySpecificPatchEmbed):
    """B2 modality embeddings followed by uniform or mask-conditioned experts."""

    SUPPORTED_FUSION_MODES = ("uniform", "learned")

    def __init__(
        self,
        patch_size,
        feature_size,
        num_modalities=4,
        spatial_dims=3,
        norm_layer=None,
        num_experts=4,
        fusion_mode="learned",
        gate_hidden_dim=16,
    ):
        super().__init__(
            patch_size=patch_size,
            feature_size=feature_size,
            num_modalities=num_modalities,
            spatial_dims=spatial_dims,
            norm_layer=norm_layer,
        )
        if spatial_dims != 3:
            raise ValueError("swinunetr_b3 expert fusion requires spatial_dims=3")
        if isinstance(num_experts, bool) or not isinstance(num_experts, int) or num_experts < 1:
            raise ValueError("b3.num_experts must be a positive integer")
        if fusion_mode not in self.SUPPORTED_FUSION_MODES:
            raise ValueError(
                f"Unsupported b3.fusion_mode '{fusion_mode}'; expected one of {self.SUPPORTED_FUSION_MODES}"
            )
        if isinstance(gate_hidden_dim, bool) or not isinstance(gate_hidden_dim, int) or gate_hidden_dim < 1:
            raise ValueError("b3.gate_hidden_dim must be a positive integer")

        self.num_experts = num_experts
        self.fusion_mode = fusion_mode
        self.experts = nn.ModuleList([ExpertFusionBlock(feature_size) for _ in range(num_experts)])
        self.gate = None
        if fusion_mode == "learned":
            self.gate = nn.Sequential(
                nn.Linear(num_modalities, gate_hidden_dim),
                nn.GELU(),
                nn.Linear(gate_hidden_dim, num_experts),
            )

    def fusion_weights(self, x):
        """Return per-sample expert weights with shape [B, K]."""
        if self.fusion_mode == "uniform":
            return x.new_full((x.shape[0], self.num_experts), 1.0 / self.num_experts)
        mask = self._broadcast_mask(x).reshape(x.shape[0], self.num_modalities)
        return torch.softmax(self.gate(mask), dim=-1)

    def forward(self, x):
        fused_modalities = super().forward(x)
        expert_outputs = torch.stack([expert(fused_modalities) for expert in self.experts], dim=1)
        weights = self.fusion_weights(x)
        broadcast_shape = (x.shape[0], self.num_experts) + (1,) * (expert_outputs.ndim - 2)
        return torch.sum(expert_outputs * weights.view(broadcast_shape), dim=1)


class AdaptiveExpertSwinUNETR(SwinUNETR):
    """B3 SwinUNETR: exact B2 embeddings plus configurable expert fusion."""

    supports_modality_mask = True

    def __init__(self, *args, b3=None, **kwargs):
        in_channels = kwargs.get("in_channels")
        feature_size = kwargs.get("feature_size", 24)
        spatial_dims = kwargs.get("spatial_dims", 3)
        if in_channels != 4:
            raise ValueError("swinunetr_b3 requires in_channels=4")
        if feature_size % in_channels != 0:
            raise ValueError(f"feature_size ({feature_size}) must be divisible by in_channels ({in_channels})")
        if not isinstance(b3, dict):
            raise ValueError("swinunetr_b3 requires a b3 configuration mapping")
        super().__init__(*args, **kwargs)
        original = self.swinViT.patch_embed
        norm_layer = type(original.norm) if original.norm is not None else None
        self.swinViT.patch_embed = ExpertFusionPatchEmbed(
            patch_size=original.patch_size,
            feature_size=feature_size,
            num_modalities=in_channels,
            spatial_dims=spatial_dims,
            norm_layer=norm_layer,
            num_experts=b3.get("num_experts", 4),
            fusion_mode=b3.get("fusion_mode", "learned"),
            gate_hidden_dim=b3.get("gate_hidden_dim", 16),
        )

    def forward(self, x_in, modality_mask=None):
        patch_embed = self.swinViT.patch_embed
        patch_embed.set_modality_mask(modality_mask)
        try:
            return super().forward(x_in)
        finally:
            patch_embed.set_modality_mask(None)


def build_model(
    args,
    use_checkpoint=None,
    feature_compensation=None,
    multi_scale_compensation=None,
    cross_scale_compensation=None,
    b6=None,
):
    """Build the configured architecture without changing the stock default."""
    architecture = getattr(args, "architecture", SWINUNETR)
    model_class = {
        SWINUNETR: SwinUNETR,
        SWINUNETR_B2: ModalitySpecificSwinUNETR,
        SWINUNETR_B3: AdaptiveExpertSwinUNETR,
    }.get(architecture)
    if model_class is None:
        raise ValueError(f"Unsupported model architecture: {architecture}")
    compensation_config = getattr(args, "feature_compensation", {"enabled": False})
    compensation_enabled = compensation_config.get("enabled", False)
    if feature_compensation is not None:
        compensation_enabled = feature_compensation
    multi_config = getattr(args, "multi_scale_compensation", {"enabled": False})
    multi_enabled = multi_config.get("enabled", False)
    if multi_scale_compensation is not None:
        multi_enabled = multi_scale_compensation
    cross_config = getattr(args, "cross_scale_compensation", {"enabled": False})
    cross_enabled = cross_config.get("enabled", False)
    if cross_scale_compensation is not None:
        cross_enabled = cross_scale_compensation
    b6_config = getattr(args, "b6", {"enabled": False})
    b6_enabled = b6_config.get("enabled", False) if b6 is None else b6
    presence_config = getattr(args, "lesion_presence", {"enabled": False})
    presence_enabled = presence_config.get("enabled", False)
    recon_refine_config = getattr(args, "t1c_recon_refine", {"enabled": False})
    recon_refine_enabled = recon_refine_config.get("enabled", False)
    latent_config = getattr(args, "latent_t1c_completion", {"enabled": False})
    latent_enabled = latent_config.get("enabled", False)
    contrastive_config = getattr(args, "contrastive", {"enabled": False})
    c4_enabled = contrastive_config.get("enabled", False)
    if sum(bool(value) for value in (compensation_enabled, multi_enabled, cross_enabled, b6_enabled)) > 1:
        raise ValueError("B4c, B5, frozen cross-scale compensation, and B6a are mutually exclusive")
    if compensation_enabled:
        if architecture != SWINUNETR:
            raise ValueError("Feature compensation requires architecture='swinunetr'")
        model_class = FeatureCompensatedSwinUNETR
    if multi_enabled:
        if architecture != SWINUNETR:
            raise ValueError("B5 multi-scale compensation requires architecture='swinunetr'")
        model_class = MultiScaleFeatureCompensatedSwinUNETR
    if cross_enabled:
        if architecture != SWINUNETR:
            raise ValueError("Cross-scale compensation requires architecture='swinunetr'")
        model_class = FrozenCrossScaleCompensatedSwinUNETR
    if b6_enabled:
        if architecture != SWINUNETR:
            raise ValueError("B6a requires architecture='swinunetr'")
        model_class = FrozenT1cResidualHeadSwinUNETR
    if presence_enabled:
        if architecture != SWINUNETR:
            raise ValueError("Lesion presence requires architecture='swinunetr'")
        if any((compensation_enabled, multi_enabled, cross_enabled, b6_enabled)):
            raise ValueError("Lesion presence cannot be combined with compensation or B6")
        model_class = LesionPresenceSwinUNETR
    if recon_refine_enabled:
        if architecture != SWINUNETR:
            raise ValueError("T1c reconstruction/refinement requires architecture='swinunetr'")
        if presence_enabled or any((compensation_enabled, multi_enabled, cross_enabled, b6_enabled)):
            raise ValueError("T1c reconstruction/refinement cannot be combined with other model variants")
        model_class = T1cReconRefineSwinUNETR
    if latent_enabled:
        if architecture != SWINUNETR:
            raise ValueError("Latent T1c completion requires architecture='swinunetr'")
        if recon_refine_enabled or presence_enabled or any(
            (compensation_enabled, multi_enabled, cross_enabled, b6_enabled)
        ):
            raise ValueError("Latent T1c completion must be the only model extension")
        model_class = LatentT1cFusionSwinUNETR
    if c4_enabled:
        if architecture != SWINUNETR or any(
            (presence_enabled, recon_refine_enabled, latent_enabled, compensation_enabled,
             multi_enabled, cross_enabled, b6_enabled)
        ):
            raise ValueError("C4 requires an otherwise unmodified SwinUNETR specialist")
        model_class = C4SwinUNETR
    model_kwargs = dict(
        img_size=(args.roi_x, args.roi_y, args.roi_z),
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        feature_size=args.feature_size,
        use_checkpoint=args.use_checkpoint if use_checkpoint is None else use_checkpoint,
    )
    if latent_enabled:
        model_kwargs["latent_config"] = latent_config
    if c4_enabled:
        model_kwargs["contrastive"] = contrastive_config
    if architecture == SWINUNETR_B3:
        model_kwargs["b3"] = getattr(args, "b3", None)
    if compensation_enabled:
        model_kwargs["zero_init_output"] = compensation_config.get("zero_init_output", True)
    if multi_enabled:
        model_kwargs["zero_init_output"] = multi_config.get("zero_init_output", True)
    if cross_enabled:
        model_kwargs["hidden_channels"] = cross_config.get("hidden_channels", 48)
    if b6_enabled:
        model_kwargs["hidden_channels"] = b6_config.get("hidden_channels", [32, 32, 16])
    if recon_refine_enabled:
        model_kwargs.update(
            enable_t1c_reconstruction=recon_refine_config.get(
                "enable_t1c_reconstruction", True
            ),
            enable_refinement=recon_refine_config.get("enable_refinement", True),
            reconstruction_deep_supervision=recon_refine_config.get(
                "reconstruction_deep_supervision", True
            ),
            use_reconstruction_features_for_refinement=recon_refine_config.get(
                "use_reconstruction_features_for_refinement", False
            ),
        )
    return model_class(**model_kwargs)


def supports_modality_mask(model):
    """Return whether a possibly DDP-wrapped model accepts an availability mask."""
    unwrapped = model.module if hasattr(model, "module") else model
    return bool(getattr(unwrapped, "supports_modality_mask", False))


def forward_with_deepest_feature(model, inputs, modality_mask=None):
    """Return normal logits and MONAI SwinUNETR's ``dec4`` bottleneck tensor.

    A short-lived hook avoids changing the model class, state dict, or normal
    forward contract used by B0--B4a.  ``encoder10`` consumes
    ``hidden_states_out[4]`` and its output is the first argument to
    ``decoder5``, so this is the deepest encoded representation immediately
    before decoder reconstruction.
    """
    unwrapped = model.module if hasattr(model, "module") else model
    if not hasattr(unwrapped, "encoder10"):
        raise TypeError("Deepest-feature extraction requires a MONAI-style SwinUNETR with encoder10")
    captured = []

    def capture_dec4(_module, _inputs, output):
        captured.append(output)

    handle = unwrapped.encoder10.register_forward_hook(capture_dec4)
    try:
        if supports_modality_mask(model) and modality_mask is not None:
            logits = model(inputs, modality_mask=modality_mask)
        else:
            logits = model(inputs)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError(f"Expected one encoder10 feature tensor, captured {len(captured)}")
    return logits, captured[0]


def forward_with_high_resolution_features(model, inputs):
    """Return logits plus encoder skip features at 24, 48, and 96 resolution."""
    unwrapped = model.module if hasattr(model, "module") else model
    modules = {"96": unwrapped.encoder1, "48": unwrapped.encoder2, "24": unwrapped.encoder3}
    captured = {}
    handles = [
        module.register_forward_hook(
            lambda _module, _inputs, output, scale=scale: captured.__setitem__(scale, output)
        )
        for scale, module in modules.items()
    ]
    try:
        logits = model(inputs)
    finally:
        for handle in handles:
            handle.remove()
    if set(captured) != set(modules):
        raise RuntimeError("Failed to capture all B5 teacher features")
    return logits, captured
