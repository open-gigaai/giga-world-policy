# Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved.
"""GWP06 Mixture-of-Transformers with the pretrained 94-D computation."""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders import FromOriginalModelMixin, PeftAdapterMixin
from diffusers.models.attention import AttentionMixin
from diffusers.models.cache_utils import CacheMixin
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import FP32LayerNorm

from .transformer_wa_casual import (
    WanRotaryPosEmbed,
    WanRotaryPosEmbed1D,
    WanTimeTextImageEmbedding,
    WanTransformerBlock,
    WanAttnProcessor,
    WanAttention,
    FeedForward,
)
from .action_projectors import EmbodimentSpecificActionDecoder, EmbodimentSpecificActionEncoder


class ActionExpertBlock(nn.Module):
    def __init__(self, action_expert_dim: int, wan_dim: int, action_ffn_dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.norm1 = FP32LayerNorm(action_expert_dim, eps, elementwise_affine=False)
        self.norm3 = FP32LayerNorm(action_expert_dim, eps, elementwise_affine=False)
        self.attn1 = WanAttention(
            dim=action_expert_dim,
            heads=num_heads,
            dim_head=wan_dim // num_heads,
            eps=eps,
            cross_attention_dim_head=None,
            processor=WanAttnProcessor(),
        )
        self.attn2 = WanAttention(
            dim=action_expert_dim,
            heads=num_heads,
            dim_head=wan_dim // num_heads,
            eps=eps,
            added_kv_proj_dim=None,
            cross_attention_dim_head=wan_dim // num_heads,
            processor=WanAttnProcessor(),
        )
        self.norm2 = FP32LayerNorm(action_expert_dim, eps, elementwise_affine=True)
        self.ffn = FeedForward(action_expert_dim, inner_dim=action_ffn_dim, activation_fn="gelu-approximate")
        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, action_expert_dim) / action_expert_dim**0.5)


class WanMoTTransformerBlock(nn.Module):
    """MoT block with separate action/visual experts and global self-attention."""

    def __init__(
        self,
        action_expert_dim: int,
        wan_dim: int,
        action_ffn_dim: int,
        ffn_dim: int,
        num_heads: int,
        qk_norm: str = "rms_norm_across_heads",
        cross_attn_norm: bool = False,
        eps: float = 1e-6,
        added_kv_proj_dim: Optional[int] = None,
    ):
        super().__init__()
        self.action_expert = ActionExpertBlock(
            action_expert_dim, wan_dim, action_ffn_dim, num_heads, eps
        )
        self.visual_expert = WanTransformerBlock(
            wan_dim, ffn_dim, num_heads, qk_norm, cross_attn_norm, eps, added_kv_proj_dim
        )


class CasualWorldActionTransformer_MoT(
    ModelMixin, ConfigMixin, PeftAdapterMixin, FromOriginalModelMixin, CacheMixin, AttentionMixin
):
    """Pretrained GWP06 video/action experts with a shared 94-D interface."""

    _supports_gradient_checkpointing = True
    _skip_layerwise_casting_patterns = ["patch_embedding", "condition_embedder", "action_condition_embedder", "norm"]
    _no_split_modules = ["WanMoTTransformerBlock"]
    _keep_in_fp32_modules = ["time_embedder", "scale_shift_table", "action_scale_shift_table", "norm1", "norm2", "norm3"]
    _repeated_blocks = ["WanMoTTransformerBlock"]

    @register_to_config
    def __init__(
        self,
        patch_size: Tuple[int, ...] = (1, 2, 2),
        num_attention_heads: int = 40,
        attention_head_dim: int = 128,
        in_channels: int = 16,
        out_channels: int = 16,
        text_dim: int = 4096,
        freq_dim: int = 256,
        ffn_dim: int = 13824,
        num_layers: int = 40,
        cross_attn_norm: bool = True,
        qk_norm: Optional[str] = "rms_norm_across_heads",
        eps: float = 1e-6,
        image_dim: Optional[int] = None,
        added_kv_proj_dim: Optional[int] = None,
        rope_max_seq_len: int = 1024,
        pos_embed_seq_len: Optional[int] = None,
        action_expert_dim: int = 1024,
        action_ffn_dim: int = 4096,
        in_action_channels: int = 94,
        out_action_channels: int = 94,
        num_embodiments: int = 1,
    ) -> None:
        super().__init__()
        if in_action_channels != 94 or out_action_channels != 94 or num_embodiments != 1:
            raise ValueError("GWP06 requires the shared 94-D action/state interface")

        inner_dim = num_attention_heads * attention_head_dim
        out_channels = out_channels or in_channels
        out_action_channels = int(out_action_channels if out_action_channels is not None else in_action_channels)

        self.rope = WanRotaryPosEmbed(attention_head_dim, patch_size, rope_max_seq_len)
        self.patch_embedding = nn.Conv3d(in_channels, inner_dim, kernel_size=patch_size, stride=patch_size)
        self.condition_embedder = WanTimeTextImageEmbedding(
            dim=inner_dim,
            time_freq_dim=freq_dim,
            time_proj_dim=inner_dim * 6,
            text_embed_dim=text_dim,
            image_embed_dim=image_dim,
            pos_embed_seq_len=pos_embed_seq_len,
        )
        self.action_condition_embedder = WanTimeTextImageEmbedding(
            dim=action_expert_dim,
            time_freq_dim=freq_dim,
            time_proj_dim=action_expert_dim * 6,
            text_embed_dim=text_dim,
            image_embed_dim=None,
            pos_embed_seq_len=None,
        )

        self.blocks = nn.ModuleList(
            [
                WanMoTTransformerBlock(
                    action_expert_dim=action_expert_dim,
                    wan_dim=inner_dim,
                    action_ffn_dim=action_ffn_dim,
                    ffn_dim=ffn_dim,
                    num_heads=num_attention_heads,
                    qk_norm=qk_norm,
                    cross_attn_norm=cross_attn_norm,
                    eps=eps,
                    added_kv_proj_dim=added_kv_proj_dim,
                )
                for _ in range(num_layers)
            ]
        )

        self.norm_out = FP32LayerNorm(inner_dim, eps, elementwise_affine=False)
        self.proj_out = nn.Linear(inner_dim, out_channels * math.prod(patch_size))
        self.scale_shift_table = nn.Parameter(torch.randn(1, 2, inner_dim) / inner_dim**0.5)

        self.gradient_checkpointing = False

        # Preserve the established initialization order before installing the final projections.
        self.action_rope = WanRotaryPosEmbed1D(attention_head_dim, rope_max_seq_len)
        self.state_encoder = EmbodimentSpecificActionEncoder(
            action_dim=in_action_channels,
            inner_dim=action_expert_dim,
            num_embodiments=num_embodiments,
        )
        self.action_encoder = EmbodimentSpecificActionEncoder(
            action_dim=in_action_channels,
            inner_dim=action_expert_dim,
            num_embodiments=num_embodiments,
        )
        self.action_norm_out = FP32LayerNorm(action_expert_dim, eps, elementwise_affine=False)
        self.action_scale_shift_table = nn.Parameter(torch.randn(1, 2, action_expert_dim) / action_expert_dim**0.5)
        self.action_decoder = EmbodimentSpecificActionDecoder(
            inner_dim=action_expert_dim,
            action_dim=out_action_channels,
            num_embodiments=num_embodiments,
        )

        from .mot_ops import configure_modules
        configure_modules(self, in_action_channels, text_dim, action_expert_dim, inner_dim, eps)

    def forward(self, *args, **kwargs):
        from .mot_ops import forward_mot
        return forward_mot(self, *args, **kwargs)
