# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# Uni-Mol/models

from typing import Optional

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .transformer_decoder_layer import TransformerDecoderLayer


class TransformerDecoderWithPair(nn.Module):
    def __init__(
        self,
        decoder_layers: int = 6,
        embed_dim: int = 768,
        ffn_embed_dim: int = 3072,
        attention_heads: int = 8,
        emb_dropout: float = 0.1,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.0,
        max_seq_len: int = 256,
        activation_fn: str = "gelu",
        post_ln: bool = False,
        no_final_head_layer_norm: bool = False,
        # stw
        shared_attention_layer: TransformerDecoderLayer = None
        # stw
    ) -> None:

        super().__init__()
        # stw
        self.shared_attention_layer = shared_attention_layer
        # stw
        self.emb_dropout = emb_dropout
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        self.attention_heads = attention_heads
        self.emb_layer_norm = nn.LayerNorm(self.embed_dim)
        if not post_ln:
            self.final_layer_norm = nn.LayerNorm(self.embed_dim)
        else:
            self.final_layer_norm = None

        if not no_final_head_layer_norm:
            self.final_head_layer_norm = nn.LayerNorm(attention_heads)
        else:
            self.final_head_layer_norm = None

        self.layers = nn.ModuleList(
            [
                TransformerDecoderLayer(
                    embed_dim=self.embed_dim,
                    ffn_embed_dim=ffn_embed_dim,
                    attention_heads=attention_heads,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                    activation_dropout=activation_dropout,
                    activation_fn=activation_fn,
                    post_ln=post_ln,
                )
                for _ in range(decoder_layers)
            ]
        )
        # stw
        self._share_attention_parameters()
        # stw

    # stw
    def _share_attention_parameters(self):
        for i, layer in enumerate(self.layers):
            # Decoder SelfMultiheadAttention uses a single in_proj (QKV packed) and out_proj
            layer.self_attn.in_proj.weight = self.shared_attention_layer.self_attn.in_proj.weight
            layer.self_attn.in_proj.bias = self.shared_attention_layer.self_attn.in_proj.bias
            layer.self_attn.out_proj.weight = self.shared_attention_layer.self_attn.out_proj.weight
            layer.self_attn.out_proj.bias = self.shared_attention_layer.self_attn.out_proj.bias
    # stw
    
    def forward(
        self,
        emb: torch.Tensor,
        encoder_out:torch.Tensor=None,
        attn_mask: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        encoder_attn_bias: Optional[torch.Tensor] = None,
        encoder_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        # Enforce contract: all tensors use [B,L,H] (or [B*H,L,L] for bias)
        assert emb.dim() == 3, f"Decoder expects emb [B,L,H], got {emb.shape}"
        if encoder_out is not None:
            assert encoder_out.dim() == 3 and encoder_out.size(0) == emb.size(0), (
                f"Decoder encoder_out must be [B,L,H], got {encoder_out.shape}"
            )
        if padding_mask is not None:
            assert padding_mask.dim() == 2 and padding_mask.size(0) == emb.size(0) and padding_mask.size(1) == emb.size(1), (
                f"Decoder padding_mask must be [B,L], got {padding_mask.shape}, emb {emb.shape}"
            )
        if attn_mask is not None:
            assert attn_mask.dim() == 3 and attn_mask.size(-1) == emb.size(1) and attn_mask.size(-2) == emb.size(1), (
                f"Decoder attn_mask must be [B*H,L,L], got {attn_mask.shape}, L={emb.size(1)}"
            )
        if encoder_attn_bias is not None and encoder_out is not None:
            assert encoder_attn_bias.dim() == 3 and encoder_attn_bias.size(-1) == encoder_out.size(1), (
                f"Decoder encoder_attn_bias must be [B*H,L,L], got {encoder_attn_bias.shape}, L={encoder_out.size(1)}"
            )

        bsz = emb.size(0)
        
        x = self.emb_layer_norm(emb)
        x = F.dropout(x, p=self.emb_dropout, training=self.training)

        # account for padding while computing the representation
        if padding_mask is not None:
        #     if x.size(1) != padding_mask.size(1):
        #         x=x.narrow(1, 0, padding_mask.size(1))
        #         attn_mask = attn_mask.narrow(1, 0, padding_mask.size(1)).narrow(2, 0, padding_mask.size(1))
            x = x * (1 - padding_mask.unsqueeze(-1).type_as(x))
        seq_len = x.size(1)
        input_attn_mask = attn_mask
        input_padding_mask = padding_mask

        if padding_mask is None:
            attn_mask = attn_mask.view(-1, seq_len, seq_len)

        def fill_attn_mask(attn_mask, padding_mask, fill_val=float("-inf")):
            if attn_mask is not None and padding_mask is not None:
                # merge key_padding_mask and attn_mask
                attn_mask = attn_mask.view(x.size(0), -1, seq_len, seq_len)
                attn_mask.masked_fill_(
                    padding_mask.unsqueeze(1).unsqueeze(2).to(torch.bool),
                    fill_val,
                )
                attn_mask = attn_mask.view(-1, seq_len, seq_len)
                padding_mask = None
            return attn_mask, padding_mask

        assert attn_mask is not None
        attn_mask, padding_mask = fill_attn_mask(attn_mask, padding_mask)

        for i in range(len(self.layers)):
            x, attn_mask = self.layers[i](x, encoder_out, attn_mask, padding_mask, encoder_attn_bias, encoder_padding_mask)

        def norm_loss(x, eps=1e-10, tolerance=1.0):
            x = x.float()
            max_norm = x.shape[-1] ** 0.5
            norm = torch.sqrt(torch.sum(x**2, dim=-1) + eps)
            error = torch.nn.functional.relu((norm - max_norm).abs() - tolerance)
            return error

        def masked_mean(mask, value, dim=-1, eps=1e-10):
            return (
                torch.sum(mask * value, dim=dim) / (eps + torch.sum(mask, dim=dim))
            ).mean()

        x_norm = norm_loss(x)
        if input_padding_mask is not None:
            token_mask = 1.0 - input_padding_mask.float()
        else:
            token_mask = torch.ones_like(x_norm, device=x_norm.device)
        x_norm = masked_mean(token_mask, x_norm)

        if self.final_layer_norm is not None:
            x = self.final_layer_norm(x)

        # attn_mask[attn_mask == float("-inf")] = 0
        delta_pair_repr = attn_mask - input_attn_mask
        delta_pair_repr, _ = fill_attn_mask(delta_pair_repr, input_padding_mask, 0)
        attn_mask = (
            attn_mask.view(bsz, -1, seq_len, seq_len).permute(0, 2, 3, 1).contiguous()
        )
        delta_pair_repr = (
            delta_pair_repr.view(bsz, -1, seq_len, seq_len)
            .permute(0, 2, 3, 1)
            .contiguous()
        )

        pair_mask = token_mask[..., None] * token_mask[..., None, :]
        delta_pair_repr_norm = norm_loss(delta_pair_repr)
        delta_pair_repr_norm = masked_mean(
            pair_mask, delta_pair_repr_norm, dim=(-1, -2)
        )

        if self.final_head_layer_norm is not None:
            delta_pair_repr = self.final_head_layer_norm(delta_pair_repr)

        return x, attn_mask, delta_pair_repr, x_norm, delta_pair_repr_norm


# num_layers = 16
# embed_dim = 512
# num_heads = 8
# ff_dim = 2048
# vocab_size = 10000
# num_tokens = 100  # 假设输出的token数量

# model = TransformerEncoderWithPair()


# existing_weights = torch.load('logs/exist_param/uni_mol.pt')
# model.load_state_dict(existing_weights['model'])
