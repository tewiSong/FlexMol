"""
Native PyTorch UniMol Model
Pure PyTorch implementation without any external framework dependencies.
Compatible with PyTorch Lightning for training.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from typing import Optional, Dict, Any, List
import numpy as np
# Import encoder/decoder modules under aliases to avoid name clashes with local classes
from . import transformer_encoder_with_pair as tewp
from . import transformer_decoder_with_pair as tdwp
from . import transformer_encoder_layer as tel
from . import transformer_decoder_layer as tdl
# note: removed previous alias imports per request


# =============== Attention Modules ===============
class SelfMultiheadAttention(nn.Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
        dropout=0.1,
        bias=True,
        scaling_factor=1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = (self.head_dim * scaling_factor) ** -0.5

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_bias: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> torch.Tensor:
        seq_len, batch_size, embed_dim = query.size()
        
        q = self.q_proj(query)
        k = self.k_proj(query)
        v = self.v_proj(query)
        
        q = q.view(seq_len, batch_size * self.num_heads, self.head_dim).transpose(0, 1)
        k = k.view(seq_len, batch_size * self.num_heads, self.head_dim).transpose(0, 1)
        v = v.view(seq_len, batch_size * self.num_heads, self.head_dim).transpose(0, 1)
        
        q = q * self.scaling
        
        attn_weights = torch.bmm(q, k.transpose(1, 2))
        
        if attn_bias is not None:
            # attn_weights is [batch_size * num_heads, seq_len, seq_len]
            # attn_bias is [batch_size * num_heads, seq_len, seq_len]
            # Reshape both to [batch_size, num_heads, seq_len, seq_len] for addition
            attn_weights = attn_weights.view(batch_size, self.num_heads, seq_len, seq_len)
            attn_bias = attn_bias.view(batch_size, self.num_heads, seq_len, seq_len)
            attn_weights = attn_weights + attn_bias
            attn_weights = attn_weights.view(batch_size * self.num_heads, seq_len, seq_len)
        
        if key_padding_mask is not None:
            attn_weights = attn_weights.view(batch_size, self.num_heads, seq_len, seq_len)
            attn_weights = attn_weights.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2),
                float('-inf')
            )
            attn_weights = attn_weights.view(batch_size * self.num_heads, seq_len, seq_len)
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        attn_output = torch.bmm(attn_weights, v)
        attn_output = attn_output.transpose(0, 1).contiguous().view(seq_len, batch_size, embed_dim)
        attn_output = self.out_proj(attn_output)
        
        if return_attn:
            attn_weights = attn_weights.view(batch_size, self.num_heads, seq_len, seq_len)
            return attn_output, attn_weights
        return attn_output


class CrossMultiheadAttention(nn.Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
        dropout=0.1,
        bias=True,
        scaling_factor=1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = (self.head_dim * scaling_factor) ** -0.5

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query,
        key,
        value,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq_len, batch_size, embed_dim = query.size()
        
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)
        
        q = q.view(seq_len, batch_size * self.num_heads, self.head_dim).transpose(0, 1)
        k = k.view(-1, batch_size * self.num_heads, self.head_dim).transpose(0, 1)
        v = v.view(-1, batch_size * self.num_heads, self.head_dim).transpose(0, 1)
        
        q = q * self.scaling
        
        attn_weights = torch.bmm(q, k.transpose(1, 2))
        
        if attn_bias is not None:
            attn_weights = attn_weights + attn_bias
        
        if key_padding_mask is not None:
            attn_weights = attn_weights.masked_fill(key_padding_mask, float('-inf'))
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        attn_output = torch.bmm(attn_weights, v)
        attn_output = attn_output.transpose(0, 1).contiguous().view(seq_len, batch_size, embed_dim)
        attn_output = self.out_proj(attn_output)
        
        return attn_output


# =============== Transformer Layers ===============
class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        embed_dim: int = 768,
        ffn_embed_dim: int = 3072,
        attention_heads: int = 8,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.0,
        activation_fn: str = "gelu",
        post_ln = False,
    ) -> None:
        super().__init__()
        
        self.embed_dim = embed_dim
        self.attention_heads = attention_heads
        self.attention_dropout = attention_dropout
        self.activation_dropout = activation_dropout
        self.activation_fn = self._get_activation_fn(activation_fn)
        self.post_ln = post_ln
        
        self.self_attn = SelfMultiheadAttention(
            embed_dim=embed_dim,
            num_heads=attention_heads,
            dropout=attention_dropout,
        )
        
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_embed_dim)
        self.fc2 = nn.Linear(ffn_embed_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def _get_activation_fn(self, activation):
        if activation == "relu":
            return F.relu
        elif activation == "gelu":
            return F.gelu
        elif activation == "tanh":
            return torch.tanh
        elif activation == "linear":
            return lambda x: x
        else:
            raise RuntimeError(f"Unknown activation function: {activation}")

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        return_attn: bool=False,
    ) -> torch.Tensor:
        residual = x
        if not self.post_ln:
            x = self.self_attn_layer_norm(x)
        
        x = self.self_attn(x, key_padding_mask=padding_mask, attn_bias=attn_bias, return_attn=return_attn)
        if return_attn:
            x, attn = x
        x = self.dropout(x)
        x = residual + x
        
        if self.post_ln:
            x = self.self_attn_layer_norm(x)
            
        residual = x
        if not self.post_ln:
            x = self.final_layer_norm(x)
        x = self.activation_fn(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        x = residual + x
        if self.post_ln:
            x = self.final_layer_norm(x)
            
        if return_attn:
            return x, attn
        return x


class TransformerDecoderLayer(nn.Module):
    def __init__(
        self,
        embed_dim: int = 768,
        ffn_embed_dim: int = 3072,
        attention_heads: int = 8,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.0,
        activation_fn: str = "gelu",
        post_ln = False,
    ) -> None:
        super().__init__()
        
        self.embed_dim = embed_dim
        self.attention_heads = attention_heads
        self.attention_dropout = attention_dropout
        self.activation_dropout = activation_dropout
        self.activation_fn = self._get_activation_fn(activation_fn)
        self.post_ln = post_ln
        
        self.self_attn = SelfMultiheadAttention(
            embed_dim=embed_dim,
            num_heads=attention_heads,
            dropout=attention_dropout,
        )
        
        self.cross_attn = CrossMultiheadAttention(
            embed_dim=embed_dim,
            num_heads=attention_heads,
            dropout=attention_dropout,
        )
        
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.cross_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_embed_dim)
        self.fc2 = nn.Linear(ffn_embed_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def _get_activation_fn(self, activation):
        if activation == "relu":
            return F.relu
        elif activation == "gelu":
            return F.gelu
        elif activation == "tanh":
            return torch.tanh
        elif activation == "linear":
            return lambda x: x
        else:
            raise RuntimeError(f"Unknown activation function: {activation}")

    def forward(
        self,
        x: torch.Tensor,
        encoder_out: torch.Tensor = None,
        attn_bias: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        encoder_attn_bias: Optional[torch.Tensor] = None,
        encoder_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Self attention
        residual = x
        if not self.post_ln:
            x = self.self_attn_layer_norm(x)
        x = self.self_attn(x, key_padding_mask=padding_mask, attn_bias=attn_bias)
        x = self.dropout(x)
        x = residual + x
        if self.post_ln:
            x = self.self_attn_layer_norm(x)
            
        # Cross attention  
        if encoder_out is not None:
            residual = x
            if not self.post_ln:
                x = self.cross_attn_layer_norm(x)
            x = self.cross_attn(x, encoder_out, encoder_out, 
                              key_padding_mask=encoder_padding_mask, 
                              attn_bias=encoder_attn_bias)
            x = self.dropout(x)
            x = residual + x
            if self.post_ln:
                x = self.cross_attn_layer_norm(x)
        
        # Feed forward
        residual = x
        if not self.post_ln:
            x = self.final_layer_norm(x)
        x = self.activation_fn(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        x = residual + x
        if self.post_ln:
            x = self.final_layer_norm(x)
            
        return x


# =============== Transformer With Pair ===============
class TransformerEncoderWithPair(nn.Module):
    def __init__(
        self,
        encoder_layers: int = 6,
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
        shared_attention_layer = None
    ) -> None:
        super().__init__()
        
        self.emb_dropout = emb_dropout
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        self.attention_heads = attention_heads
        self.emb_layer_norm = nn.LayerNorm(embed_dim)
        
        if shared_attention_layer is None:
            self.layers = nn.ModuleList([
                TransformerEncoderLayer(
                    embed_dim=embed_dim,
                    ffn_embed_dim=ffn_embed_dim,
                    attention_heads=attention_heads,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                    activation_dropout=activation_dropout,
                    activation_fn=activation_fn,
                    post_ln=post_ln,
                ) for _ in range(encoder_layers)
            ])
        else:
            self.layers = nn.ModuleList([shared_attention_layer for _ in range(encoder_layers)])
            
        self.final_head_layer_norm = None
        if not no_final_head_layer_norm:
            self.final_head_layer_norm = nn.LayerNorm(attention_heads)

    def forward(
        self,
        emb: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        
        batch_size, seq_len, _ = emb.size()
        emb = self.emb_layer_norm(emb)
        x = F.dropout(emb, p=self.emb_dropout, training=self.training)
        
        # Create result object to hold both sequence and pair representations
        class EncoderResult:
            def __init__(self):
                self.last_hidden_state = None
                self.pair_rep = None
        
        result = EncoderResult()
        
        def fill_attn_mask(attn_mask, padding_mask, fill_val=float("-inf")):
            """Apply key padding mask into attn_bias safely.

            Only mask columns (keys) corresponding to padded tokens. Do NOT
            mask rows (queries), otherwise entire rows may become -inf and
            softmax would return NaN.
            """
            if attn_mask is not None and padding_mask is not None:
                attn_mask = attn_mask.clone()
                # attn_mask: [batch * num_heads, L, L]
                # padding_mask: [batch, L]
                batch_size = padding_mask.size(0)
                num_heads = attn_mask.size(0) // batch_size
                l = attn_mask.size(-1)
                # reshape to [B, H, L, L]
                attn_mask = attn_mask.view(batch_size, num_heads, l, l)
                # mask columns (keys): broadcast over head and query dims
                key_mask = padding_mask.unsqueeze(1).unsqueeze(2).to(torch.bool)  # [B,1,1,L]
                attn_mask.masked_fill_(key_mask, fill_val)
                # reshape back
                attn_mask = attn_mask.view(-1, l, l)
            return attn_mask
        
        # Keep a copy before masking to compute delta
        input_attn_mask = attn_mask.clone() if attn_mask is not None else None
        attn_mask = fill_attn_mask(attn_mask, padding_mask)
        
        for layer in self.layers:
            x = layer(x, attn_bias=attn_mask, padding_mask=padding_mask)
        
        result.last_hidden_state = x
        
        # Pair representation aligned to attention bias space: reshape attn_mask to [B,L,L,H]
        if attn_mask is not None:
            B = padding_mask.size(0) if padding_mask is not None else batch_size
            l = attn_mask.size(-1)
            num_heads = attn_mask.size(0) // B
            pair_rep = attn_mask.view(B, num_heads, l, l).permute(0, 2, 3, 1).contiguous()  # [B,L,L,H]
            result.pair_rep = pair_rep
            # Delta pair representation: current minus original (zeros where padded)
            if input_attn_mask is not None:
                base = fill_attn_mask(input_attn_mask, padding_mask, 0)
                delta = attn_mask - base
                delta_rep = delta.view(B, num_heads, l, l).permute(0, 2, 3, 1).contiguous()
                result.delta_pair_rep = delta_rep
            else:
                result.delta_pair_rep = None
        else:
            result.pair_rep = None
            result.delta_pair_rep = None
        
        return result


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
        shared_attention_layer = None
    ) -> None:
        super().__init__()
        
        self.emb_dropout = emb_dropout
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        self.attention_heads = attention_heads
        self.emb_layer_norm = nn.LayerNorm(embed_dim)
        
        if shared_attention_layer is None:
            self.layers = nn.ModuleList([
                TransformerDecoderLayer(
                    embed_dim=embed_dim,
                    ffn_embed_dim=ffn_embed_dim,
                    attention_heads=attention_heads,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                    activation_dropout=activation_dropout,
                    activation_fn=activation_fn,
                    post_ln=post_ln,
                ) for _ in range(decoder_layers)
            ])
        else:
            self.layers = nn.ModuleList([shared_attention_layer for _ in range(decoder_layers)])
            
        self.final_head_layer_norm = None
        if not no_final_head_layer_norm:
            self.final_head_layer_norm = nn.LayerNorm(attention_heads)

    def forward(
        self,
        emb: torch.Tensor,
        encoder_out: torch.Tensor = None,
        attn_mask: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        encoder_attn_bias: Optional[torch.Tensor] = None,
        encoder_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        
        seq_len, batch_size, _ = emb.size()
        emb = self.emb_layer_norm(emb)
        x = F.dropout(emb, p=self.emb_dropout, training=self.training)
        
        # Create result object to hold both sequence and pair representations
        class DecoderResult:
            def __init__(self):
                self.last_hidden_state = None
                self.pair_rep = None
        
        result = DecoderResult()
        
        def fill_attn_mask(attn_mask, padding_mask, fill_val=float("-inf")):
            if attn_mask is not None and padding_mask is not None:
                # attn_mask: [B*H, L, L]; padding_mask: [B, L]
                bsz = padding_mask.size(0)
                l = attn_mask.size(-1)
                num_heads = attn_mask.size(0) // bsz
                m = attn_mask.view(bsz, num_heads, l, l)
                # mask columns (keys) for padded positions to avoid NaN in softmax
                key_mask = padding_mask.unsqueeze(1).unsqueeze(2).to(torch.bool)  # [B,1,1,L]
                m.masked_fill_(key_mask, fill_val)
                # optionally also mask rows (queries) if desired for strictness
                # query_mask = padding_mask.unsqueeze(1).unsqueeze(3).to(torch.bool)  # [B,1,L,1]
                # m.masked_fill_(query_mask, fill_val)
                attn_mask = m.view(-1, l, l)
            return attn_mask
        
        # Keep copies before masking for delta computation
        input_self_attn = attn_mask.clone() if attn_mask is not None else None
        input_enc_attn = encoder_attn_bias.clone() if encoder_attn_bias is not None else None
        attn_mask = fill_attn_mask(attn_mask, padding_mask)
        encoder_attn_bias = fill_attn_mask(encoder_attn_bias, encoder_padding_mask)
        
        # Keep representation in [L,B,H] through decoder layers
        enc_out_seq = encoder_out  # expected [L,B,H]
        for layer in self.layers:
            x = layer(x, encoder_out=enc_out_seq, attn_bias=attn_mask, 
                     padding_mask=padding_mask, encoder_attn_bias=encoder_attn_bias,
                     encoder_padding_mask=encoder_padding_mask)
        # Convert to [B,L,H] for outputs
        x_blh = x.transpose(0, 1)
        result.last_hidden_state = x_blh
        
        # Use attention bias (heads) as decoder pair representation to match encoder bias space
        if attn_mask is not None:
            B = padding_mask.size(0) if padding_mask is not None else x_blh.size(0)
            l = attn_mask.size(-1)
            num_heads = attn_mask.size(0) // B
            attn_heads = attn_mask.view(B, num_heads, l, l).permute(0, 2, 3, 1).contiguous()  # [B,L,L,H]
            result.pair_rep = attn_heads
            # Delta pair representation for decoder self-attention
            if input_self_attn is not None:
                base = fill_attn_mask(input_self_attn, padding_mask, 0)
                delta = attn_mask - base
                delta_rep = delta.view(B, num_heads, l, l).permute(0, 2, 3, 1).contiguous()
                result.delta_pair_rep = delta_rep
            else:
                result.delta_pair_rep = None
        else:
            result.pair_rep = None
            result.delta_pair_rep = None
        
        return result


# =============== Main UniMol Model ===============
class UniMolModel(nn.Module):
    """Native PyTorch UniMol Model without external dependencies"""
    
    def __init__(self, args, dictionary):
        super().__init__()
        self.args = args
        self.dictionary = dictionary
        
        # Model mode configuration
        self.model_mode = getattr(args, 'model_mode', 'pretrain_2d3d')
        
        # Basic architecture parameters
        self.encoder_layers = getattr(args, 'encoder_layers', 12)
        self.encoder_embed_dim = getattr(args, 'encoder_embed_dim', 512) 
        self.encoder_ffn_embed_dim = getattr(args, 'encoder_ffn_embed_dim', 2048)
        self.encoder_attention_heads = getattr(args, 'encoder_attention_heads', 8)
        self.decoder_layers = getattr(args, 'decoder_layers', 6)
        
        self.dropout = getattr(args, 'dropout', 0.1)
        self.attention_dropout = getattr(args, 'attention_dropout', 0.1)
        self.activation_dropout = getattr(args, 'activation_dropout', 0.0)
        self.emb_dropout = getattr(args, 'emb_dropout', 0.1)
        
        self.max_seq_len = getattr(args, 'max_seq_len', 512)
        self.max_atoms = getattr(args, 'max_atoms', 256)
        self.activation_fn = getattr(args, 'activation_fn', 'gelu')
        
        # Initialize components based on model mode
        self._init_embeddings(args)
        self._init_encoders_decoders(args)
        self._init_heads(args, dictionary)

    def _init_embeddings(self, args):
        """Initialize embedding layers"""
        # Separate token embeddings (align with original checkpoint)
        self.embed_tokens_2d = nn.Embedding(
            len(self.dictionary), self.encoder_embed_dim, 
            padding_idx=self.dictionary.pad()
        )
        self.embed_tokens_3d = nn.Embedding(
            len(self.dictionary), self.encoder_embed_dim, 
            padding_idx=self.dictionary.pad()
        )
        
        # Distance embedding (for 3D)
        if self.model_mode in ['pretrain_2d3d', 'pretrain_3d_only', 'finetune']:
            # Original naming and module structure; edge_types aligned to checkpoint (961 = 31*31)
            self.gbf = GaussianLayer(K=128, edge_types=961)
            self.gbf_proj = NonLinearHead(128, self.encoder_attention_heads, self.activation_fn)
            
        # 2D edge/spatial feature modules (align to original)
        if self.model_mode in ['pretrain_2d3d', 'pretrain_2d_only', 'finetune']:
            # Align with checkpoint: use K_2D=128 so spd_proj.linear1 has [128,128]
            self.K_2D = 128
            # Edge encoder: maps discrete 2D edge inputs to K-dim features
            self.edge_encoder = nn.Embedding(128, self.K_2D, padding_idx=0)
            init.xavier_uniform_(self.edge_encoder.weight)
            # Edge distance encoder uses heads dimension per checkpoint: Embedding(512*H*H, 1)
            H = self.encoder_attention_heads
            self.edge_dis_encoder = nn.Embedding(512 * H * H, 1)
            init.xavier_uniform_(self.edge_dis_encoder.weight)
            # SPD projection K -> heads
            self.spd_proj = NonLinearHead(self.K_2D, self.encoder_attention_heads, self.activation_fn)
            # Spatial position bias per head
            self.spatial_pos_encoder = nn.Embedding(512, self.encoder_attention_heads, padding_idx=0)
            init.xavier_uniform_(self.spatial_pos_encoder.weight)
            
        # 2D features embedding
        if self.model_mode in ['pretrain_2d3d', 'pretrain_2d_only', 'finetune']:
            self.atom_feature = AtomFeature(
                num_heads=self.encoder_attention_heads,
                num_atoms=512,
                num_in_degree=128,
                hidden_dim=self.encoder_embed_dim
            )

        # MLPs for reconstructing node features x_hat from token embeddings
        hidden_sizes = [self.encoder_embed_dim, self.encoder_embed_dim // 2, self.encoder_embed_dim]
        self.mlp_2d = MLP(self.encoder_embed_dim, hidden_sizes, self.encoder_embed_dim)
        self.mlp_3d = MLP(self.encoder_embed_dim, hidden_sizes, self.encoder_embed_dim)
            
    def _init_encoders_decoders(self, args):
        """Initialize encoder and decoder"""
        # Shared attention layers (share weights across encoders/decoders as in original)
        self.shared_self_attn = tel.TransformerEncoderLayer(
            embed_dim=self.encoder_embed_dim,
            ffn_embed_dim=self.encoder_ffn_embed_dim,
            attention_heads=self.encoder_attention_heads,
            dropout=self.dropout,
            attention_dropout=self.attention_dropout,
            activation_dropout=self.activation_dropout,
            activation_fn=self.activation_fn,
        )
        self.shared_self_attn_decoder = tdl.TransformerDecoderLayer(
            embed_dim=self.encoder_embed_dim,
            ffn_embed_dim=self.encoder_ffn_embed_dim,
            attention_heads=self.encoder_attention_heads,
            dropout=self.dropout,
            attention_dropout=self.attention_dropout,
            activation_dropout=self.activation_dropout,
            activation_fn=self.activation_fn,
        )

        # Three encoders: 2D, 3D, MM (share self-attention via shared_enc_layer)
        self.encoder_2d = tewp.TransformerEncoderWithPair(
            encoder_layers=self.encoder_layers,
            embed_dim=self.encoder_embed_dim,
            ffn_embed_dim=self.encoder_ffn_embed_dim,
            attention_heads=self.encoder_attention_heads,
            emb_dropout=self.emb_dropout,
            dropout=self.dropout,
            attention_dropout=self.attention_dropout,
            activation_dropout=self.activation_dropout,
            max_seq_len=self.max_seq_len,
            activation_fn=self.activation_fn,
            shared_attention_layer=self.shared_self_attn,
        )
        self.encoder_3d = tewp.TransformerEncoderWithPair(
            encoder_layers=self.encoder_layers,
            embed_dim=self.encoder_embed_dim,
            ffn_embed_dim=self.encoder_ffn_embed_dim,
            attention_heads=self.encoder_attention_heads,
            emb_dropout=self.emb_dropout,
            dropout=self.dropout,
            attention_dropout=self.attention_dropout,
            activation_dropout=self.activation_dropout,
            max_seq_len=self.max_seq_len,
            activation_fn=self.activation_fn,
            shared_attention_layer=self.shared_self_attn,
        )
        self.encoder_mm = tewp.TransformerEncoderWithPair(
            encoder_layers=self.encoder_layers,
            embed_dim=self.encoder_embed_dim,
            ffn_embed_dim=self.encoder_ffn_embed_dim,
            attention_heads=self.encoder_attention_heads,
            emb_dropout=self.emb_dropout,
            dropout=self.dropout,
            attention_dropout=self.attention_dropout,
            activation_dropout=self.activation_dropout,
            max_seq_len=self.max_seq_len,
            activation_fn=self.activation_fn,
            shared_attention_layer=self.shared_self_attn,
        )

        # Two decoders: 3D->2D and 2D->3D (share attention via shared_dec_layer)
        self.decoder_3dto2d = tdwp.TransformerDecoderWithPair(
            decoder_layers=self.decoder_layers,
            embed_dim=self.encoder_embed_dim,
            ffn_embed_dim=self.encoder_ffn_embed_dim,
            attention_heads=self.encoder_attention_heads,
            emb_dropout=self.emb_dropout,
            dropout=self.dropout,
            attention_dropout=self.attention_dropout,
            activation_dropout=self.activation_dropout,
            max_seq_len=self.max_seq_len,
            activation_fn=self.activation_fn,
            shared_attention_layer=self.shared_self_attn_decoder,
        )
        self.decoder_2dto3d = tdwp.TransformerDecoderWithPair(
            decoder_layers=self.decoder_layers,
            embed_dim=self.encoder_embed_dim,
            ffn_embed_dim=self.encoder_ffn_embed_dim,
            attention_heads=self.encoder_attention_heads,
            emb_dropout=self.emb_dropout,
            dropout=self.dropout,
            attention_dropout=self.attention_dropout,
            activation_dropout=self.activation_dropout,
            max_seq_len=self.max_seq_len,
            activation_fn=self.activation_fn,
            shared_attention_layer=self.shared_self_attn_decoder,
        )

    def _init_heads(self, args, dictionary):
        """Initialize prediction heads"""
        # Mask token prediction head
        self.lm_head = MaskLMHead(
            embed_dim=self.encoder_embed_dim,
            output_dim=len(dictionary),
            activation_fn=self.activation_fn,
            weight=None,
        )
        
        # Distance prediction head (3D)
        if self.model_mode in ['pretrain_2d3d', 'pretrain_3d_only', 'finetune']:
            self.dist_head = DistanceHead(
                heads=self.encoder_attention_heads,
                activation_fn=self.activation_fn,
            )
            
        # Spatial position head (2D)
        if self.model_mode in ['pretrain_2d3d', 'pretrain_2d_only', 'finetune']:
            self.stp_head = STPHead(
                heads=self.encoder_attention_heads,
                activation_fn=self.activation_fn,
            )

        # Coordinate head: project pair representation to per-pair weights, used to update coords
        if self.model_mode in ['pretrain_2d3d', 'pretrain_3d_only']:
            self.pair2coord_proj = NonLinearHead(
                input_dim=self.encoder_attention_heads,
                out_dim=1,
                activation_fn=self.activation_fn,
            )
            
        # Classification head (for finetuning)
        if self.model_mode == 'finetune':
            task_name = getattr(args, 'task_name', None)
            num_classes = getattr(args, 'num_classes', 1)
            
            if task_name:
                self.register_classification_head(
                    task_name,
                    num_classes=num_classes,
                    inner_dim=self.encoder_embed_dim,
                    activation_fn=self.activation_fn,
                )

    @classmethod
    def build_model(cls, args, task):
        """Build model for compatibility"""
        return cls(args, task.dictionary)

    def forward(
        self,
        src_tokens,
        src_distance=None,
        src_coord=None,
        src_edge_type=None,
        # 2D features
        src_edge_input=None,
        src_spatial_pos=None,
        src_node_feat=None,
        src_in_degree=None,
        encoder_masked_tokens=None,
        features_only=False,
        classification_head_name=None,
        **kwargs
    ):
        """Forward pass with mode-specific behavior"""
        
        # Create padding mask
        padding_mask = src_tokens.eq(self.dictionary.pad())
        
        # Route to appropriate forward function based on mode
        if self.model_mode == "pretrain_2d3d":
            return self._forward_pretrain_2d3d(
                src_tokens, src_distance, src_coord, src_edge_type,
                src_edge_input, src_spatial_pos, src_node_feat, src_in_degree,
                encoder_masked_tokens, features_only, classification_head_name,
                padding_mask, **kwargs
            )
        elif self.model_mode == "pretrain_2d_only":
            return self._forward_pretrain_2d_only(
                src_tokens, src_edge_input, src_spatial_pos, 
                src_node_feat, src_in_degree, encoder_masked_tokens, 
                features_only, classification_head_name, padding_mask, **kwargs
            )
        elif self.model_mode == "pretrain_3d_only":
            return self._forward_pretrain_3d_only(
                src_tokens, src_distance, src_coord, src_edge_type,
                encoder_masked_tokens, features_only, classification_head_name,
                padding_mask, **kwargs
            )
        elif self.model_mode == "finetune":
            return self._forward_finetune(
                src_tokens, src_distance, src_coord, src_edge_type,
                src_edge_input, src_spatial_pos, src_node_feat, src_in_degree,
                encoder_masked_tokens, features_only, classification_head_name,
                padding_mask, **kwargs
            )
        else:
            raise ValueError(f"Unknown model_mode: {self.model_mode}")

    def _forward_pretrain_2d3d(self, src_tokens, src_distance, src_coord, src_edge_type,
                              src_edge_input, src_spatial_pos, src_node_feat, src_in_degree,
                              encoder_masked_tokens, features_only, classification_head_name,
                              padding_mask, **kwargs):
        """Multi-modal pretraining forward pass"""
        
        # Get 3D features
        def get_dist_features(dist, et):
            n_node, n_node = dist.size()[-2:]
            gbf_result = self.gbf(dist, et)                 # [B, N, N, K]
            attn_heads = self.gbf_proj(gbf_result)                  # [B, N, N, H]
            flat = attn_heads.permute(0, 3, 1, 2).contiguous().view(-1, n_node, n_node)  # [B*H, N, N]
            heads = attn_heads                                      # [B, N, N, H]
            return flat, heads

        graph_attn_bias, graph_attn_bias_heads = get_dist_features(src_distance, src_edge_type)
        
        # Get 2D features (align to original): returns flat [B*H,L,L] and heads [B,L,L,H]
        def get_2d_features(edge_input, spatial_pos):
            # edge_input: [B, N, N, D, C] (Long); spatial_pos: [B, N, N] (Long)
            B, N, _, D, C = edge_input.shape
            # Embed and average over edge-type dimension C -> [B, N, N, D, K]
            x = self.edge_encoder(edge_input.long()).mean(dim=-2)  # [B,N,N,D,K]
            # Aggregate over D with SPD normalization -> keep K-dim for spd_proj input
            sp = spatial_pos.clamp_min(1).float().unsqueeze(-1)  # [B,N,N,1]
            x = x.sum(dim=-2) / sp  # [B,N,N,K]
            # Project K -> H and add spatial position bias
            x_heads = self.spd_proj(x)  # [B,N,N,H]
            sp_bias = self.spatial_pos_encoder(spatial_pos.long())  # [B,N,N,H]
            heads = x_heads + sp_bias
            # Flatten to [B*H, N, N]
            flat = heads.permute(0, 3, 1, 2).contiguous().view(-1, N, N)
            return flat, heads
            
        graph_2d_bias, graph_2d_bias_heads = get_2d_features(src_edge_input, src_spatial_pos)
        
        # Combine 2D and 3D features
        combined_bias = graph_attn_bias + graph_2d_bias
        
        # Token embeddings for encoder (2D embedding for fused path)
        x = self.embed_tokens_2d(src_tokens)
        
        # 2D/3D node features (ground truth features)
        node_feature_2d = self.atom_feature(src_node_feat, None, "2d", src_in_degree=src_in_degree)
        node_feature_3d = self.atom_feature(src_node_feat, src_distance, "3d", src_in_degree=src_in_degree)
        # Combine 2D node features into token input
        x = x + node_feature_2d
        
        # Prepare sequence-first for encoder
        x_seq = x.transpose(0, 1)  # (seq_len, batch, embed_dim)
        # Use shared encoders that return x, attn_heads, delta, ... with input [B,L,H]
        x_blh = x
        enc3d_x, enc3d_attn_heads, enc3d_delta, _, _, _ = self.encoder_3d(x_blh, attn_mask=graph_attn_bias, padding_mask=padding_mask)
        # 2D encoder returns merged_attn_mask (flattened) as last output; use it for decoder encoder_attn_bias
        enc2d_x, enc2d_attn_heads, enc2d_delta, _, _, enc2d_merged = self.encoder_2d(x_blh, attn_mask=graph_2d_bias, padding_mask=padding_mask)
        # Prepare 3D target embedding for 2->3 decoder
        x3d_hat_in = self.embed_tokens_3d(src_tokens)
        x3d_hat = self.mlp_3d(x3d_hat_in)
        # 2D -> 3D decoder to produce fused representation and pair-bias, aligned with original
        dec_2to3_x, dec_2to3_pair, dec_2to3_delta, _, _ = self.decoder_2dto3d(
            x3d_hat,
            encoder_out=enc2d_x,
            attn_mask=graph_2d_bias,
            padding_mask=padding_mask,
            encoder_attn_bias=enc2d_merged,
            encoder_padding_mask=None,
        )
        # Build multimodal inputs from 2D path + decoder outputs
        mol_rep = enc2d_x + dec_2to3_x  # [B,L,H]
        mm_bias_heads = graph_2d_bias_heads + dec_2to3_pair  # [B,L,L,H]
        mm_bias = mm_bias_heads.permute(0, 3, 1, 2).contiguous().view(-1, mm_bias_heads.size(1), mm_bias_heads.size(2))
        encmm_x, encmm_attn_heads, encmm_delta, _, _, _ = self.encoder_mm(mol_rep, attn_mask=mm_bias, padding_mask=padding_mask)
        
        # Prepare results
        result = {
            "encoder_out": encmm_x,
            "encoder_padding_mask": padding_mask,
            # expose modality-specific reps for CL
            "encoder_rep_2d": enc2d_x,
            "encoder_rep_3d": enc3d_x,
            "encoder_pair_rep": encmm_attn_heads,
            "encoder_delta_pair_2d": enc2d_delta,
            "encoder_delta_pair_3d": enc3d_delta,
        }

        if not features_only:
            result["logits"] = self.lm_head(encmm_x, encoder_masked_tokens)
            result["dist_logits"] = self.dist_head(encmm_attn_heads)
            result["stp_logits"] = self.stp_head(encmm_attn_heads)

        # Node feature recon targets and predictions for nf loss alignment with original
        # Ground-truth node features x (2d/3d)
        result["x_2d"] = node_feature_2d  # [B, L, H]
        result["x_3d"] = node_feature_3d  # [B, L, H]
        # Predicted x_hat from token embeddings via small MLPs
        x2d_hat_in = self.embed_tokens_2d(src_tokens)
        result["x_2d_hat"] = self.mlp_2d(x2d_hat_in)
        result["x_3d_hat"] = x3d_hat

        # Decoders to reconstruct modality representations and pair-bias (align with original)
        if not features_only:
            # Compute both decoders for reconstruction losses
            dec_3to2_x, dec_3to2_pair, dec_3to2_delta, _, _ = self.decoder_3dto2d(
                result["x_2d_hat"],
                encoder_out=enc3d_x,
                attn_mask=graph_attn_bias,
                padding_mask=padding_mask,
                encoder_attn_bias=graph_attn_bias,  # use 3D bias as encoder attn bias
                encoder_padding_mask=None,
            )
            # dec_2to3 already computed above for fusion; reuse
            # Decoder sequence representations [B, L, H]
            result["decoder_mol_rep_3dto2d"] = dec_3to2_x
            result["decoder_mol_rep_2dto3d"] = dec_2to3_x
            # Decoder pair representations [B, L, L, H]
            result["decoder_attn_bias_3dto2d"] = dec_3to2_pair
            result["decoder_attn_bias_2dto3d"] = dec_2to3_pair
            # Delta pair representations (if computed)
            result["decoder_delta_pair_3to2d"] = dec_3to2_delta
            result["decoder_delta_pair_2to3d"] = dec_2to3_delta
            # Also expose original pair-bias in [B,L,L,H]
            result["graph_attn_bias_3d"] = enc3d_attn_heads
            result["graph_attn_bias_2d"] = graph_2d_bias_heads

        return result

    def _forward_pretrain_2d_only(self, src_tokens, src_edge_input, src_spatial_pos, 
                                 src_node_feat, src_in_degree, encoder_masked_tokens, 
                                 features_only, classification_head_name, padding_mask, **kwargs):
        """2D-only pretraining forward pass (aligned to original)"""
        
        def get_2d_features(edge_input, spatial_pos):
            B, N, _, D, C = edge_input.shape
            x = self.edge_encoder(edge_input.long()).mean(dim=-2)  # [B,N,N,D,K]
            sp = spatial_pos.clamp_min(1).float().unsqueeze(-1)
            x = x.sum(dim=-2) / sp  # [B,N,N,K]
            heads = self.spd_proj(x) + self.spatial_pos_encoder(spatial_pos.long())  # [B,N,N,H]
            flat = heads.permute(0, 3, 1, 2).contiguous().view(-1, N, N)
            return flat, heads
            
        graph_2d_bias, graph_2d_bias_heads = get_2d_features(src_edge_input, src_spatial_pos)
        
        # Token embeddings + 2D node features
        x = self.embed_tokens_2d(src_tokens)
        node_feature_2d = self.atom_feature(src_node_feat, None, "2d", src_in_degree=src_in_degree)
        x = x + node_feature_2d  # [B,L,H]
        
        # 2D encoder
        enc2d_x, enc2d_attn_heads, enc2d_delta, _, _, _ = self.encoder_2d(x, attn_mask=graph_2d_bias, padding_mask=padding_mask)
        
        result = {
            "encoder_out": enc2d_x,
            "encoder_padding_mask": padding_mask,
        }
        if not features_only:
            result["logits"] = self.lm_head(enc2d_x, encoder_masked_tokens)
            result["stp_logits"] = self.stp_head(enc2d_attn_heads)
        return result

    def _forward_pretrain_3d_only(self, src_tokens, src_distance, src_coord, src_edge_type,
                                 encoder_masked_tokens, features_only, classification_head_name,
                                 padding_mask, **kwargs):
        """3D-only pretraining forward pass (aligned to original)"""
        
        def get_dist_features(dist, et):
            n_node, n_node = dist.size()[-2:]
            gbf_result = self.gbf(dist, et)  # [B,N,N,K]
            attn_heads = self.gbf_proj(gbf_result)   # [B,N,N,H]
            flat = attn_heads.permute(0, 3, 1, 2).contiguous().view(-1, n_node, n_node)  # [B*H,N,N]
            return flat, attn_heads

        graph_attn_bias, graph_attn_heads = get_dist_features(src_distance, src_edge_type)
        
        # Token embeddings (3D-only path does not add node feature)
        x = self.embed_tokens_3d(src_tokens)
        
        # 3D encoder
        enc3d_x, enc3d_attn_heads, enc3d_delta, _, _, _ = self.encoder_3d(x, attn_mask=graph_attn_bias, padding_mask=padding_mask)
        
        result = {
            "encoder_out": enc3d_x,
            "encoder_padding_mask": padding_mask,
        }
        if not features_only:
            result["logits"] = self.lm_head(enc3d_x, encoder_masked_tokens)
            result["dist_logits"] = self.dist_head(enc3d_attn_heads)
        return result

    def _forward_finetune(self, src_tokens, src_distance, src_coord, src_edge_type,
                         src_edge_input, src_spatial_pos, src_node_feat, src_in_degree,
                         encoder_masked_tokens, features_only, classification_head_name,
                         padding_mask, **kwargs):
        """Finetuning forward pass (aligned to original fusion: 2D enc + 2->3 dec -> MM enc)"""
        
        # If 2D graph features are not provided (3D-only finetune),
        # synthesize 2D pair-bias via the 3D->2D decoder, then follow the standard fusion path.
        if src_edge_input is None or src_spatial_pos is None:
            def get_dist_features(dist, et):
                n_node, n_node = dist.size()[-2:]
                gbf_result = self.gbf(dist, et)
                attn_heads = self.gbf_proj(gbf_result)
                flat = attn_heads.permute(0, 3, 1, 2).contiguous().view(-1, n_node, n_node)
                return flat, attn_heads

            # 3D bias and 3D encoder
            graph_attn_bias, enc3d_attn_heads = get_dist_features(src_distance, src_edge_type)
            x3d_tok = self.embed_tokens_3d(src_tokens)
            enc3d_x, enc3d_attn_heads, enc3d_delta, _, _, _ = self.encoder_3d(
                x3d_tok, attn_mask=graph_attn_bias, padding_mask=padding_mask
            )

            # Use the 3D->2D decoder to synthesize the 2D pair representation and use it as 2D encoder bias
            x2d_hat_in = self.embed_tokens_2d(src_tokens)
            x2d_hat = self.mlp_2d(x2d_hat_in)
            dec_3to2_x, dec_3to2_pair, dec_3to2_delta, _, _ = self.decoder_3dto2d(
                x2d_hat,
                encoder_out=enc3d_x,
                attn_mask=graph_attn_bias,
                padding_mask=padding_mask,
                encoder_attn_bias=graph_attn_bias,
                encoder_padding_mask=None,
            )
            # Flatten pair heads [B, L, L, H] to [B*H, L, L]
            mm_N = dec_3to2_pair.size(1)
            graph_2d_bias_heads = dec_3to2_pair
            graph_2d_bias = graph_2d_bias_heads.permute(0, 3, 1, 2).contiguous().view(-1, mm_N, mm_N)

            # 2D encoder and 2D->3D decoder, consistent with the original fusion path
            x2d_tok = self.embed_tokens_2d(src_tokens)
            node_feature_2d = self.atom_feature(src_node_feat, None, "2d", src_in_degree=src_in_degree)
            x2d_in = x2d_tok + node_feature_2d
            enc2d_x, enc2d_attn_heads, enc2d_delta, _, _, enc2d_merged = self.encoder_2d(
                x2d_in, attn_mask=graph_2d_bias, padding_mask=padding_mask
            )

            x3d_hat_in = self.embed_tokens_3d(src_tokens)
            x3d_hat = self.mlp_3d(x3d_hat_in)
            dec_2to3_x, dec_2to3_pair, dec_2to3_delta, _, _ = self.decoder_2dto3d(
                x3d_hat,
                encoder_out=enc2d_x,
                attn_mask=graph_2d_bias,
                padding_mask=padding_mask,
                encoder_attn_bias=enc2d_merged,
                encoder_padding_mask=None,
            )

            # Fusion and multi-modal encoder
            mol_rep = enc2d_x + dec_2to3_x
            mm_bias_heads = graph_2d_bias_heads + dec_2to3_pair
            mm_bias = mm_bias_heads.permute(0, 3, 1, 2).contiguous().view(-1, mm_bias_heads.size(1), mm_bias_heads.size(2))
            encmm_x, encmm_attn_heads, encmm_delta, _, _, _ = self.encoder_mm(
                mol_rep, attn_mask=mm_bias, padding_mask=padding_mask
            )

            result = {
                "encoder_out": encmm_x,
                "encoder_padding_mask": padding_mask,
            }
            if not features_only:
                if (
                    classification_head_name is not None
                    and hasattr(self, 'classification_heads')
                    and classification_head_name in self.classification_heads
                ):
                    result[classification_head_name] = self.classification_heads[classification_head_name](encmm_x)
                else:
                    result["logits"] = self.lm_head(encmm_x, encoder_masked_tokens)
                    result["dist_logits"] = self.dist_head(encmm_attn_heads)
                    result["stp_logits"] = self.stp_head(encmm_attn_heads)
            return result

        def get_dist_features(dist, et):
            n_node, n_node = dist.size()[-2:]
            gbf_result = self.gbf(dist, et)
            attn_heads = self.gbf_proj(gbf_result)
            flat = attn_heads.permute(0, 3, 1, 2).contiguous().view(-1, n_node, n_node)
            return flat, attn_heads
        
        def get_2d_features(edge_input, spatial_pos):
            B, N, _, D, C = edge_input.shape
            x = self.edge_encoder(edge_input.long()).mean(dim=-2)
            sp = spatial_pos.clamp_min(1).float().unsqueeze(-1)
            x = x.sum(dim=-2) / sp
            heads = self.spd_proj(x) + self.spatial_pos_encoder(spatial_pos.long())
            flat = heads.permute(0, 3, 1, 2).contiguous().view(-1, N, N)
            return flat, heads

        graph_attn_bias, graph_attn_bias_heads = get_dist_features(src_distance, src_edge_type)
        graph_2d_bias, graph_2d_bias_heads = get_2d_features(src_edge_input, src_spatial_pos)
        
        # Token embeddings + 2D/3D node features
        x = self.embed_tokens_2d(src_tokens)
        node_feature_2d = self.atom_feature(src_node_feat, None, "2d", src_in_degree=src_in_degree)
        node_feature_3d = self.atom_feature(src_node_feat, src_distance, "3d", src_in_degree=src_in_degree)
        x = x + node_feature_2d
        
        # Encoders
        enc3d_x, enc3d_attn_heads, enc3d_delta, _, _, _ = self.encoder_3d(x, attn_mask=graph_attn_bias, padding_mask=padding_mask)
        enc2d_x, enc2d_attn_heads, enc2d_delta, _, _, enc2d_merged = self.encoder_2d(x, attn_mask=graph_2d_bias, padding_mask=padding_mask)
        
        # 2D -> 3D decoder for fusion
        x3d_hat_in = self.embed_tokens_3d(src_tokens)
        x3d_hat = self.mlp_3d(x3d_hat_in)
        dec_2to3_x, dec_2to3_pair, dec_2to3_delta, _, _ = self.decoder_2dto3d(
            x3d_hat,
            encoder_out=enc2d_x,
            attn_mask=graph_2d_bias,
            padding_mask=padding_mask,
            encoder_attn_bias=enc2d_merged,
            encoder_padding_mask=None,
        )
        
        mol_rep = enc2d_x + dec_2to3_x
        mm_bias_heads = graph_2d_bias_heads + dec_2to3_pair
        mm_bias = mm_bias_heads.permute(0, 3, 1, 2).contiguous().view(-1, mm_bias_heads.size(1), mm_bias_heads.size(2))
        encmm_x, encmm_attn_heads, encmm_delta, _, _, _ = self.encoder_mm(mol_rep, attn_mask=mm_bias, padding_mask=padding_mask)
        
        result = {
            "encoder_out": encmm_x,
            "encoder_padding_mask": padding_mask,
        }
        
        if not features_only:
            if classification_head_name is not None and hasattr(self, 'classification_heads') and classification_head_name in self.classification_heads:
                result[classification_head_name] = self.classification_heads[classification_head_name](encmm_x)
            else:
                result["logits"] = self.lm_head(encmm_x, encoder_masked_tokens)
                result["dist_logits"] = self.dist_head(encmm_attn_heads)
                result["stp_logits"] = self.stp_head(encmm_attn_heads)
        
        return result

    def register_classification_head(
        self, name, num_classes=None, inner_dim=None, **kwargs
    ):
        """Register a classification head"""
        if inner_dim is None:
            inner_dim = self.encoder_embed_dim
        if num_classes is None:
            num_classes = 1
            
        if not hasattr(self, 'classification_heads'):
            self.classification_heads = nn.ModuleDict()
            
        self.classification_heads[name] = ClassificationHead(
            input_dim=self.encoder_embed_dim,
            inner_dim=inner_dim,
            num_classes=num_classes,
            activation_fn=self.activation_fn,
            pooler_dropout=self.dropout,
        )

    def set_num_updates(self, num_updates):
        """Set number of updates"""
        self.num_updates = num_updates

    def get_num_updates(self):
        """Get number of updates"""
        return getattr(self, 'num_updates', 0)

    def _get_activation_function(self, activation_fn_name):
        """Get activation function by name"""
        if activation_fn_name == "relu":
            return F.relu
        elif activation_fn_name == "gelu":
            return F.gelu
        elif activation_fn_name == "tanh":
            return torch.tanh
        elif activation_fn_name == "linear":
            return lambda x: x
        else:
            raise RuntimeError(f"Unknown activation function: {activation_fn_name}")


# =============== Utility Classes ===============
class MLP(nn.Module):
    """Simple MLP used for x_hat projection.

    Use attribute name `model` to match checkpoints saved with keys like
    `mlp_2d.model.0.weight` instead of `mlp_2d.layers.0.weight`.
    """
    def __init__(self, input_size, hidden_sizes, output_size, activation=nn.ReLU()):
        super().__init__()

        seq = []
        prev_size = input_size
        for hidden_size in hidden_sizes:
            seq.append(nn.Linear(prev_size, hidden_size))
            seq.append(activation)
            prev_size = hidden_size
        seq.append(nn.Linear(prev_size, output_size))

        # Name must be `model` to align with checkpoint naming
        self.model = nn.Sequential(*seq)

    def forward(self, x):
        return self.model(x)


class MaskLMHead(nn.Module):
    """Head for masked language modeling."""

    def __init__(self, embed_dim, output_dim, activation_fn, weight=None):
        super().__init__()
        self.dense = nn.Linear(embed_dim, embed_dim)
        self.activation_fn = self._get_activation_fn(activation_fn)
        self.layer_norm = nn.LayerNorm(embed_dim)

        if weight is None:
            weight = nn.Linear(embed_dim, output_dim, bias=False).weight
        self.weight = weight
        self.bias = nn.Parameter(torch.zeros(output_dim))

    def _get_activation_fn(self, activation):
        if activation == "relu":
            return F.relu
        elif activation == "gelu":
            return F.gelu
        elif activation == "tanh":
            return torch.tanh
        elif activation == "linear":
            return lambda x: x
        else:
            raise RuntimeError(f"Unknown activation function: {activation}")

    def forward(self, features, masked_tokens=None, **kwargs):
        # features is [seq_len, batch_size, embed_dim]
        # masked_tokens is [batch_size, seq_len] (boolean mask)
        # Convert features to [batch_size, seq_len, embed_dim] for indexing
        if features.dim() == 3 and features.size(0) != masked_tokens.size(0) if masked_tokens is not None else True:
            # If first dimension is seq_len, transpose to [batch_size, seq_len, embed_dim]
            features = features.transpose(0, 1)  # [seq_len, batch_size, embed_dim] -> [batch_size, seq_len, embed_dim]
        
        # Only project the masked tokens while training,
        # saves both memory and computation
        if masked_tokens is not None:
            # features is now [batch_size, seq_len, embed_dim]
            # masked_tokens is [batch_size, seq_len]
            # Use masked_tokens to select only masked positions
            features = features[masked_tokens]

        x = self.dense(features)
        x = self.activation_fn(x)
        x = self.layer_norm(x)
        # project back to size of vocabulary with bias
        x = F.linear(x, self.weight) + self.bias
        return x


class ClassificationHead(nn.Module):
    """Head for sentence-level classification tasks."""

    def __init__(
        self,
        input_dim,
        inner_dim,
        num_classes,
        activation_fn,
        pooler_dropout,
    ):
        super().__init__()
        self.dense = nn.Linear(input_dim, inner_dim)
        self.activation_fn = self._get_activation_fn(activation_fn)
        self.dropout = nn.Dropout(p=pooler_dropout)
        self.out_proj = nn.Linear(inner_dim, num_classes)

    def _get_activation_fn(self, activation):
        if activation == "relu":
            return F.relu
        elif activation == "gelu":
            return F.gelu
        elif activation == "tanh":
            return torch.tanh
        elif activation == "linear":
            return lambda x: x
        else:
            raise RuntimeError(f"Unknown activation function: {activation}")

    def forward(self, features, **kwargs):
        # 标准输入应为 [B, L, H]，取第一个 token 作为 CLS
        # 兼容误用的 [L, B, H]（由上游少数模块采用 seq-first 布局引入），
        # 在此统一到 batch-first，避免下游维度错配。
        if features.dim() != 3:
            raise ValueError(f"ClassificationHead expects 3D tensor, got {features.shape}")
        B_first_shape = features[:, 0, :]
        # 如果维度是 [L,B,H]，则应当从第 0 维取 CLS，再交换到 [B,H]
        seq_first = features.size(0) > features.size(1)
        if seq_first:
            x = features[0, :, :]
        else:
            x = B_first_shape
        x = self.dropout(x)
        x = self.dense(x)
        x = self.activation_fn(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


class NonLinearHead(nn.Module):
    """Head for simple classification tasks."""

    def __init__(
        self,
        input_dim,
        out_dim,
        activation_fn,
        hidden=None,
    ):
        super().__init__()
        hidden = input_dim if not hidden else hidden
        self.linear1 = nn.Linear(input_dim, hidden)
        self.linear2 = nn.Linear(hidden, out_dim)
        self.activation_fn = self._get_activation_fn(activation_fn)

    def _get_activation_fn(self, activation):
        if activation == "relu":
            return F.relu
        elif activation == "gelu":
            return F.gelu
        elif activation == "tanh":
            return torch.tanh
        elif activation == "linear":
            return lambda x: x
        else:
            raise RuntimeError(f"Unknown activation function: {activation}")

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation_fn(x)
        x = self.linear2(x)
        return x


class DistanceHead(nn.Module):
    def __init__(
        self,
        heads,
        activation_fn,
    ):
        super().__init__()
        self.dense = nn.Linear(heads, heads)
        self.layer_norm = nn.LayerNorm(heads)
        self.out_proj = nn.Linear(heads, 1)
        self.activation_fn = self._get_activation_fn(activation_fn)

    def _get_activation_fn(self, activation):
        if activation == "relu":
            return F.relu
        elif activation == "gelu":
            return F.gelu
        elif activation == "tanh":
            return torch.tanh
        elif activation == "linear":
            return lambda x: x
        else:
            raise RuntimeError(f"Unknown activation function: {activation}")

    def forward(self, x):
        # x is [B, L, L, H] where H is num_heads
        bsz, seq_len, seq_len, num_heads = x.size()
        # Reshape to [B*L*L, H] for dense layer (input dim is H)
        x = x.reshape(-1, num_heads)
        x = self.dense(x)
        x = self.activation_fn(x)
        x = self.layer_norm(x)
        # out_proj expects [*, H] and outputs [*, 1]
        x = self.out_proj(x)  # [B*L*L, H] -> [B*L*L, 1]
        # Reshape back to [B, L, L, 1]
        x = x.view(bsz, seq_len, seq_len, 1)
        # Make symmetric: (x + x^T) / 2
        x = (x + x.transpose(1, 2)) * 0.5
        return x


class STPHead(nn.Module):
    def __init__(
        self,
        heads,
        activation_fn,
    ):
        super().__init__()
        self.dense = nn.Linear(heads, heads)
        self.layer_norm = nn.LayerNorm(heads)
        self.out_proj = nn.Linear(heads, 1)
        self.activation_fn = self._get_activation_fn(activation_fn)

    def _get_activation_fn(self, activation):
        if activation == "relu":
            return F.relu
        elif activation == "gelu":
            return F.gelu
        elif activation == "tanh":
            return torch.tanh
        elif activation == "linear":
            return lambda x: x
        else:
            raise RuntimeError(f"Unknown activation function: {activation}")

    def forward(self, x):
        # x is [B, L, L, H] where H is num_heads
        bsz, seq_len, seq_len, num_heads = x.size()
        # Reshape to [B*L*L, H] for dense layer (input dim is H)
        x = x.reshape(-1, num_heads)
        x = self.dense(x)
        x = self.activation_fn(x)
        x = self.layer_norm(x)
        # out_proj expects [*, H] and outputs [*, 1]
        x = self.out_proj(x)  # [B*L*L, H] -> [B*L*L, 1]
        # Reshape back to [B, L, L, 1]
        x = x.view(bsz, seq_len, seq_len, 1)
        return x


class AtomFeature(nn.Module):
    """Compute atom features for each atom (2D/3D).

    Expose attributes to match checkpoint keys: `dist_sum_encoder` and `graph_token`.
    """
    def __init__(self, num_heads, num_atoms, num_in_degree, hidden_dim):
        super(AtomFeature, self).__init__()
        self.num_heads = num_heads
        self.num_atoms = num_atoms

        # Embeddings
        self.atom_encoder = nn.Embedding(num_atoms, hidden_dim, padding_idx=0)
        self.in_degree_encoder = nn.Embedding(num_in_degree, hidden_dim, padding_idx=0)
        self.dist_sum_encoder = nn.Embedding(512, hidden_dim, padding_idx=0)
        self.graph_token = nn.Embedding(1, hidden_dim)

        self.hidden_dim = hidden_dim

    def forward(self, src_node_feat, src_xd_feat, modality, src_in_degree=None):
        if modality == "2d":
            # Atom type and in-degree
            if src_node_feat is not None and src_node_feat.dim() == 3:
                atom_type = src_node_feat[:, :, 0]
            else:
                atom_type = src_node_feat

            if src_in_degree is not None:
                in_degree = src_in_degree
            else:
                if src_node_feat is not None and src_node_feat.dim() == 3 and src_node_feat.size(2) > 1:
                    in_degree = src_node_feat[:, :, 1]
                else:
                    in_degree = atom_type

            node_feature = self.atom_encoder(atom_type)
            degree_feature = self.in_degree_encoder(in_degree)
            return node_feature + degree_feature

        elif modality == "3d":
            # Atom type embedding plus distance-sum embedding
            atom_emb = None
            if src_node_feat is not None:
                if src_node_feat.dim() == 3:
                    atom_type = src_node_feat[:, :, 0]
                else:
                    atom_type = src_node_feat
                atom_emb = self.atom_encoder(atom_type)

            if src_xd_feat is not None:
                # src_xd_feat [B, L, L]
                dist_sum = src_xd_feat.sum(dim=-1).long().clamp_max(511)
                dist_emb = self.dist_sum_encoder(dist_sum)
                if atom_emb is None:
                    return dist_emb
                if atom_emb.size(1) != dist_emb.size(1):
                    min_len = min(atom_emb.size(1), dist_emb.size(1))
                    atom_emb = atom_emb[:, :min_len]
                    dist_emb = dist_emb[:, :min_len]
                return atom_emb + dist_emb
            else:
                if atom_emb is not None:
                    return atom_emb
                # Fallback zeros
                bsz = 1
                seqlen = 1
                return torch.zeros(bsz, seqlen, self.hidden_dim)
        else:
            raise ValueError(f"Unknown modality: {modality}")


@torch.jit.script
def gaussian(x, mean, std):
    pi = 3.14159
    a = (2 * pi) ** 0.5
    return torch.exp(-0.5 * (((x - mean) / std) ** 2)) / (a * std)


class GaussianLayer(nn.Module):
    def __init__(self, K=128, edge_types=1024):
        super().__init__()
        self.K = K
        # Original: global means/stds, per-edge mul/bias
        self.means = nn.Embedding(1, K)
        self.stds = nn.Embedding(1, K)
        self.mul = nn.Embedding(edge_types, 1)
        self.bias = nn.Embedding(edge_types, 1)
        nn.init.uniform_(self.means.weight, 0, 3)
        nn.init.uniform_(self.stds.weight, 0, 3)
        nn.init.constant_(self.bias.weight, 0)
        nn.init.constant_(self.mul.weight, 1)

    def forward(self, x, edge_type):
        mul = self.mul(edge_type).type_as(x)
        bias = self.bias(edge_type).type_as(x)
        x = mul * x.unsqueeze(-1) + bias
        x = x.expand(-1, -1, -1, self.K)
        mean = self.means.weight.float().view(-1)
        std = self.stds.weight.float().view(-1).abs() + 1e-5
        return gaussian(x.float(), mean, std).type_as(self.means.weight)


def base_architecture(args):
    """Set default architecture parameters"""
    args.encoder_layers = getattr(args, "encoder_layers", 12)
    args.encoder_embed_dim = getattr(args, "encoder_embed_dim", 512)
    args.encoder_ffn_embed_dim = getattr(args, "encoder_ffn_embed_dim", 2048)
    args.encoder_attention_heads = getattr(args, "encoder_attention_heads", 8)
    args.dropout = getattr(args, "dropout", 0.1)
    args.emb_dropout = getattr(args, "emb_dropout", 0.1)
    args.attention_dropout = getattr(args, "attention_dropout", 0.1)
    args.activation_dropout = getattr(args, "activation_dropout", 0.0)
    args.max_seq_len = getattr(args, "max_seq_len", 512)
    args.activation_fn = getattr(args, "activation_fn", "gelu")


def create_model(args, dictionary, model_mode=None):
    """Create model with specified mode"""
    if model_mode is not None:
        args.model_mode = model_mode
    
    # Set default architecture
    base_architecture(args)
    
    return UniMolModel(args, dictionary)
