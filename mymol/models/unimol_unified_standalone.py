"""
Standalone Unified UniMol Model
This file is a self-contained version that includes all necessary components
without external dependencies to the mymol package.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from typing import Optional
import numpy as np

try:
    from unicore.models import BaseUnicoreModel, register_model, register_model_architecture
    UNICORE_AVAILABLE = True
except ImportError:
    UNICORE_AVAILABLE = False
    BaseUnicoreModel = nn.Module
    def register_model(name):
        def decorator(cls):
            return cls
        return decorator
    def register_model_architecture(model_name, arch_name):
        def decorator(func):
            return func
        return decorator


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

        bsz, tgt_len, embed_dim = query.size()
        
        q = self.q_proj(query) * self.scaling
        k = self.k_proj(query)
        v = self.v_proj(query)

        q = q.view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)

        attn_weights = torch.matmul(q, k.transpose(-2, -1))
        
        if attn_bias is not None:
            attn_weights += attn_bias
            
        if key_padding_mask is not None:
            attn_weights = attn_weights.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf")
            )

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn = torch.matmul(attn_weights, v)
        attn = attn.transpose(1, 2).contiguous().view(bsz, tgt_len, embed_dim)
        attn = self.out_proj(attn)

        if return_attn:
            return attn, attn_weights
        return attn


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

        bsz, tgt_len, embed_dim = query.size()
        src_len = key.size(1)
        
        q = self.q_proj(query) * self.scaling
        k = self.k_proj(key)
        v = self.v_proj(value)

        q = q.view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, src_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, src_len, self.num_heads, self.head_dim).transpose(1, 2)

        attn_weights = torch.matmul(q, k.transpose(-2, -1))
        
        if attn_bias is not None:
            attn_weights += attn_bias
            
        if key_padding_mask is not None:
            attn_weights = attn_weights.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(1), float("-inf")
            )

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn = torch.matmul(attn_weights, v)
        attn = attn.transpose(1, 2).contiguous().view(bsz, tgt_len, embed_dim)
        attn = self.out_proj(attn)

        return attn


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
        self.self_attn = SelfMultiheadAttention(
            embed_dim=embed_dim,
            num_heads=attention_heads,
            dropout=attention_dropout,
        )
        
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        
        self.fc1 = nn.Linear(embed_dim, ffn_embed_dim)
        self.fc2 = nn.Linear(ffn_embed_dim, embed_dim)
        
        self.final_layer_norm = nn.LayerNorm(embed_dim)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(activation_dropout)
        
        self.activation_fn = self._get_activation_fn(activation_fn)
        self.post_ln = post_ln

    def _get_activation_fn(self, activation):
        if activation == "relu":
            return F.relu
        elif activation == "gelu":
            return F.gelu
        elif activation == "tanh":
            return torch.tanh
        else:
            return F.gelu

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
        x = self.self_attn(x, key_padding_mask=padding_mask, attn_bias=attn_bias)
        x = self.dropout1(x)
        x = residual + x
        if self.post_ln:
            x = self.self_attn_layer_norm(x)

        residual = x
        if not self.post_ln:
            x = self.final_layer_norm(x)
        x = self.fc1(x)
        x = self.activation_fn(x)
        x = self.dropout3(x)
        x = self.fc2(x)
        x = self.dropout2(x)
        x = residual + x
        if self.post_ln:
            x = self.final_layer_norm(x)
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
        self.final_layer_norm = nn.LayerNorm(embed_dim)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.dropout4 = nn.Dropout(activation_dropout)
        
        self.fc1 = nn.Linear(embed_dim, ffn_embed_dim)
        self.fc2 = nn.Linear(ffn_embed_dim, embed_dim)
        
        self.activation_fn = self._get_activation_fn(activation_fn)
        self.post_ln = post_ln

    def _get_activation_fn(self, activation):
        if activation == "relu":
            return F.relu
        elif activation == "gelu":
            return F.gelu
        elif activation == "tanh":
            return torch.tanh
        else:
            return F.gelu

    def forward(
        self,
        x: torch.Tensor,
        encoder_out:torch.Tensor=None,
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
        x = self.dropout1(x)
        x = residual + x
        if self.post_ln:
            x = self.self_attn_layer_norm(x)

        # Cross attention
        if encoder_out is not None:
            residual = x
            if not self.post_ln:
                x = self.cross_attn_layer_norm(x)
            x = self.cross_attn(
                query=x,
                key=encoder_out,
                value=encoder_out,
                key_padding_mask=encoder_padding_mask,
                attn_bias=encoder_attn_bias,
            )
            x = self.dropout2(x)
            x = residual + x
            if self.post_ln:
                x = self.cross_attn_layer_norm(x)

        # Feed forward
        residual = x
        if not self.post_ln:
            x = self.final_layer_norm(x)
        x = self.fc1(x)
        x = self.activation_fn(x)
        x = self.dropout4(x)
        x = self.fc2(x)
        x = self.dropout3(x)
        x = residual + x
        if self.post_ln:
            x = self.final_layer_norm(x)
        return x


# =============== Transformer Encoder/Decoder ===============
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
            self.layers = nn.ModuleList(
                [
                    TransformerEncoderLayer(
                        embed_dim=embed_dim,
                        ffn_embed_dim=ffn_embed_dim,
                        attention_heads=attention_heads,
                        dropout=dropout,
                        attention_dropout=attention_dropout,
                        activation_dropout=activation_dropout,
                        activation_fn=activation_fn,
                        post_ln=post_ln,
                    )
                    for _ in range(encoder_layers)
                ]
            )
        else:
            self.layers = nn.ModuleList([shared_attention_layer for _ in range(encoder_layers)])

        # Disable final_head_layer_norm for now to avoid dimension issues
        self.final_head_layer_norm = None
        # if not no_final_head_layer_norm:
        #     self.final_head_layer_norm = nn.LayerNorm(attention_heads)

    def forward(
        self,
        emb: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        bsz, seq_len, _ = emb.size()
        
        x = emb
        x = self.emb_layer_norm(x)
        x = F.dropout(x, p=self.emb_dropout, training=self.training)

        if padding_mask is not None:
            x = x * (1 - padding_mask.unsqueeze(-1).type_as(x))

        for layer in self.layers:
            x = layer(x, attn_bias=attn_mask, padding_mask=padding_mask)

        def fill_attn_mask(attn_mask, padding_mask, fill_val=float("-inf")):
            if attn_mask is not None and padding_mask is not None:
                attn_mask = attn_mask.masked_fill(
                    padding_mask.unsqueeze(1).unsqueeze(-1), fill_val
                )
                attn_mask = attn_mask.masked_fill(
                    padding_mask.unsqueeze(-2).unsqueeze(-2), fill_val
                )
            return attn_mask

        attn_mask = fill_attn_mask(attn_mask, padding_mask)
        
        pair_rep = attn_mask
        if self.final_head_layer_norm is not None and pair_rep is not None:
            # Apply layer norm to the last dimension only
            if pair_rep.dim() == 4:  # [batch, heads, seq, seq]
                pair_rep = self.final_head_layer_norm(pair_rep.transpose(-1, -2)).transpose(-1, -2)
            else:
                pair_rep = self.final_head_layer_norm(pair_rep)

        x.pair_rep = pair_rep
        return x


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
            self.layers = nn.ModuleList(
                [
                    TransformerDecoderLayer(
                        embed_dim=embed_dim,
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
        else:
            self.layers = nn.ModuleList([shared_attention_layer for _ in range(decoder_layers)])

        # Disable final_head_layer_norm for now to avoid dimension issues
        self.final_head_layer_norm = None
        # if not no_final_head_layer_norm:
        #     self.final_head_layer_norm = nn.LayerNorm(attention_heads)

    def forward(
        self,
        emb: torch.Tensor,
        encoder_out:torch.Tensor=None,
        attn_mask: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        encoder_attn_bias: Optional[torch.Tensor] = None,
        encoder_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        bsz, seq_len, _ = emb.size()
        
        x = emb
        x = self.emb_layer_norm(x)
        x = F.dropout(x, p=self.emb_dropout, training=self.training)

        if padding_mask is not None:
            x = x * (1 - padding_mask.unsqueeze(-1).type_as(x))

        for layer in self.layers:
            x = layer(
                x,
                encoder_out=encoder_out,
                attn_bias=attn_mask,
                padding_mask=padding_mask,
                encoder_attn_bias=encoder_attn_bias,
                encoder_padding_mask=encoder_padding_mask,
            )

        def fill_attn_mask(attn_mask, padding_mask, fill_val=float("-inf")):
            if attn_mask is not None and padding_mask is not None:
                attn_mask = attn_mask.masked_fill(
                    padding_mask.unsqueeze(1).unsqueeze(-1), fill_val
                )
                attn_mask = attn_mask.masked_fill(
                    padding_mask.unsqueeze(-2).unsqueeze(-2), fill_val
                )
            return attn_mask

        attn_mask = fill_attn_mask(attn_mask, padding_mask)
        
        pair_rep = attn_mask
        if self.final_head_layer_norm is not None and pair_rep is not None:
            # Apply layer norm to the last dimension only
            if pair_rep.dim() == 4:  # [batch, heads, seq, seq]
                pair_rep = self.final_head_layer_norm(pair_rep.transpose(-1, -2)).transpose(-1, -2)
            else:
                pair_rep = self.final_head_layer_norm(pair_rep)

        x.pair_rep = pair_rep
        return x


# =============== Main Model ===============
class UniMolModel(nn.Module):
    """Unified UniMol Model that can be configured for different training modes"""
    
    @staticmethod
    def add_args(parser):
        """Add model-specific arguments to the parser."""
        parser.add_argument(
            "--model-mode", 
            type=str, 
            default="pretrain_2d3d",
            choices=["pretrain_2d3d", "pretrain_2d_only", "pretrain_3d_only", "finetune"],
            help="Model mode: pretrain_2d3d, pretrain_2d_only, pretrain_3d_only, or finetune"
        )
        parser.add_argument(
            "--encoder-layers", type=int, metavar="L", help="num encoder layers"
        )
        parser.add_argument(
            "--decoder-layers", type=int, metavar="L", help="num decoder layers"  
        )
        parser.add_argument(
            "--encoder-embed-dim",
            type=int,
            metavar="H", 
            help="encoder embedding dimension",
        )
        parser.add_argument(
            "--encoder-ffn-embed-dim",
            type=int,
            metavar="F",
            help="encoder embedding dimension for FFN",
        )
        parser.add_argument(
            "--encoder-attention-heads",
            type=int,
            metavar="A",
            help="num encoder attention heads",
        )
        parser.add_argument(
            "--activation-fn",
            choices=["relu", "gelu", "tanh", "linear"],
            help="activation function to use",
        )
        parser.add_argument(
            "--dropout", type=float, metavar="D", help="dropout probability"
        )
        parser.add_argument(
            "--attention-dropout",
            type=float,
            metavar="D",
            help="dropout probability for attention weights",
        )
        parser.add_argument(
            "--activation-dropout",
            type=float,
            metavar="D",
            help="dropout probability after activation in FFN",
        )
        parser.add_argument(
            "--pooler-dropout",
            type=float,
            metavar="D",
            help="dropout probability in the masked_lm pooler layers",
        )
        parser.add_argument(
            "--max-seq-len", type=int, help="number of positional embeddings to learn"
        )
        parser.add_argument(
            "--post-ln", action="store_true", help="use post layernorm or pre layernorm"
        )
        parser.add_argument(
            "--train-with-3d", action="store_true", help="train with 3d data"
        )
        parser.add_argument(
            "--train-with-2d", action="store_true", help="train with 2d data"
        )

    def __init__(self, args, dictionary):
        super().__init__()
        
        # Store configuration
        self.args = args
        self.model_mode = getattr(args, 'model_mode', 'pretrain_2d3d')
        self.device = getattr(args, 'device', 'cuda')
        
        # Apply base architecture if not set
        if not hasattr(args, 'encoder_layers') or args.encoder_layers is None:
            base_architecture(args)
            
        self.args.dropout = args.dropout
        self.args.encoder_layers = args.encoder_layers
        self.padding_idx = dictionary.pad()
        self.max_len = len(dictionary)

        # Set activation function
        self.activation_fn = self._get_activation_function(args.activation_fn)
        
        # Initialize embeddings and features
        self._init_embeddings(args)
        self._init_encoders_decoders(args)
        self._init_heads(args, dictionary)

    def _init_embeddings(self, args):
        """Initialize embeddings based on model mode"""
        # Atom feature module (used by most modes)
        self.atom_feature = AtomFeature(
            num_heads=args.encoder_attention_heads,
            num_atoms=args.max_atoms,
            num_in_degree=128,
            hidden_dim=args.encoder_embed_dim
        )
        
        # Token embeddings
        if self.model_mode in ["pretrain_2d3d", "finetune"]:
            # Multi-modal models need both 2D and 3D embeddings
            self.embed_tokens_2d = nn.Embedding(
                self.max_len, args.encoder_embed_dim, self.padding_idx
            )
            self.embed_tokens_3d = nn.Embedding(
                self.max_len, args.encoder_embed_dim, self.padding_idx
            )
            init.xavier_uniform_(self.embed_tokens_2d.weight)
            init.xavier_uniform_(self.embed_tokens_3d.weight)
            
            # MLPs for feature projection
            self.mlp_2d = MLP(args.encoder_embed_dim, [args.encoder_embed_dim], args.encoder_embed_dim)
            self.mlp_3d = MLP(args.encoder_embed_dim, [args.encoder_embed_dim], args.encoder_embed_dim)
            
        elif self.model_mode == "pretrain_2d_only":
            # 2D-only model
            self.embed_tokens_2d = nn.Embedding(
                self.max_len, args.encoder_embed_dim, self.padding_idx
            )
            init.xavier_uniform_(self.embed_tokens_2d.weight)
            
        elif self.model_mode == "pretrain_3d_only":
            # 3D-only model  
            self.embed_tokens_3d = nn.Embedding(
                self.max_len, args.encoder_embed_dim, self.padding_idx
            )
            init.xavier_uniform_(self.embed_tokens_3d.weight)

        # Gaussian layer for distance features
        self.gbf = GaussianLayer()
        self.gbf_proj = NonLinearHead(
            args.encoder_embed_dim, args.encoder_attention_heads, args.activation_fn
        )

    def _init_encoders_decoders(self, args):
        """Initialize encoder and decoder networks"""
        # Encoder
        self.encoder = TransformerEncoderWithPair(
            encoder_layers=args.encoder_layers,
            embed_dim=args.encoder_embed_dim,
            ffn_embed_dim=args.encoder_ffn_embed_dim,
            attention_heads=args.encoder_attention_heads,
            emb_dropout=args.dropout,
            dropout=args.dropout,
            attention_dropout=args.attention_dropout,
            activation_dropout=args.activation_dropout,
            max_seq_len=args.max_seq_len,
            activation_fn=args.activation_fn,
            post_ln=args.post_ln,
        )

        # Decoder (only for certain modes)
        if self.model_mode in ["pretrain_2d3d", "finetune"]:
            decoder_layers = getattr(args, 'decoder_layers', args.encoder_layers)
            self.decoder = TransformerDecoderWithPair(
                decoder_layers=decoder_layers,
                embed_dim=args.encoder_embed_dim,
                ffn_embed_dim=args.encoder_ffn_embed_dim,
                attention_heads=args.encoder_attention_heads,
                emb_dropout=args.dropout,
                dropout=args.dropout,
                attention_dropout=args.attention_dropout,
                activation_dropout=args.activation_dropout,
                max_seq_len=args.max_seq_len,
                activation_fn=args.activation_fn,
                post_ln=args.post_ln,
            )

    def _init_heads(self, args, dictionary):
        """Initialize prediction heads"""
        # Token prediction head
        self.lm_head = MaskLMHead(
            embed_dim=args.encoder_embed_dim,
            output_dim=len(dictionary),
            activation_fn=args.activation_fn,
            weight=self.embed_tokens_2d.weight if hasattr(self, 'embed_tokens_2d') 
                   else self.embed_tokens_3d.weight,
        )

        # Distance prediction head
        self.dist_head = DistanceHead(
            heads=args.encoder_attention_heads, activation_fn=args.activation_fn
        )

        # STP (spatial position) head for 2D features
        if self.model_mode in ["pretrain_2d3d", "pretrain_2d_only", "finetune"]:
            self.stp_head = STPHead(
                heads=args.encoder_attention_heads, activation_fn=args.activation_fn
            )

        # Classification heads registry
        self.classification_heads = nn.ModuleDict()

    @classmethod
    def build_model(cls, args, task):
        """Build a new model instance."""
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
        """Forward pass - behavior depends on model_mode"""
        
        if classification_head_name is not None:
            features_only = True

        padding_mask = src_tokens.eq(self.padding_idx)
        if not padding_mask.any():
            padding_mask = None

        # Route to appropriate forward method based on mode
        if self.model_mode == "pretrain_2d_only":
            return self._forward_pretrain_2d_only(
                src_tokens, src_edge_input, src_spatial_pos, src_node_feat, 
                src_in_degree, encoder_masked_tokens, features_only, 
                classification_head_name, padding_mask, **kwargs
            )
        elif self.model_mode == "pretrain_3d_only":
            return self._forward_pretrain_3d_only(
                src_tokens, src_distance, src_coord, src_edge_type,
                encoder_masked_tokens, features_only, classification_head_name,
                padding_mask, **kwargs
            )
        else:
            # Default to 2d3d mode for other cases
            return self._forward_simple(
                src_tokens, src_distance, src_coord, src_edge_type,
                src_edge_input, src_spatial_pos, src_node_feat, src_in_degree,
                encoder_masked_tokens, features_only, classification_head_name,
                padding_mask, **kwargs
            )

    def _forward_simple(self, src_tokens, src_distance, src_coord, src_edge_type,
                       src_edge_input, src_spatial_pos, src_node_feat, src_in_degree,
                       encoder_masked_tokens, features_only, classification_head_name,
                       padding_mask, **kwargs):
        """Simplified forward for testing"""
        
        # Use 3D features if available, otherwise 2D
        if src_distance is not None and hasattr(self, 'embed_tokens_3d'):
            x = self.atom_feature(src_node_feat, src_distance, '3d')
            
            gbf_feature = self.gbf(src_distance, src_edge_type)
            gbf_result = self.gbf_proj(gbf_feature)
            graph_attn_bias = gbf_result.permute(0, 3, 1, 2).contiguous()
            
            encoder_rep = self.encoder(x, graph_attn_bias, padding_mask)
            
        elif src_edge_input is not None and hasattr(self, 'embed_tokens_2d'):
            x = self.atom_feature(src_node_feat, src_edge_input, '2d')
            
            graph_attn_bias = src_edge_input.clone().permute(0, 3, 1, 2).contiguous()
            
            encoder_rep = self.encoder(x, graph_attn_bias, padding_mask)
        else:
            # Fallback: use token embeddings directly
            if hasattr(self, 'embed_tokens_3d'):
                x = self.embed_tokens_3d(src_tokens)
            else:
                x = self.embed_tokens_2d(src_tokens)
            encoder_rep = self.encoder(x, None, padding_mask)

        if features_only:
            if classification_head_name is not None and classification_head_name in self.classification_heads:
                return self.classification_heads[classification_head_name](encoder_rep)
            return encoder_rep

        # Prediction heads
        logits = self.lm_head(encoder_rep, encoder_masked_tokens)
        
        result = {"logits": logits, "encoder_rep": encoder_rep}
        
        if hasattr(encoder_rep, 'pair_rep') and encoder_rep.pair_rep is not None:
            if src_distance is not None:
                result["dist_logits"] = self.dist_head(encoder_rep.pair_rep)
            if src_spatial_pos is not None and hasattr(self, 'stp_head'):
                result["stp_logits"] = self.stp_head(encoder_rep.pair_rep)

        return result

    def _forward_pretrain_2d_only(self, src_tokens, src_edge_input, src_spatial_pos, 
                                 src_node_feat, src_in_degree, encoder_masked_tokens, 
                                 features_only, classification_head_name, padding_mask, **kwargs):
        """Forward for 2D-only pretraining"""
        
        x = self.atom_feature(src_node_feat, src_edge_input, '2d')
        graph_attn_bias = src_edge_input.clone().permute(0, 3, 1, 2).contiguous()
        encoder_rep = self.encoder(x, graph_attn_bias, padding_mask)

        if features_only:
            if classification_head_name is not None and classification_head_name in self.classification_heads:
                return self.classification_heads[classification_head_name](encoder_rep)
            return encoder_rep

        logits = self.lm_head(encoder_rep, encoder_masked_tokens)
        result = {"logits": logits, "encoder_rep": encoder_rep}
        
        if hasattr(encoder_rep, 'pair_rep') and encoder_rep.pair_rep is not None:
            result["stp_logits"] = self.stp_head(encoder_rep.pair_rep)

        return result

    def _forward_pretrain_3d_only(self, src_tokens, src_distance, src_coord, src_edge_type,
                                 encoder_masked_tokens, features_only, classification_head_name,
                                 padding_mask, **kwargs):
        """Forward for 3D-only pretraining"""
        
        x = self.atom_feature(src_tokens, src_distance, '3d')
        
        gbf_feature = self.gbf(src_distance, src_edge_type)
        gbf_result = self.gbf_proj(gbf_feature)
        graph_attn_bias = gbf_result.permute(0, 3, 1, 2).contiguous()
        
        encoder_rep = self.encoder(x, graph_attn_bias, padding_mask)

        if features_only:
            if classification_head_name is not None and classification_head_name in self.classification_heads:
                return self.classification_heads[classification_head_name](encoder_rep)
            return encoder_rep

        logits = self.lm_head(encoder_rep, encoder_masked_tokens)
        result = {"logits": logits, "encoder_rep": encoder_rep}
        
        if hasattr(encoder_rep, 'pair_rep') and encoder_rep.pair_rep is not None:
            result["dist_logits"] = self.dist_head(encoder_rep.pair_rep)

        return result

    def register_classification_head(
        self, name, num_classes=None, inner_dim=None, **kwargs
    ):
        """Register a classification head."""
        if name in self.classification_heads:
            prev_num_classes = self.classification_heads[name].out_proj.out_features
            prev_inner_dim = self.classification_heads[name].dense.out_features
            if num_classes != prev_num_classes or inner_dim != prev_inner_dim:
                print(
                    f"Re-registering head {name} with num_classes={num_classes} "
                    f"(prev: {prev_num_classes}) and inner_dim={inner_dim} "
                    f"(prev: {prev_inner_dim})"
                )

        self.classification_heads[name] = ClassificationHead(
            input_dim=self.args.encoder_embed_dim,
            inner_dim=inner_dim or self.args.encoder_embed_dim,
            num_classes=num_classes,
            activation_fn=self.args.activation_fn,
            pooler_dropout=self.args.pooler_dropout,
        )

    def set_num_updates(self, num_updates):
        """State tracker."""
        self._num_updates = num_updates

    def get_num_updates(self):
        return getattr(self, "_num_updates", 0)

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
            return F.gelu  # default


# =============== Support Classes ===============
class MLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size, activation=nn.ReLU()):
        super().__init__()
        
        layers = []
        prev_size = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(activation)
            prev_size = hidden_size
        layers.append(nn.Linear(prev_size, output_size))
        
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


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
        else:
            return F.gelu

    def forward(self, features, masked_tokens=None, **kwargs):
        # Only project the masked tokens while training,
        # saves both memory and computation
        if masked_tokens is not None:
            features = features[masked_tokens, :]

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
        else:
            return F.gelu

    def forward(self, features, **kwargs):
        x = features[:, 0, :]  # take <s> token (equiv. to [CLS])
        x = self.dropout(x)
        x = self.dense(x)
        x = self.activation_fn(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


class NonLinearHead(nn.Module):
    """Head for simple regression tasks."""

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
        else:
            return F.gelu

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
        else:
            return F.gelu

    def forward(self, x):
        bsz, seq_len, seq_len, _ = x.size()
        # x[CLS] is always 0
        x = x[:, 1:, 1:]
        x = self.dense(x)
        x = self.activation_fn(x)
        x = self.layer_norm(x)
        x = self.out_proj(x).view(bsz, seq_len - 1, seq_len - 1)
        x = (x + x.transpose(-1, -2)) * 0.5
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
        else:
            return F.gelu

    def forward(self, x):
        bsz, seq_len, seq_len, _ = x.size()
        # x[CLS] is always 0
        x = x[:, 1:, 1:]
        x = self.dense(x)
        x = self.activation_fn(x)
        x = self.layer_norm(x)
        x = self.out_proj(x).view(bsz, seq_len - 1, seq_len - 1)
        return x


class AtomFeature(nn.Module):
    """Compute atom features for each atom in the molecule."""

    def __init__(self, num_heads, num_atoms, num_in_degree, hidden_dim):
        super(AtomFeature, self).__init__()
        self.num_heads = num_heads
        self.num_atoms = num_atoms
        
        # node feature
        self.atom_encoder = nn.Embedding(num_atoms, hidden_dim, padding_idx=0)
        self.in_degree_encoder = nn.Embedding(num_in_degree, hidden_dim, padding_idx=0)
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

    def forward(self, src_node_feat, src_xd_feat, modality):
        
        if modality == '2d':
            # 2D: src_node_feat is node features, src_xd_feat is edge features
            if src_node_feat is not None and src_node_feat.dim() > 2:
                node_feature = src_node_feat[:, :, 0]  # atom type
                in_degree = src_node_feat[:, :, 1]     # degree
                
                node_feature = self.atom_encoder(node_feature)  # Don't sum over embedding dim
                in_degree_feature = self.in_degree_encoder(in_degree)  # Don't sum over embedding dim
                node_feature = node_feature + in_degree_feature
            else:
                # Fallback: create zero features
                bsz = src_xd_feat.size(0)
                seq_len = src_xd_feat.size(1)
                node_feature = torch.zeros(bsz, seq_len, self.hidden_dim, 
                                         device=src_xd_feat.device)
            
        elif modality == '3d':
            # 3D: src_node_feat contains node features, src_xd_feat is distance matrix
            if src_node_feat is not None and src_node_feat.dim() > 2:
                node_feature = src_node_feat[:, :, 0]  # atom type
                node_feature = self.atom_encoder(node_feature)  # Don't sum over embedding dim
            elif src_node_feat is not None and src_node_feat.dim() == 2:
                # For 3d-only mode, src_node_feat might be tokens directly
                node_feature = self.atom_encoder(src_node_feat)  # Don't sum over embedding dim
            else:
                # Fallback: use zero features
                bsz = src_xd_feat.size(0)
                seq_len = src_xd_feat.size(1)
                node_feature = torch.zeros(bsz, seq_len, self.hidden_dim, 
                                         device=src_xd_feat.device)
        else:
            raise ValueError(f"Unknown modality: {modality}")
            
        return node_feature


@torch.jit.script
def gaussian(x, mean, std):
    pi = 3.14159
    a = (2 * pi) ** 0.5
    return torch.exp(-0.5 * (((x - mean) / std) ** 2)) / (a * std)


class GaussianLayer(nn.Module):
    def __init__(self, K=128, edge_types=1024):
        super().__init__()
        self.K = K
        self.means = nn.Embedding(1, K)
        self.stds = nn.Embedding(1, K)
        self.mul = nn.Embedding(edge_types, 1)
        self.bias = nn.Embedding(edge_types, 1)
        nn.init.uniform_(self.means.weight, 0, 3)
        nn.init.uniform_(self.stds.weight, 0, 3)
        nn.init.constant_(self.mul.weight, 1)
        nn.init.constant_(self.bias.weight, 0)

    def forward(self, x, edge_type):
        mul = self.mul(edge_type).type_as(x)
        bias = self.bias(edge_type).type_as(x)
        x = mul * x.unsqueeze(-1) + bias
        x = x.expand(-1, -1, -1, self.K)
        mean = self.means.weight.float().view(-1)
        std = self.stds.weight.float().view(-1).abs() + 1e-5
        return gaussian(x.float(), mean, std).type_as(self.means.weight)


def base_architecture(args):
    """Set default values for model arguments"""
    args.encoder_layers = getattr(args, "encoder_layers", 6)
    args.decoder_layers = getattr(args, "decoder_layers", 6)
    args.encoder_embed_dim = getattr(args, "encoder_embed_dim", 512)
    args.encoder_ffn_embed_dim = getattr(args, "encoder_ffn_embed_dim", 2048)
    args.encoder_attention_heads = getattr(args, "encoder_attention_heads", 8)
    args.dropout = getattr(args, "dropout", 0.1)
    args.attention_dropout = getattr(args, "attention_dropout", 0.1)
    args.activation_dropout = getattr(args, "activation_dropout", 0.0)
    args.pooler_dropout = getattr(args, "pooler_dropout", 0.0)
    args.max_seq_len = getattr(args, "max_seq_len", 512)
    args.activation_fn = getattr(args, "activation_fn", "gelu")
    args.post_ln = getattr(args, "post_ln", False)
    args.train_with_3d = getattr(args, "train_with_3d", True)
    args.train_with_2d = getattr(args, "train_with_2d", True)
    args.max_atoms = getattr(args, "max_atoms", 256)


# Helper function for external usage
def create_model(args, dictionary, model_mode=None):
    """Create model instance with specified mode."""
    if model_mode is not None:
        args.model_mode = model_mode
    elif not hasattr(args, 'model_mode'):
        args.model_mode = "pretrain_2d3d"  # default
    
    return UniMolModel(args, dictionary)


# Unicore integration (if available)
if UNICORE_AVAILABLE:
    @register_model("unimol") 
    class UniMolModelUnicore(UniMolModel, BaseUnicoreModel):
        """Unicore-compatible version for pretraining modes"""
        
        def __init__(self, args, dictionary):
            BaseUnicoreModel.__init__(self)  # Initialize BaseUnicoreModel
            UniMolModel.__init__(self, args, dictionary)  # Initialize our model

    @register_model_architecture("unimol", "unimol")
    def unimol_architecture(args):
        base_architecture(args)

    @register_model_architecture("unimol", "unimol_base") 
    def unimol_base_architecture(args):
        base_architecture(args)