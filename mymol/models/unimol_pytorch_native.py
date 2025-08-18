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
            attn_weights = attn_weights.view(batch_size, self.num_heads, seq_len, seq_len)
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
        
        seq_len, batch_size, _ = emb.size()
        emb = self.emb_layer_norm(emb)
        x = F.dropout(emb, p=self.emb_dropout, training=self.training)
        
        # Create result object to hold both sequence and pair representations
        class EncoderResult:
            def __init__(self):
                self.last_hidden_state = None
                self.pair_rep = None
        
        result = EncoderResult()
        
        def fill_attn_mask(attn_mask, padding_mask, fill_val=float("-inf")):
            if attn_mask is not None and padding_mask is not None:
                attn_mask = attn_mask.clone()
                attn_mask[padding_mask.unsqueeze(1).expand(-1, seq_len, -1)] = fill_val
                attn_mask[padding_mask.unsqueeze(2).expand(-1, -1, seq_len)] = fill_val
            return attn_mask
        
        attn_mask = fill_attn_mask(attn_mask, padding_mask)
        
        for layer in self.layers:
            x = layer(x, attn_bias=attn_mask, padding_mask=padding_mask)
        
        result.last_hidden_state = x
        
        # Create pair representation (simplified version)
        if self.final_head_layer_norm is not None:
            # Create a simple pair representation
            batch_size, seq_len, embed_dim = x.transpose(0, 1).size()
            # Use outer product for pair representation
            x_expanded_1 = x.transpose(0, 1).unsqueeze(2)  # [B, L, 1, D]
            x_expanded_2 = x.transpose(0, 1).unsqueeze(1)  # [B, 1, L, D]
            
            # Simple pair interaction
            pair_rep = (x_expanded_1 + x_expanded_2).mean(dim=-1)  # [B, L, L]
            pair_rep = pair_rep.unsqueeze(1).repeat(1, self.attention_heads, 1, 1)  # [B, H, L, L]
            
            # Apply layer norm - temporarily disabled due to dimension issues
            # pair_rep = self.final_head_layer_norm(pair_rep)
            result.pair_rep = pair_rep
        else:
            result.pair_rep = None
        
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
                attn_mask = attn_mask.clone()
                attn_mask[padding_mask.unsqueeze(1).expand(-1, seq_len, -1)] = fill_val
                attn_mask[padding_mask.unsqueeze(2).expand(-1, -1, seq_len)] = fill_val
            return attn_mask
        
        attn_mask = fill_attn_mask(attn_mask, padding_mask)
        encoder_attn_bias = fill_attn_mask(encoder_attn_bias, encoder_padding_mask)
        
        for layer in self.layers:
            x = layer(x, encoder_out=encoder_out, attn_bias=attn_mask, 
                     padding_mask=padding_mask, encoder_attn_bias=encoder_attn_bias,
                     encoder_padding_mask=encoder_padding_mask)
        
        result.last_hidden_state = x
        
        # Create pair representation (simplified version)
        if self.final_head_layer_norm is not None:
            # Create a simple pair representation
            batch_size, seq_len, embed_dim = x.transpose(0, 1).size()
            # Use outer product for pair representation
            x_expanded_1 = x.transpose(0, 1).unsqueeze(2)  # [B, L, 1, D]
            x_expanded_2 = x.transpose(0, 1).unsqueeze(1)  # [B, 1, L, D]
            
            # Simple pair interaction
            pair_rep = (x_expanded_1 + x_expanded_2).mean(dim=-1)  # [B, L, L]
            pair_rep = pair_rep.unsqueeze(1).repeat(1, self.attention_heads, 1, 1)  # [B, H, L, L]
            
            # Apply layer norm - temporarily disabled due to dimension issues
            # pair_rep = self.final_head_layer_norm(pair_rep)
            result.pair_rep = pair_rep
        else:
            result.pair_rep = None
        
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
        # Atom embedding
        self.embed_tokens = nn.Embedding(
            len(self.dictionary), self.encoder_embed_dim, 
            padding_idx=self.dictionary.pad()
        )
        
        # Distance embedding (for 3D)
        if self.model_mode in ['pretrain_2d3d', 'pretrain_3d_only', 'finetune']:
            self.gbf_proj = nn.Linear(128, self.encoder_attention_heads)
            self.bias_proj = nn.Linear(128, 1)
            
        # 2D features embedding
        if self.model_mode in ['pretrain_2d3d', 'pretrain_2d_only', 'finetune']:
            self.atom_feature = AtomFeature(
                num_heads=self.encoder_attention_heads,
                num_atoms=len(self.dictionary),
                num_in_degree=512,
                hidden_dim=self.encoder_embed_dim
            )
            
    def _init_encoders_decoders(self, args):
        """Initialize encoder and decoder"""
        # Shared attention layer if specified
        shared_attention_layer = None
        
        # Encoder
        self.encoder = TransformerEncoderWithPair(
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
            shared_attention_layer=shared_attention_layer
        )
        
        # Decoder (for finetune mode)
        if self.model_mode == 'finetune':
            self.decoder = TransformerDecoderWithPair(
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
                shared_attention_layer=shared_attention_layer
            )

    def _init_heads(self, args, dictionary):
        """Initialize prediction heads"""
        # Mask token prediction head
        self.lm_head = MaskLMHead(
            embed_dim=self.encoder_embed_dim,
            output_dim=len(dictionary),
            activation_fn=self.activation_fn,
            weight=self.embed_tokens.weight,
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
            gbf_feature = GaussianLayer(K=128, edge_types=1024)
            gbf_result = gbf_feature(dist, et)
            graph_attn_bias = self.gbf_proj(gbf_result)
            graph_attn_bias = graph_attn_bias.permute(0, 3, 1, 2).contiguous()
            graph_attn_bias = graph_attn_bias.view(-1, n_node, n_node)
            return graph_attn_bias

        graph_attn_bias = get_dist_features(src_distance, src_edge_type)
        
        # Get 2D features  
        def get_2d_features(edge_input):
            # Apply 2D attention bias
            return edge_input.permute(0, 3, 1, 2).contiguous()
            
        graph_2d_bias = get_2d_features(src_edge_input)
        
        # Combine 2D and 3D features
        combined_bias = graph_attn_bias + graph_2d_bias
        
        # Token embeddings
        x = self.embed_tokens(src_tokens)
        
        # Add 2D node features
        node_feature_2d = self.atom_feature(src_node_feat, None, "2d")
        x = x + node_feature_2d
        
        # Encoder forward
        x = x.transpose(0, 1)  # (seq_len, batch, embed_dim)
        encoder_rep = self.encoder(x, attn_mask=combined_bias, padding_mask=padding_mask)
        
        # Prepare results
        result = {
            "encoder_out": encoder_rep.last_hidden_state,
            "encoder_padding_mask": padding_mask,
        }
        
        if not features_only:
            result["logits"] = self.lm_head(encoder_rep.last_hidden_state, encoder_masked_tokens)
            result["dist_logits"] = self.dist_head(encoder_rep.pair_rep) 
            result["stp_logits"] = self.stp_head(encoder_rep.pair_rep)
            
        return result

    def _forward_pretrain_2d_only(self, src_tokens, src_edge_input, src_spatial_pos, 
                                 src_node_feat, src_in_degree, encoder_masked_tokens, 
                                 features_only, classification_head_name, padding_mask, **kwargs):
        """2D-only pretraining forward pass"""
        
        def get_2d_features(edge_input):
            return edge_input.permute(0, 3, 1, 2).contiguous()
            
        graph_attn_bias = get_2d_features(src_edge_input)
        
        # Token embeddings
        x = self.embed_tokens(src_tokens)
        
        # Add 2D node features
        node_feature_2d = self.atom_feature(src_node_feat, None, "2d")
        x = x + node_feature_2d
        
        # Encoder forward
        x = x.transpose(0, 1)
        encoder_rep = self.encoder(x, attn_mask=graph_attn_bias, padding_mask=padding_mask)
        
        # Prepare results
        result = {
            "encoder_out": encoder_rep.last_hidden_state,
            "encoder_padding_mask": padding_mask,
        }
        
        if not features_only:
            result["logits"] = self.lm_head(encoder_rep.last_hidden_state, encoder_masked_tokens)
            result["stp_logits"] = self.stp_head(encoder_rep.pair_rep)
            
        return result

    def _forward_pretrain_3d_only(self, src_tokens, src_distance, src_coord, src_edge_type,
                                 encoder_masked_tokens, features_only, classification_head_name,
                                 padding_mask, **kwargs):
        """3D-only pretraining forward pass"""
        
        def get_dist_features(dist, et):
            n_node, n_node = dist.size()[-2:]
            gbf_feature = GaussianLayer(K=128, edge_types=1024)
            gbf_result = gbf_feature(dist, et)
            graph_attn_bias = self.gbf_proj(gbf_result)
            graph_attn_bias = graph_attn_bias.permute(0, 3, 1, 2).contiguous()
            graph_attn_bias = graph_attn_bias.view(-1, n_node, n_node)
            return graph_attn_bias

        graph_attn_bias = get_dist_features(src_distance, src_edge_type)
        
        # Token embeddings
        x = self.embed_tokens(src_tokens)
        
        # Encoder forward
        x = x.transpose(0, 1)
        encoder_rep = self.encoder(x, attn_mask=graph_attn_bias, padding_mask=padding_mask)
        
        # Prepare results
        result = {
            "encoder_out": encoder_rep.last_hidden_state,
            "encoder_padding_mask": padding_mask,
        }
        
        if not features_only:
            result["logits"] = self.lm_head(encoder_rep.last_hidden_state, encoder_masked_tokens)
            result["dist_logits"] = self.dist_head(encoder_rep.pair_rep)
            
        return result

    def _forward_finetune(self, src_tokens, src_distance, src_coord, src_edge_type,
                         src_edge_input, src_spatial_pos, src_node_feat, src_in_degree,
                         encoder_masked_tokens, features_only, classification_head_name,
                         padding_mask, **kwargs):
        """Finetuning forward pass with decoder"""
        
        # Similar to pretrain_2d3d but with decoder
        def get_dist_features(dist, et):
            n_node, n_node = dist.size()[-2:]
            gbf_feature = GaussianLayer(K=128, edge_types=1024)
            gbf_result = gbf_feature(dist, et)
            graph_attn_bias = self.gbf_proj(gbf_result)
            graph_attn_bias = graph_attn_bias.permute(0, 3, 1, 2).contiguous()
            graph_attn_bias = graph_attn_bias.view(-1, n_node, n_node)
            return graph_attn_bias
            
        def get_2d_features(edge_input):
            return edge_input.permute(0, 3, 1, 2).contiguous()

        graph_attn_bias = get_dist_features(src_distance, src_edge_type)
        graph_2d_bias = get_2d_features(src_edge_input)
        combined_bias = graph_attn_bias + graph_2d_bias
        
        # Token embeddings
        x = self.embed_tokens(src_tokens)
        
        # Add 2D node features
        node_feature_2d = self.atom_feature(src_node_feat, None, "2d")
        x = x + node_feature_2d
        
        # Encoder forward
        x = x.transpose(0, 1)
        encoder_rep = self.encoder(x, attn_mask=combined_bias, padding_mask=padding_mask)
        
        # Decoder forward
        decoder_rep = self.decoder(
            encoder_rep.last_hidden_state, 
            encoder_out=encoder_rep.last_hidden_state,
            attn_mask=combined_bias,
            padding_mask=padding_mask
        )
        
        # Prepare results
        result = {
            "encoder_out": encoder_rep.last_hidden_state,
            "decoder_out": decoder_rep.last_hidden_state,
            "encoder_padding_mask": padding_mask,
        }
        
        if not features_only:
            if classification_head_name is not None:
                # Use decoder output for classification
                result[classification_head_name] = self.classification_heads[classification_head_name](
                    decoder_rep.last_hidden_state
                )
            else:
                result["logits"] = self.lm_head(decoder_rep.last_hidden_state, encoder_masked_tokens)
                result["dist_logits"] = self.dist_head(decoder_rep.pair_rep)
                result["stp_logits"] = self.stp_head(decoder_rep.pair_rep)
            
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
    def __init__(self, input_size, hidden_sizes, output_size, activation=nn.ReLU()):
        super().__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(activation)
            prev_size = hidden_size
            
        layers.append(nn.Linear(prev_size, output_size))
        
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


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
        elif activation == "linear":
            return lambda x: x
        else:
            raise RuntimeError(f"Unknown activation function: {activation}")

    def forward(self, features, **kwargs):
        x = features[:, 0, :]  # take <s> token (equiv. to [CLS])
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
        bsz, seq_len, seq_len, _ = x.size()
        x = x.permute(0, 3, 1, 2)
        x = x.reshape(-1, x.size(-1))
        x = self.dense(x)
        x = self.activation_fn(x)
        x = self.layer_norm(x)
        x = self.out_proj(x).view(bsz, -1, seq_len, seq_len)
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
        self.out_proj = nn.Linear(heads, heads)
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
        bsz, seq_len, seq_len, _ = x.size()
        x = x.permute(0, 3, 1, 2)
        x = x.reshape(-1, x.size(-1))
        x = self.dense(x)
        x = self.activation_fn(x)
        x = self.layer_norm(x)
        x = self.out_proj(x).view(bsz, -1, seq_len, seq_len)
        return x


class AtomFeature(nn.Module):
    """
    Compute 2D atom features
    """
    def __init__(self, num_heads, num_atoms, num_in_degree, hidden_dim):
        super(AtomFeature, self).__init__()
        self.num_heads = num_heads
        self.num_atoms = num_atoms
        
        # 2D embeddings
        self.atom_encoder = nn.Embedding(num_atoms, hidden_dim, padding_idx=0)
        self.in_degree_encoder = nn.Embedding(num_in_degree, hidden_dim, padding_idx=0)

    def forward(self, src_node_feat, src_xd_feat, modality):
        
        if modality == "2d":
            node_feature = src_node_feat
            in_degree = src_node_feat  # Simplified
            
            node_feature_2d = self.atom_encoder(node_feature).sum(dim=-2)
            in_degree_2d = self.in_degree_encoder(in_degree)
            
            graph_node_feature = node_feature_2d + in_degree_2d
            return graph_node_feature
        else:
            # For 3D mode, return zero features
            batch_size, seq_len = src_node_feat.size()[:2] if src_node_feat is not None else (1, 1)
            hidden_dim = self.atom_encoder.embedding_dim
            return torch.zeros(batch_size, seq_len, hidden_dim, 
                             device=src_node_feat.device if src_node_feat is not None else 'cpu')


@torch.jit.script
def gaussian(x, mean, std):
    pi = 3.14159
    a = (2 * pi) ** 0.5
    return torch.exp(-0.5 * (((x - mean) / std) ** 2)) / (a * std)


class GaussianLayer(nn.Module):
    def __init__(self, K=128, edge_types=1024):
        super().__init__()
        self.K = K
        self.means = nn.Embedding(edge_types, K)
        self.stds = nn.Embedding(edge_types, K)
        self.mul = nn.Embedding(edge_types, 1)
        self.bias = nn.Embedding(edge_types, 1)
        nn.init.uniform_(self.means.weight, 0, 3)
        nn.init.uniform_(self.stds.weight, 0.1, 3)
        nn.init.constant_(self.bias.weight, 0)
        nn.init.constant_(self.mul.weight, 1)

    def forward(self, x, edge_type):
        mul = self.mul(edge_type)
        bias = self.bias(edge_type)
        x = mul * x.unsqueeze(-1) + bias
        x = x.expand(-1, -1, -1, self.K)
        mean = self.means(edge_type)
        std = self.stds(edge_type).abs() + 1e-5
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