"""
Unified UniMol Model
This file combines all UniMol model variants into a single configurable model.
Controlled by model_mode parameter:
- "pretrain_2d3d": Multi-modal pretraining (unimol.py) 
- "pretrain_2d_only": 2D-only pretraining (unimol_pretrain_2donly.py)
- "pretrain_3d_only": 3D-only pretraining (unimol_pretrain_3donly.py)  
- "finetune": Finetuning with decoder (unimol_finetune_decoder_tf.py)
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

try:
    from .transformer_encoder_with_pair import TransformerEncoderWithPair
    from .transformer_decoder_with_pair import TransformerDecoderWithPair
except ImportError:
    # Fallback to absolute imports
    from mymol.models.transformer_encoder_with_pair import TransformerEncoderWithPair
    from mymol.models.transformer_decoder_with_pair import TransformerDecoderWithPair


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
            "--masked-token-loss",
            type=float,
            metavar="D",
            help="mask loss ratio",
        )
        parser.add_argument(
            "--masked-coord-loss",
            type=float,
            metavar="D", 
            help="masked coord loss ratio",
        )
        parser.add_argument(
            "--masked-dist-loss",
            type=float,
            metavar="D",
            help="masked dist loss ratio",
        )
        parser.add_argument(
            "--x-norm-loss",
            type=float,
            metavar="D",
            help="x norm loss ratio",
        )
        parser.add_argument(
            "--delta-pair-repr-norm-loss",
            type=float,
            metavar="D",
            help="delta encoder pair repr norm loss ratio",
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
        if self.model_mode == "pretrain_2d3d":
            return self._forward_pretrain_2d3d(
                src_tokens, src_distance, src_coord, src_edge_type,
                src_edge_input, src_spatial_pos, src_node_feat, src_in_degree,
                encoder_masked_tokens, features_only, classification_head_name,
                padding_mask, **kwargs
            )
        elif self.model_mode == "pretrain_2d_only":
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
        elif self.model_mode == "finetune":
            return self._forward_finetune(
                src_tokens, src_distance, src_coord, src_edge_type,
                src_edge_input, src_spatial_pos, src_node_feat, src_in_degree,
                encoder_masked_tokens, features_only, classification_head_name,
                padding_mask, **kwargs
            )

    def _forward_pretrain_2d3d(self, src_tokens, src_distance, src_coord, src_edge_type,
                              src_edge_input, src_spatial_pos, src_node_feat, src_in_degree,
                              encoder_masked_tokens, features_only, classification_head_name,
                              padding_mask, **kwargs):
        """Forward for multi-modal pretraining"""
        
        # Prepare embeddings
        x_3d_hat = self.embed_tokens_3d(src_tokens)
        x_3d_hat = self.mlp_3d(x_3d_hat)
        
        x_2d_hat = self.embed_tokens_2d(src_tokens)
        x_2d_hat = self.mlp_2d(x_2d_hat)

        # Process 3D features if available
        if self.args.train_with_3d and src_distance is not None:
            x_3d = self.atom_feature(src_node_feat, src_distance, '3d')
            
            def get_dist_features(dist, et):
                gbf_feature = self.gbf(dist, et)
                gbf_result = self.gbf_proj(gbf_feature)
                graph_attn_bias = gbf_result.permute(0, 3, 1, 2).contiguous()
                return graph_attn_bias

            graph_attn_bias_3d = get_dist_features(src_distance, src_edge_type)
            
            # Encoder forward
            encoder_rep_3d = self.encoder(
                emb=x_3d,
                attn_mask=graph_attn_bias_3d,
                padding_mask=padding_mask,
            )

            # Decoder forward
            x_hat_3d = self.decoder(
                emb=x_3d_hat,
                encoder_out=encoder_rep_3d,
                encoder_attn_bias=graph_attn_bias_3d,
                encoder_padding_mask=padding_mask,
                padding_mask=padding_mask,
            )
        else:
            x_hat_3d = x_3d_hat
            encoder_rep_3d = None

        # Process 2D features if available  
        if self.args.train_with_2d and src_edge_input is not None:
            x_2d = self.atom_feature(src_node_feat, src_edge_input, '2d')
            
            def get_2d_features(edge_input):
                graph_attn_bias = edge_input.clone()
                graph_attn_bias = graph_attn_bias.permute(0, 3, 1, 2).contiguous()
                return graph_attn_bias

            graph_attn_bias_2d = get_2d_features(src_edge_input)
            
            # Encoder forward
            encoder_rep_2d = self.encoder(
                emb=x_2d,
                attn_mask=graph_attn_bias_2d,
                padding_mask=padding_mask,
            )

            # Decoder forward
            x_hat_2d = self.decoder(
                emb=x_2d_hat,
                encoder_out=encoder_rep_2d,
                encoder_attn_bias=graph_attn_bias_2d,
                encoder_padding_mask=padding_mask,
                padding_mask=padding_mask,
            )
        else:
            x_hat_2d = x_2d_hat
            encoder_rep_2d = None

        if features_only:
            return x_hat_3d, x_hat_2d

        # Prediction heads
        logits = self.lm_head(x_hat_3d, encoder_masked_tokens)
        
        result = {
            "logits": logits,
            "encoder_rep_3d": encoder_rep_3d,
            "encoder_rep_2d": encoder_rep_2d,
        }

        if src_distance is not None:
            result["dist_logits"] = self.dist_head(encoder_rep_3d)
        if src_spatial_pos is not None:
            result["stp_logits"] = self.stp_head(encoder_rep_2d)

        return result

    def _forward_pretrain_2d_only(self, src_tokens, src_edge_input, src_spatial_pos, 
                                 src_node_feat, src_in_degree, encoder_masked_tokens, 
                                 features_only, classification_head_name, padding_mask, **kwargs):
        """Forward for 2D-only pretraining"""
        
        # 2D embeddings and features
        x_2d = self.atom_feature(src_node_feat, src_edge_input, '2d')
        
        def get_2d_features(edge_input):
            graph_attn_bias = edge_input.clone()
            graph_attn_bias = graph_attn_bias.permute(0, 3, 1, 2).contiguous()
            return graph_attn_bias

        graph_attn_bias = get_2d_features(src_edge_input)
        
        # Encoder forward
        encoder_rep = self.encoder(
            emb=x_2d,
            attn_mask=graph_attn_bias,
            padding_mask=padding_mask,
        )

        if features_only:
            if classification_head_name is not None:
                return self.classification_heads[classification_head_name](encoder_rep)
            return encoder_rep

        # Prediction heads
        logits = self.lm_head(encoder_rep, encoder_masked_tokens)
        stp_logits = self.stp_head(encoder_rep)

        return {
            "logits": logits,
            "stp_logits": stp_logits,
            "encoder_rep": encoder_rep,
        }

    def _forward_pretrain_3d_only(self, src_tokens, src_distance, src_coord, src_edge_type,
                                 encoder_masked_tokens, features_only, classification_head_name,
                                 padding_mask, **kwargs):
        """Forward for 3D-only pretraining"""
        
        # 3D embeddings and features
        x_3d = self.atom_feature(src_tokens, src_distance, '3d')  # Note: different from 2d3d version
        
        def get_dist_features(dist, et):
            gbf_feature = self.gbf(dist, et)
            gbf_result = self.gbf_proj(gbf_feature)
            graph_attn_bias = gbf_result.permute(0, 3, 1, 2).contiguous()
            return graph_attn_bias

        graph_attn_bias = get_dist_features(src_distance, src_edge_type)
        
        # Encoder forward
        encoder_rep = self.encoder(
            emb=x_3d,
            attn_mask=graph_attn_bias,
            padding_mask=padding_mask,
        )

        if features_only:
            if classification_head_name is not None:
                return self.classification_heads[classification_head_name](encoder_rep)
            return encoder_rep

        # Prediction heads
        logits = self.lm_head(encoder_rep, encoder_masked_tokens)
        dist_logits = self.dist_head(encoder_rep)

        return {
            "logits": logits,
            "dist_logits": dist_logits,
            "encoder_rep": encoder_rep,
        }

    def _forward_finetune(self, src_tokens, src_distance, src_coord, src_edge_type,
                         src_edge_input, src_spatial_pos, src_node_feat, src_in_degree,
                         encoder_masked_tokens, features_only, classification_head_name,
                         padding_mask, **kwargs):
        """Forward for finetuning with decoder transformer"""
        
        # Similar to pretrain_2d3d but optimized for finetuning
        x_3d_hat = self.embed_tokens_3d(src_tokens)
        x_3d_hat = self.mlp_3d(x_3d_hat)
        
        x_2d_hat = self.embed_tokens_2d(src_tokens)
        x_2d_hat = self.mlp_2d(x_2d_hat)

        # Use available modalities
        if src_distance is not None:
            x_3d = self.atom_feature(src_node_feat, src_distance, '3d')
            
            def get_dist_features(dist, et):
                gbf_feature = self.gbf(dist, et)
                gbf_result = self.gbf_proj(gbf_feature)
                return gbf_result.permute(0, 3, 1, 2).contiguous()

            graph_attn_bias_3d = get_dist_features(src_distance, src_edge_type)
            encoder_rep_3d = self.encoder(x_3d, graph_attn_bias_3d, padding_mask)
        else:
            encoder_rep_3d = None

        if src_edge_input is not None:
            x_2d = self.atom_feature(src_node_feat, src_edge_input, '2d')
            
            def get_2d_features(edge_input):
                return edge_input.clone().permute(0, 3, 1, 2).contiguous()

            graph_attn_bias_2d = get_2d_features(src_edge_input)
            encoder_rep_2d = self.encoder(x_2d, graph_attn_bias_2d, padding_mask)
        else:
            encoder_rep_2d = None

        # Use decoder with best available encoder representation
        encoder_rep = encoder_rep_3d if encoder_rep_3d is not None else encoder_rep_2d
        graph_attn_bias = (graph_attn_bias_3d if src_distance is not None 
                          else graph_attn_bias_2d if src_edge_input is not None else None)
        
        if encoder_rep is not None:
            decoder_out = self.decoder(
                emb=x_3d_hat,  # Default to 3d_hat 
                encoder_out=encoder_rep,
                encoder_attn_bias=graph_attn_bias,
                encoder_padding_mask=padding_mask,
                padding_mask=padding_mask,
            )
        else:
            decoder_out = x_3d_hat

        if features_only:
            if classification_head_name is not None:
                return self.classification_heads[classification_head_name](decoder_out)
            return decoder_out

        return decoder_out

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


# Support classes - simplified versions combining all variants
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
        self.activation_fn = activation_fn
        self.layer_norm = nn.LayerNorm(embed_dim)

        if weight is None:
            weight = nn.Linear(embed_dim, output_dim, bias=False).weight
        self.weight = weight
        self.bias = nn.Parameter(torch.zeros(output_dim))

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
        self.activation_fn = activation_fn
        self.dropout = nn.Dropout(p=pooler_dropout)
        self.out_proj = nn.Linear(inner_dim, num_classes)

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
        self.activation_fn = activation_fn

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
        self.activation_fn = activation_fn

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
        self.activation_fn = activation_fn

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
    """
    Compute atom features for each atom in the molecule.
    """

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
            node_feature = src_node_feat[:, :, 0]  # atom type
            in_degree = src_node_feat[:, :, 1]     # degree
            
            node_feature = self.atom_encoder(node_feature).sum(dim=-2)
            in_degree_feature = self.in_degree_encoder(in_degree).sum(dim=-2)
            node_feature = node_feature + in_degree_feature
            
        elif modality == '3d':
            # 3D: src_node_feat contains node features, src_xd_feat is distance matrix
            if src_node_feat is not None and src_node_feat.dim() > 2:
                node_feature = src_node_feat[:, :, 0]  # atom type
                node_feature = self.atom_encoder(node_feature).sum(dim=-2)
            else:
                # For 3d-only mode, src_node_feat might be tokens directly
                if src_node_feat is not None:
                    node_feature = self.atom_encoder(src_node_feat).sum(dim=-2)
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
    args.encoder_layers = getattr(args, "encoder_layers", 12)
    args.decoder_layers = getattr(args, "decoder_layers", 12)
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
    args.masked_token_loss = getattr(args, "masked_token_loss", 1.0)
    args.masked_coord_loss = getattr(args, "masked_coord_loss", 1.0)
    args.masked_dist_loss = getattr(args, "masked_dist_loss", 1.0)
    args.x_norm_loss = getattr(args, "x_norm_loss", 0.01)
    args.delta_pair_repr_norm_loss = getattr(args, "delta_pair_repr_norm_loss", 0.01)
    args.train_with_3d = getattr(args, "train_with_3d", True)
    args.train_with_2d = getattr(args, "train_with_2d", True)
    args.max_atoms = getattr(args, "max_atoms", 256)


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