import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from typing import Optional, Dict, Any, List
import numpy as np

from . import transformer_encoder_with_pair as tewp
from . import transformer_decoder_with_pair as tdwp
from . import transformer_encoder_layer as tel
from . import transformer_decoder_layer as tdl

class UniMolModel(nn.Module):
    def __init__(self, args, dictionary):
        super().__init__()
        self.args = args
        self.dictionary = dictionary
        self.padding_idx = dictionary.pad()
        
        # ROOT CAUSE FIX: Direct access to args. 
        # These MUST be configured in run.yml to ensure model consistency.
        self.encoder_embed_dim = args.encoder_embed_dim
        self.encoder_layers = args.encoder_layers
        self.decoder_layers = args.decoder_layers
        self.encoder_attention_heads = args.encoder_attention_heads
        self.encoder_ffn_embed_dim = args.encoder_ffn_embed_dim
        self.dropout = args.dropout
        self.emb_dropout = args.emb_dropout
        self.attention_dropout = args.attention_dropout
        self.activation_dropout = args.activation_dropout
        self.max_seq_len = args.max_seq_len
        self.activation_fn = args.activation_fn
        self.pooler_dropout = args.pooler_dropout
        self.pooler_activation_fn = args.pooler_activation_fn

        # 1. Features
        self.atom_feature = AtomFeature(
            num_heads=self.encoder_attention_heads,
            num_atoms=args.max_atoms,
            num_in_degree=128,
            hidden_dim=self.encoder_embed_dim
        )
        self.embed_tokens_2d = nn.Embedding(len(dictionary), self.encoder_embed_dim, self.padding_idx)
        self.embed_tokens_3d = nn.Embedding(len(dictionary), self.encoder_embed_dim, self.padding_idx)

        # 2. Shared Attention Layers
        self.shared_self_attn = tel.TransformerEncoderLayer(
            embed_dim=self.encoder_embed_dim,
            ffn_embed_dim=self.encoder_ffn_embed_dim,
            attention_heads=self.encoder_attention_heads,
            dropout=self.dropout,
            attention_dropout=self.attention_dropout,
            activation_dropout=self.activation_dropout,
            activation_fn=self.activation_fn
        )
        self.shared_self_attn_decoder = tdl.TransformerDecoderLayer(
            embed_dim=self.encoder_embed_dim,
            ffn_embed_dim=self.encoder_ffn_embed_dim,
            attention_heads=self.encoder_attention_heads,
            dropout=self.dropout,
            attention_dropout=self.attention_dropout,
            activation_dropout=self.activation_dropout,
            activation_fn=self.activation_fn
        )

        # 3. Encoders & Decoders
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
            shared_attention_layer=self.shared_self_attn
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
            shared_attention_layer=self.shared_self_attn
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
            shared_attention_layer=self.shared_self_attn
        )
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
            shared_attention_layer=self.shared_self_attn_decoder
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
            shared_attention_layer=self.shared_self_attn_decoder
        )

        # 4. Bias Modules
        hidden_sizes = [self.encoder_embed_dim, self.encoder_embed_dim//2, self.encoder_embed_dim]
        self.mlp_2d = MLP(self.encoder_embed_dim, hidden_sizes, self.encoder_embed_dim)
        self.mlp_3d = MLP(self.encoder_embed_dim, hidden_sizes, self.encoder_embed_dim)
        
        K = 128
        self.num_heads = K
        self.spd_proj = NonLinearHead(K, self.encoder_attention_heads, self.activation_fn)
        self.edge_encoder = nn.Embedding(512, K, padding_idx=0)
        self.spatial_pos_encoder = nn.Embedding(512, self.encoder_attention_heads, padding_idx=0)
        self.edge_dis_encoder = nn.Embedding(512 * K * K, 1)
        init.xavier_uniform_(self.edge_encoder.weight)
        init.xavier_uniform_(self.spatial_pos_encoder.weight)
        init.xavier_uniform_(self.edge_dis_encoder.weight)

        self.gbf_proj = NonLinearHead(K, self.encoder_attention_heads, self.activation_fn)
        self.gbf = GaussianLayer(K, len(dictionary)*len(dictionary))

        # 5. Heads
        self.lm_head = MaskLMHead(self.encoder_embed_dim, len(dictionary), self.activation_fn)
        self.pair2coord_proj = NonLinearHead(self.encoder_attention_heads, 1, self.activation_fn)
        self.dist_head = DistanceHead(self.encoder_attention_heads, self.activation_fn)
        self.stp_head = STPHead(self.encoder_attention_heads, self.activation_fn)
        self.classification_heads = nn.ModuleDict()

    def forward(self, src_tokens, src_distance=None, src_coord=None, src_edge_type=None, 
                src_edge_input=None, src_spatial_pos=None, src_node_feat=None, src_in_degree=None,
                encoder_masked_tokens=None, features_only=False, classification_head_name=None, **kwargs):
        
        if classification_head_name is not None:
            features_only = True

        padding_mask = src_tokens.eq(self.padding_idx)
        if not padding_mask.any(): padding_mask = None

        # ROOT CAUSE FIX: Strict mode detection without hacks
        train_with_3d = src_distance is not None and src_edge_type is not None
        train_with_2d = src_edge_input is not None and src_spatial_pos is not None

        if train_with_3d and train_with_2d:
            # Full Dual Modality Path
            x_3d = self.atom_feature(src_node_feat, src_distance, '3d')
            n_node = src_distance.size(-1)
            bias_3d = self.gbf_proj(self.gbf(src_distance, src_edge_type)).permute(0, 3, 1, 2).contiguous().view(-1, n_node, n_node)
            (enc3d_out, pair_3d, delta_3d, _, _, _) = self.encoder_3d(x_3d, padding_mask=padding_mask, attn_mask=bias_3d)
            
            x_2d = self.atom_feature(src_node_feat, src_in_degree, '2d')
            sp = src_spatial_pos.clone()
            sp[sp == 0] = 1
            sp = torch.where(sp > 1, sp - 1, sp)
            bsz = src_tokens.size(0)
            e_in = self.edge_encoder(src_edge_input.long()).mean(-2)
            max_d = e_in.size(-2)
            e_flat = e_in.permute(3, 0, 1, 2, 4).reshape(max_d, -1, self.num_heads)
            e_flat = torch.bmm(e_flat, self.edge_dis_encoder.weight.reshape(-1, self.num_heads, self.num_heads)[:max_d, :, :])
            e_in = e_flat.reshape(max_d, bsz, n_node, n_node, self.num_heads).permute(1, 2, 3, 0, 4)
            e_in = e_in.sum(-2) / sp.float().unsqueeze(-1)
            bias_2d = (self.spd_proj(e_in).permute(0, 3, 1, 2) + self.spatial_pos_encoder(src_spatial_pos.long()).permute(0, 3, 1, 2)).reshape(-1, n_node, n_node)
            
            (enc2d_out, _, _, _, _, _) = self.encoder_2d(x_2d, padding_mask=padding_mask, attn_mask=bias_2d)
            mol_rep, attn_bias = enc3d_out + enc2d_out, bias_3d + bias_2d
            encoder_pair_rep, delta_encoder_pair_rep = pair_3d, delta_3d

        elif train_with_3d:
            # 3D Only with 2D Completion
            x_2d_hat = self.mlp_2d(self.embed_tokens_2d(src_tokens))
            x_3d = self.atom_feature(src_node_feat, src_distance, '3d')
            n_node = src_distance.size(-1)
            bias_3d = self.gbf_proj(self.gbf(src_distance, src_edge_type)).permute(0, 3, 1, 2).contiguous().view(-1, n_node, n_node)
            (enc3d_out, pair_3d, delta_3d, _, _, merged_3d) = self.encoder_3d(x_3d, padding_mask=padding_mask, attn_mask=bias_3d)
            
            (dec_out, dec_pair, _, _, _) = self.decoder_3dto2d(x_2d_hat, encoder_out=enc3d_out, padding_mask=padding_mask, 
                                                              attn_mask=bias_3d, encoder_attn_bias=merged_3d)
            mol_rep = enc3d_out + dec_out
            attn_bias = bias_3d + dec_pair.permute(0, 3, 1, 2).reshape(-1, n_node, n_node)
            encoder_pair_rep, delta_encoder_pair_rep = pair_3d, delta_3d

        elif train_with_2d:
            # 2D Only with 3D Completion
            x_3d_hat = self.mlp_3d(self.embed_tokens_3d(src_tokens))
            x_2d = self.atom_feature(src_node_feat, src_in_degree, '2d')
            n_node = src_spatial_pos.size(-1)
            sp = src_spatial_pos.clone()
            sp[sp == 0] = 1
            sp = torch.where(sp > 1, sp - 1, sp)
            bsz = src_tokens.size(0)
            e_in = self.edge_encoder(src_edge_input.long()).mean(-2)
            max_d = e_in.size(-2)
            e_flat = e_in.permute(3, 0, 1, 2, 4).reshape(max_d, -1, self.num_heads)
            e_flat = torch.bmm(e_flat, self.edge_dis_encoder.weight.reshape(-1, self.num_heads, self.num_heads)[:max_d, :, :])
            e_in = e_flat.reshape(max_d, bsz, n_node, n_node, self.num_heads).permute(1, 2, 3, 0, 4)
            e_in = e_in.sum(-2) / sp.float().unsqueeze(-1)
            bias_2d = (self.spd_proj(e_in).permute(0, 3, 1, 2) + self.spatial_pos_encoder(src_spatial_pos.long()).permute(0, 3, 1, 2)).reshape(-1, n_node, n_node)
            
            (enc2d_out, pair_2d, delta_2d, _, _, merged_2d) = self.encoder_2d(x_2d, padding_mask=padding_mask, attn_mask=bias_2d)
            (dec_out, dec_pair, _, _, _) = self.decoder_2dto3d(x_3d_hat, encoder_out=enc2d_out, padding_mask=padding_mask, 
                                                              attn_mask=bias_2d, encoder_attn_bias=merged_2d)
            mol_rep = enc2d_out + dec_out
            attn_bias = bias_2d + dec_pair.permute(0, 3, 1, 2).reshape(-1, n_node, n_node)
            encoder_pair_rep, delta_encoder_pair_rep = pair_2d, delta_2d
        else:
            raise ValueError("UniMolModel requires either 2D or 3D inputs. Source data missing both.")

        (enc_mm, pair_mm, delta_mm, _, _, _) = self.encoder_mm(mol_rep, padding_mask=padding_mask, attn_mask=attn_bias)
        
        res = {
            "logits": None,
            "dist_logits": None,
            "encoder_coord": None,
            "encoder_padding_mask": padding_mask,
            "pair_rep": pair_mm
        }

        if not features_only:
            res["logits"] = self.lm_head(enc_mm, encoder_masked_tokens)
            if src_coord is not None:
                # Coordinate recovery logic aligned with origin_model.py
                atom_num = torch.sum(1 - padding_mask.type_as(enc_mm), dim=1).view(-1, 1, 1, 1) if padding_mask is not None else src_coord.shape[1]
                delta_pos = src_coord.unsqueeze(1) - src_coord.unsqueeze(2)
                attn_probs = self.pair2coord_proj(delta_mm) # Use multimodal delta pair
                coord_up = (delta_pos / atom_num * attn_probs)
                if padding_mask is not None:
                    m = (1 - padding_mask.float()).unsqueeze(-1) * (1 - padding_mask.float()).unsqueeze(1)
                    coord_up = coord_up * m.unsqueeze(-1)
                res["encoder_coord"] = src_coord + torch.sum(coord_up, dim=2)
            
            # Use appropriate pair rep for distance prediction
            res["dist_logits"] = self.dist_head(encoder_pair_rep)

        if classification_head_name is not None:
            res[classification_head_name] = self.classification_heads[classification_head_name](enc_mm)

        return res

    def register_classification_head(self, name, num_classes=None, inner_dim=None, **kwargs):
        self.classification_heads[name] = ClassificationHead(self.encoder_embed_dim, inner_dim or self.encoder_embed_dim, num_classes or 1, self.pooler_activation_fn, self.pooler_dropout)

class AtomFeature(nn.Module):
    def __init__(self, num_heads, num_atoms, num_in_degree, hidden_dim):
        super().__init__()
        self.atom_encoder = nn.Embedding(512, hidden_dim, padding_idx=0)
        self.in_degree_encoder = nn.Embedding(num_in_degree, hidden_dim, padding_idx=0)
        self.dist_sum_encoder = nn.Embedding(512, hidden_dim, padding_idx=0)

    def forward(self, src_node_feat, src_xd_feat, modality):
        if src_node_feat is not None and src_node_feat.dim() == 2:
            src_node_feat = src_node_feat.unsqueeze(-1)
        
        if modality == '2d':
            deg_feat = self.in_degree_encoder(src_xd_feat) 
            if src_node_feat is not None:
                return self.atom_encoder(src_node_feat).sum(dim=-2) + deg_feat
            return deg_feat
        else:
            # Modality 3d
            dist_sum = torch.clamp(src_xd_feat.sum(dim=-1).long(), max=511)
            dist_emb = self.dist_sum_encoder(dist_sum)
            if src_node_feat is not None:
                node_feat = self.atom_encoder(src_node_feat).sum(dim=-2)
                if node_feat.size(1) != dist_emb.size(1):
                    node_feat = node_feat.narrow(1, 0, dist_emb.size(1))
                return node_feat + dist_emb
            return dist_emb

class MLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size):
        super().__init__()
        layers = []
        prev = input_size
        for h in hidden_sizes:
            layers.extend([nn.Linear(prev, h), nn.ReLU()])
            prev = h
        layers.append(nn.Linear(prev, output_size))
        self.model = nn.Sequential(*layers)
    def forward(self, x): return self.model(x)

class MaskLMHead(nn.Module):
    def __init__(self, embed_dim, output_dim, activation_fn):
        super().__init__()
        self.dense = nn.Linear(embed_dim, embed_dim)
        self.activation_fn = F.gelu if activation_fn == "gelu" else F.relu
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.weight = nn.Parameter(torch.Tensor(output_dim, embed_dim))
        self.bias = nn.Parameter(torch.zeros(output_dim))
        init.xavier_uniform_(self.weight)
    def forward(self, features, masked_tokens=None):
        if masked_tokens is not None: features = features[masked_tokens]
        return F.linear(self.layer_norm(self.activation_fn(self.dense(features))), self.weight) + self.bias

class ClassificationHead(nn.Module):
    def __init__(self, input_dim, inner_dim, num_classes, activation_fn, pooler_dropout):
        super().__init__()
        self.dense = nn.Linear(input_dim, inner_dim)
        self.activation_fn = torch.tanh if activation_fn == "tanh" else F.gelu
        self.dropout = nn.Dropout(p=pooler_dropout)
        self.out_proj = nn.Linear(inner_dim, num_classes)
    def forward(self, features):
        return self.out_proj(self.dropout(self.activation_fn(self.dense(self.dropout(features[:, 0, :])))))

class NonLinearHead(nn.Module):
    def __init__(self, input_dim, out_dim, activation_fn):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, input_dim)
        self.linear2 = nn.Linear(input_dim, out_dim)
        self.activation_fn = F.gelu if activation_fn == "gelu" else F.relu
    def forward(self, x): return self.linear2(self.activation_fn(self.linear1(x)))

class DistanceHead(nn.Module):
    def __init__(self, heads, activation_fn):
        super().__init__()
        self.dense = nn.Linear(heads, heads)
        self.layer_norm = nn.LayerNorm(heads)
        self.out_proj = nn.Linear(heads, 1)
        self.activation_fn = F.gelu if activation_fn == "gelu" else F.relu
    def forward(self, x):
        bsz, seq_len, seq_len, _ = x.size()
        x = self.out_proj(self.layer_norm(self.activation_fn(self.dense(x)))).view(bsz, seq_len, seq_len)
        return (x + x.transpose(-1, -2)) * 0.5

class STPHead(nn.Module):
    def __init__(self, heads, activation_fn):
        super().__init__()
        self.dense = nn.Linear(heads, heads)
        self.layer_norm = nn.LayerNorm(heads)
        self.out_proj = nn.Linear(heads, 1)
        self.activation_fn = F.gelu if activation_fn == "gelu" else F.relu
    def forward(self, x):
        bsz, seq_len, seq_len, _ = x.size()
        return self.out_proj(self.layer_norm(self.activation_fn(self.dense(x)))).view(bsz, seq_len, seq_len)

class GaussianLayer(nn.Module):
    def __init__(self, K=128, edge_types=1024):
        super().__init__()
        self.means = nn.Embedding(1, K)
        self.stds = nn.Embedding(1, K)
        self.mul = nn.Embedding(edge_types, 1)
        self.bias = nn.Embedding(edge_types, 1)
        init.uniform_(self.means.weight, 0, 3); init.uniform_(self.stds.weight, 0, 3)
        init.constant_(self.bias.weight, 0); init.constant_(self.mul.weight, 1)
    def forward(self, x, edge_type):
        x = self.mul(edge_type).type_as(x) * x.unsqueeze(-1) + self.bias(edge_type).type_as(x)
        return torch.exp(-0.5 * (((x - self.means.weight) / self.stds.weight.abs()) ** 2)) / (((2 * 3.14159) ** 0.5) * self.stds.weight.abs())
