# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from unicore import utils
# from unicore.models import BaseUnicoreModel, register_model, register_model_architecture
from unicore.modules import init_bert_params
from .transformer_encoder_with_pair import TransformerEncoderWithPair
from torch import nn
# from unicore.modules import TransformerEncoderLayer, TransformerDecoderLayer
from .transformer_encoder_layer import TransformerEncoderLayer
from .transformer_decoder_layer import TransformerDecoderLayer
from .transformer_decoder_with_pair import TransformerDecoderWithPair

import torch.nn.init as init


logger = logging.getLogger(__name__)

class DynamicLayerNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_norms = nn.ModuleDict()

    def forward(self, x):
        seq_len = x.size(1)
        key = str(seq_len)
        device = x.device  # 从输入张量获取设备信息
        if key not in self.layer_norms:
            # 根据输入张量的设备创建LayerNorm
            self.layer_norms[key] = nn.LayerNorm((seq_len, seq_len)).to(device)
        return self.layer_norms[key](x)
    
class BatchNormFeatures(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(num_features)

    def forward(self, x):
        # x shape: (bsz, n_atom, dim) or (n_atom, dim)
        x_flat = x.view(-1, x.size(-1))  # Reshape to (bsz*n_atom, dim) or same for single atom
        x_norm = self.batch_norm(x_flat)
        x_norm = x_norm.view_as(x)  # Reshape back to original dimensions
        return x_norm


# @register_model("unimol")
class UniMolModel(nn.Module):
    @staticmethod
    def add_args(parser):
        """Add model-specific arguments to the parser."""
        parser.add_argument(
            "--encoder-layers", type=int, metavar="L", help="num encoder layers"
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
            choices=utils.get_available_activation_fns(),
            help="activation function to use",
        )
        parser.add_argument(
            "--pooler-activation-fn",
            choices=utils.get_available_activation_fns(),
            help="activation function to use for pooler layer",
        )
        parser.add_argument(
            "--emb-dropout",
            type=float,
            metavar="D",
            help="dropout probability for embeddings",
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
            "--post-ln", type=bool, help="use post layernorm or pre layernorm"
        )
        parser.add_argument(
            "--masked-token-loss",
            type=float,
            metavar="D",
            help="mask loss ratio",
        )
        parser.add_argument(
            "--masked-dist-loss",
            type=float,
            metavar="D",
            help="masked distance loss ratio",
        )
        parser.add_argument(
            "--masked-coord-loss",
            type=float,
            metavar="D",
            help="masked coord loss ratio",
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
            "--masked-coord-dist-loss",
            type=float,
            metavar="D",
            help="masked coord dist loss ratio",
        )
        parser.add_argument(
            "--mode",
            type=str,
            default="train",
            choices=["train", "infer"],
        )

    def __init__(self, args, dictionary):
        super().__init__()
        base_architecture(args)
        self.args = args
        self.device = args.device
        self.args.dropout = args.dropout
        self.args.encoder_layers = args.encoder_layers
        self.padding_idx = dictionary.pad()
        self.max_len = len(dictionary)

        
        self.atom_feature = AtomFeature(
            num_heads=args.encoder_attention_heads,
            num_atoms=args.max_atoms,
            num_in_degree=128,
            hidden_dim=args.encoder_embed_dim
        )
        
        # if not args.train_with_2d:
        #     # train with
        #     self.embed_tokens_2d = nn.Embedding(
        #         self.max_len, args.encoder_embed_dim, self.padding_idx
        # )
        # if not args.train_with_3d:
        #     self.embed_tokens_3d = nn.Embedding(
        #         self.max_len, args.encoder_embed_dim, self.padding_idx
        #     )
        self.embed_tokens_2d = nn.Embedding(
                self.max_len, args.encoder_embed_dim, self.padding_idx
        )
        init.xavier_uniform_(self.embed_tokens_2d.weight)
        self.embed_tokens_3d = nn.Embedding(
                self.max_len, args.encoder_embed_dim, self.padding_idx
            )
        init.xavier_uniform_(self.embed_tokens_3d.weight)
        self._num_updates = None
        
        # self.shared_self_attn = TransformerEncoderLayer(embed_dim=args.encoder_embed_dim, attention_heads=args.encoder_attention_heads, ffn_embed_dim=args.encoder_ffn_embed_dim, dropout=args.emb_dropout)
        self.shared_self_attn = TransformerEncoderLayer(
                    embed_dim=args.encoder_embed_dim,
                    ffn_embed_dim=args.encoder_ffn_embed_dim,
                    attention_heads=args.encoder_attention_heads,
                    dropout=self.args.dropout,
                    attention_dropout=args.attention_dropout,
                    activation_dropout=args.activation_dropout,
                    activation_fn=args.activation_fn
                )
        self.shared_self_attn_decoder = TransformerDecoderLayer(
                    embed_dim=args.encoder_embed_dim,
                    ffn_embed_dim=args.encoder_ffn_embed_dim,
                    attention_heads=args.encoder_attention_heads,
                    dropout=self.args.dropout,
                    attention_dropout=args.attention_dropout,
                    activation_dropout=args.activation_dropout,
                    activation_fn=args.activation_fn
                )
        self.encoder_2d = TransformerEncoderWithPair(
            encoder_layers=self.args.encoder_layers,
            embed_dim=args.encoder_embed_dim,
            ffn_embed_dim=args.encoder_ffn_embed_dim,
            attention_heads=args.encoder_attention_heads,
            emb_dropout=args.emb_dropout,
            dropout=self.args.dropout,
            attention_dropout=args.attention_dropout,
            activation_dropout=args.activation_dropout,
            max_seq_len=args.max_seq_len,
            activation_fn=args.activation_fn,
            no_final_head_layer_norm=args.delta_pair_repr_norm_loss < 0,
            shared_attention_layer = self.shared_self_attn
        )

        self.encoder_3d = TransformerEncoderWithPair(
            encoder_layers=self.args.encoder_layers,
            embed_dim=args.encoder_embed_dim,
            ffn_embed_dim=args.encoder_ffn_embed_dim,
            attention_heads=args.encoder_attention_heads,
            emb_dropout=args.emb_dropout,
            dropout=self.args.dropout,
            attention_dropout=args.attention_dropout,
            activation_dropout=args.activation_dropout,
            max_seq_len=args.max_seq_len,
            activation_fn=args.activation_fn,
            no_final_head_layer_norm=args.delta_pair_repr_norm_loss < 0,
            shared_attention_layer = self.shared_self_attn
        )

        self.encoder_mm = TransformerEncoderWithPair(
            encoder_layers=self.args.encoder_layers,
            embed_dim=args.encoder_embed_dim,
            ffn_embed_dim=args.encoder_ffn_embed_dim,
            attention_heads=args.encoder_attention_heads,
            emb_dropout=args.emb_dropout,
            dropout=self.args.dropout,
            attention_dropout=args.attention_dropout,
            activation_dropout=args.activation_dropout,
            max_seq_len=args.max_seq_len,
            activation_fn=args.activation_fn,
            no_final_head_layer_norm=args.delta_pair_repr_norm_loss < 0,
            shared_attention_layer = self.shared_self_attn
        )

        self.decoder_3dto2d = TransformerDecoderWithPair(
            decoder_layers=self.args.decoder_layers,
            embed_dim=args.encoder_embed_dim,
            ffn_embed_dim=args.encoder_ffn_embed_dim,
            attention_heads=args.encoder_attention_heads,
            emb_dropout=args.emb_dropout,
            dropout=self.args.dropout,
            attention_dropout=args.attention_dropout,
            activation_dropout=args.activation_dropout,
            max_seq_len=args.max_seq_len,
            activation_fn=args.activation_fn,
            no_final_head_layer_norm=args.delta_pair_repr_norm_loss < 0,
            shared_attention_layer = self.shared_self_attn_decoder
        )

        self.decoder_2dto3d = TransformerDecoderWithPair(
            decoder_layers=self.args.decoder_layers,
            embed_dim=args.encoder_embed_dim,
            ffn_embed_dim=args.encoder_ffn_embed_dim,
            attention_heads=args.encoder_attention_heads,
            emb_dropout=args.emb_dropout,
            dropout=self.args.dropout,
            attention_dropout=args.attention_dropout,
            activation_dropout=args.activation_dropout,
            max_seq_len=args.max_seq_len,
            activation_fn=args.activation_fn,
            no_final_head_layer_norm=args.delta_pair_repr_norm_loss < 0,
            shared_attention_layer = self.shared_self_attn_decoder
        )

        
        # 
        # self.encoder_2d.load_state_dict(torch.load(args.init_2d_expert_path))
        # self.encoder_3d.load_state_dict(torch.load(args.init_3d_expert_path)) 
        
        
        
        # for i, layer in enumerate(self.shared_self_attn.layers):
        #     layer.self_attn.in_proj.weight = self.encoder_3d.layers.i.self_attn.in_proj.weight
        #     layer.self_attn.in_proj.bias = self.encoder_3d.layers.i.self_attn.in_proj.bias
        #     layer.self_attn.out_proj.weight = self.encoder_3d.layers.i.self_attn.out_proj.weight
        #     layer.self_attn.out_proj.bias = self.encoder_3d.layers.i.self_attn.out_proj.bias


        for i, layer in enumerate(self.encoder_2d.layers):
            layer.self_attn.in_proj.weight = self.encoder_3d.layers[i].self_attn.in_proj.weight
            layer.self_attn.in_proj.bias = self.encoder_3d.layers[i].self_attn.in_proj.bias
            layer.self_attn.out_proj.weight = self.encoder_3d.layers[i].self_attn.out_proj.weight
            layer.self_attn.out_proj.bias = self.encoder_3d.layers[i].self_attn.out_proj.bias

        # for i, layer in enumerate(self.decoder_2dto3d.layers):
        #     layer.self_attn.in_proj.weight = self.decoder_3dto2d.layers[i].self_attn.in_proj.weight
        #     layer.self_attn.in_proj.bias = self.decoder_3dto2d.layers[i].self_attn.in_proj.bias
        #     layer.self_attn.out_proj.weight = self.decoder_3dto2d.layers[i].self_attn.out_proj.weight
        #     layer.self_attn.out_proj.bias = self.decoder_3dto2d.layers[i].self_attn.out_proj.bias

        # self.encoder_2d.layers.self_attn = self.encoder_3d.layers.self_attn


        # self.decoder_proj_3dto2d = nn.Linear(
        #     args.encoder_embed_dim, args.encoder_embed_dim)   
        
        # self.decoder_proj_2dto3d = nn.Linear(
        #     args.encoder_embed_dim, args.encoder_embed_dim) 
        # 0824
        # self.encoder_pair_rep_2d_linear = None
        # self.decoder_pair_rep_2dto3d_linear = None
        
        if args.masked_token_loss > 0:
            self.lm_head = MaskLMHead(
                embed_dim=args.encoder_embed_dim,
                output_dim=len(dictionary),
                activation_fn=args.activation_fn,
                weight=None,
            )
        # add normalization 1015
        # self.bn_features_2d = BatchNormFeatures(args.encoder_embed_dim)
        # self.bn_features_3d = BatchNormFeatures(args.encoder_embed_dim)
        self.ln_attn_2d = DynamicLayerNorm()
        self.ln_attn_3d = DynamicLayerNorm()

        K = 128
       
        n_edge_type = len(dictionary) * len(dictionary) 

        # self.batch_norm = nn.BatchNorm2d(num_features=args.encoder_attention_heads)
        

        # stw: add
        if self.args.train_with_2d:
            # self.adj_feature_proj = NonLinearHead( K, args.encoder_attention_heads, args.activation_fn)
            self.spd_proj = NonLinearHead( K, args.encoder_attention_heads, args.activation_fn)
            self.multi_hop_max_dist = args.multi_hop_max_dist
            self.edge_encoder = nn.Embedding(128 , K, padding_idx=0)
            init.xavier_uniform_(self.edge_encoder.weight)
            # 0822
            num_spatial = 512
            self.spatial_pos_encoder = nn.Embedding(num_spatial, args.encoder_attention_heads, padding_idx=0)
            init.xavier_uniform_(self.spatial_pos_encoder.weight)
            self.edge_dis_encoder = nn.Embedding(128 * K * K, 1)
            init.xavier_uniform_(self.edge_dis_encoder.weight)

        if self.args.train_with_3d:
            self.gbf_proj = NonLinearHead(K, args.encoder_attention_heads, args.activation_fn)
            self.gbf = GaussianLayer(K, n_edge_type)
        # stw: end


        hidden_sizes = [args.encoder_embed_dim, args.encoder_embed_dim//2, args.encoder_embed_dim]  # 隐藏层的节点数量
    

        self.mlp_2d = MLP(args.encoder_embed_dim, hidden_sizes, args.encoder_embed_dim)
        self.mlp_3d = MLP(args.encoder_embed_dim, hidden_sizes, args.encoder_embed_dim)
                
        self.num_heads = K

        if args.masked_coord_loss > 0:
            self.pair2coord_proj = NonLinearHead(
                args.encoder_attention_heads, 1, args.activation_fn
            )
        if args.masked_dist_loss > 0:
            self.dist_head = DistanceHead(
                args.encoder_attention_heads, args.activation_fn
            )
        if args.masked_stp_loss > 0:
            self.stp_head = STPHead(
                args.encoder_attention_heads, args.activation_fn
            )
        self.classification_heads = nn.ModuleDict()
        if args.task_name is not None:
            self.register_classification_head(name=args.task_name, num_classes=args.num_classes)
        self.apply(init_bert_params)

    @classmethod
    def build_model(cls, args, task):
        """Build a new model instance."""
        return cls(args, task.dictionary)

    def forward(
        self,
        src_tokens,
        src_distance,
        src_coord,
        src_edge_type,
        # stw: add 2d
        # src_adj_feat=None,
        src_edge_input=None,
        src_spatial_pos=None,
        src_node_feat=None,
        src_in_degree=None,
        #
        encoder_masked_tokens=None,
        features_only=False,
        classification_head_name=None,
        **kwargs
    ):

        if classification_head_name is not None:
            features_only = True

        padding_mask = src_tokens.eq(self.padding_idx)
        if not padding_mask.any():
            padding_mask = None
        
        x_3d_hat = self.embed_tokens_3d(src_tokens)
        x_3d_hat = self.mlp_3d(x_3d_hat)


        x_2d_hat = self.embed_tokens_2d(src_tokens)
        x_2d_hat = self.mlp_2d(x_2d_hat)
        


        if self.args.train_with_3d:

            x_3d = self.atom_feature(src_node_feat, src_distance, '3d')
            layer_norm_3d = nn.LayerNorm(x_3d.size()[1:]).to(x_3d.device)
            x_3d = layer_norm_3d(x_3d)
            # x_3d = self.bn_features_3d(x_3d)
            bsz, num_atoms, dim = x_3d.size()
            
            def get_dist_features(dist, et):
                n_node = dist.size(-1) # 19
                gbf_feature = self.gbf(dist, et)  # torch.Size([4, 19, 19, 128])
                gbf_result = self.gbf_proj(gbf_feature)  # torch.Size([4, 19, 19, 64])
                graph_attn_bias = gbf_result
                graph_attn_bias = graph_attn_bias.permute(0, 3, 1, 2).contiguous()  # torch.Size([4, 64, 19, 19])
                # 
                # graph_attn_bias = self.batch_norm(graph_attn_bias)
                graph_attn_bias = graph_attn_bias.view(-1, n_node, n_node)  # torch.Size([256, 19, 19])
                return graph_attn_bias
            graph_attn_bias_3d = get_dist_features(src_distance, src_edge_type) # bz=4, src_distance=src_edge_type.shape=torch.Size([4, 19, 19])
            # 1015 norm
            graph_attn_bias_3d = self.ln_attn_3d(graph_attn_bias_3d)
            graph_attn_bias_3d_copy = graph_attn_bias_3d.clone()
            # graph_attn_bias_3d_copy[graph_attn_bias_3d_copy == float("-inf")] = 0

            # 3d expert forward
            (
                encoder_rep_3d,  # torch.Size([4, 19, 512])
                encoder_pair_rep_3d,  # torch.Size([4, 19, 19, 64])
                delta_encoder_pair_rep_3d,  #  # torch.Size([4, 19, 19, 64])
                x_norm_3d,
                delta_encoder_pair_rep_norm_3d,
                merged_attn_mask
            ) = self.encoder_3d(x_3d, padding_mask=padding_mask, attn_mask=graph_attn_bias_3d) # graph_attn_bias_3d: torch.Size([4096, 22, 22])

            encoder_pair_rep_3d[encoder_pair_rep_3d == float("-inf")] = 0

           
        
        if self.args.train_with_2d:
            # x_2d = self.embed_tokens_2d(src_tokens)
            x_2d = self.atom_feature(src_node_feat, src_in_degree, '2d')
            layer_norm_2d = nn.LayerNorm(x_2d.size()[1:]).to(x_2d.device)
            x_2d = layer_norm_2d(x_2d)
            # x_2d = self.bn_features_2d(x_2d)
            
            def get_2d_features(edge_input):
                spatial_pos_ = src_spatial_pos.clone()
                spatial_pos_[spatial_pos_ == 0] = 1  # set pad to 1
                # set 1 to 1, x > 1 to x - 1
                spatial_pos_ = torch.where(spatial_pos_ > 1, spatial_pos_ - 1, spatial_pos_)
                if self.multi_hop_max_dist > 0:
                    spatial_pos_ = spatial_pos_.clamp(0, self.multi_hop_max_dist)
                    edge_input = edge_input[:, :, :, :self.multi_hop_max_dist, :]

                bsz,n_node,_,dist, feature_nums = edge_input.size()
                edge_input = self.edge_encoder(edge_input).mean(-2) # 4,19,19,dist,128

                max_dist = edge_input.size(-2)  # edge_input: torch.Size([16, 39, 39, 15, 128])
                edge_input_flat = edge_input.permute(
                    3, 0, 1, 2, 4).reshape(max_dist, -1, self.num_heads) # torch.Size([11, 1296, 128])
                edge_input_flat = torch.bmm(edge_input_flat, self.edge_dis_encoder.weight.reshape(
                    -1, self.num_heads, self.num_heads)[:max_dist, :, :])  # # torch.Size([11, 1296, 128])
                edge_input = edge_input_flat.reshape(
                    max_dist, bsz, n_node, n_node, self.num_heads).permute(1, 2, 3, 0, 4)  # torch.Size([4, 18, 18, 11, 128])
                edge_input = (edge_input.sum(-2) /
                                (spatial_pos_.float().unsqueeze(-1)))  # torch.Size([4, 18, 18, 128])
                edge_input = self.spd_proj(edge_input) # # 4,19,19, 64
                edge_input = edge_input.permute(0, 3, 1, 2)  # 4,64,19,19    

                # 0822
                spatial_pos_bias = self.spatial_pos_encoder(src_spatial_pos).permute(0, 3, 1, 2)

                return edge_input + spatial_pos_bias

            # def get_2d_adj_features(edge_input):
            #     n_node = edge_input.size(1)
            #     edge_input = self.edge_encoder(edge_input)  # torch.Size([4, 19, 19, 3, 128])
            #     edge_input_result = self.adj_feature_proj(edge_input) # [4, 19, 19, 3, 64]
            #     edge_input = edge_input_result.mean(-2)
            #     edge_input = edge_input.permute(0, 3, 1, 2)
            #     # edge_input = edge_input.reshape(-1, n_node, n_node) 
            #     return edge_input

            # graph_attn_bias_2d = get_2d_features(src_edge_input) + get_2d_adj_features(src_adj_feat)
            graph_attn_bias_2d = get_2d_features(src_edge_input)
            n_node = graph_attn_bias_2d.size(-1)
            graph_attn_bias_2d = graph_attn_bias_2d.reshape(-1, n_node, n_node) 
            graph_attn_bias_2d = self.ln_attn_2d(graph_attn_bias_2d)
            graph_attn_bias_2d_copy = graph_attn_bias_2d.clone()
            # graph_attn_bias_2d_copy[graph_attn_bias_2d_copy == float("-inf")] = 0


            # 2d expert forward
            (
                encoder_rep_2d,  # torch.Size([4, 19, 512])
                encoder_pair_rep_2d,  # torch.Size([4, 19, 19, 64])
                delta_encoder_pair_rep_2d,  #  # torch.Size([4, 19, 19, 64])
                x_norm_2d,
                delta_encoder_pair_rep_norm_2d,
                merged_attn_mask,
            ) = self.encoder_2d(x_2d, padding_mask=padding_mask, attn_mask=graph_attn_bias_2d)

            encoder_pair_rep_2d[encoder_pair_rep_2d == float("-inf")] = 0
            delta_encoder_pair_rep_2d[delta_encoder_pair_rep_2d == float("-inf")] = 0

            # 0824
            # encoder_pair_rep_2d = encoder_pair_rep_2d.permute(0, 3, 1, 2)
            # encoder_pair_rep_2d = encoder_pair_rep_2d.reshape(-1,num_atoms,num_atoms)
            # self.encoder_pair_rep_2d_linear = nn.Linear(num_atoms, num_atoms).to(self.device)
            # encoder_pair_rep_2d = self.encoder_pair_rep_2d_linear(encoder_pair_rep_2d)

            # encoder_pair_rep_2d = 
            # # 

            
           
            
                
        if self.args.train_with_2d and self.args.train_with_3d:
             # 3d->2d expert decoder
            bsz, num_atoms, dim = x_3d.size()
            if num_atoms != x_2d.size(1):
                x_2d = x_2d.narrow(1, 0, x_3d.size(1))
                graph_attn_bias_2d_copy = graph_attn_bias_2d_copy.narrow(1, 0, x_3d.size(1)).narrow(2, 0, x_3d.size(1))
                merged_attn_mask = merged_attn_mask.narrow(1, 0, x_3d.size(1)).narrow(2, 0, x_3d.size(1))
            bsz, num_atoms,_, n_heads = encoder_pair_rep_3d.size()
           
            (
                decoder_output_3dto2d,  # torch.Size([4, 19, 512])
                decoder_attn_bias_3dto2d,  # torch.Size([4, 19, 19, 64])
                delta_encoder_pair_rep_3dto2d,  #  # torch.Size([4, 19, 19, 64])
                x_norm_3dto2d,
                delta_encoder_pair_rep_norm_3dto2d,
            ) = self.decoder_3dto2d(x_2d, encoder_out=encoder_rep_3d, padding_mask=padding_mask, attn_mask=graph_attn_bias_2d_copy, encoder_attn_bias=merged_attn_mask,encoder_padding_mask=None) # graph_attn_bias_3d: torch.Size([4096, 22, 22])

            # decoder_output_3dto2d[decoder_output_3dto2d == float("-inf")] = 0
            decoder_attn_bias_3dto2d[decoder_attn_bias_3dto2d == float("-inf")] = 0
            graph_attn_bias_2d_copy[graph_attn_bias_2d_copy == float("-inf")] = 0
            # decoder_attn_bias_3dto2d = torch.where(decoder_attn_bias_3dto2d < -1e8, torch.tensor(0.0), decoder_attn_bias_3dto2d)
           
            decoder_attn_bias_3dto2d = decoder_attn_bias_3dto2d.permute(0, 3, 1, 2)
            decoder_attn_bias_3dto2d = decoder_attn_bias_3dto2d.reshape(-1,num_atoms,num_atoms)
            delta_encoder_pair_rep_norm = delta_encoder_pair_rep_norm_3d + delta_encoder_pair_rep_norm_3dto2d
            # 3d->2d expert decoder end

             # 2d->3d decoder
            bsz, num_atoms, dim = x_2d.size()
            bsz, num_atoms,_, n_heads = encoder_pair_rep_2d.size()
            if num_atoms != x_3d.size(1):
                # x_2d = x_2d.narrow(1, 0, x_3d.size(1))
                encoder_rep_2d = encoder_rep_2d.narrow(1, 0, x_3d.size(1))
                merged_attn_mask = merged_attn_mask.narrow(1, 0, x_3d.size(1)).narrow(2, 0, x_3d.size(1))
                num_atoms = x_3d.size(1)
            
            (
                decoder_output_2dto3d,  # torch.Size([4, 19, 512])
                decoder_attn_bias_2dto3d,  # torch.Size([4, 19, 19, 64])
                delta_encoder_pair_rep_2dto3d,  #  # torch.Size([4, 19, 19, 64])
                x_norm_2dto3d,
                delta_encoder_pair_rep_norm_2dto3d,
            ) = self.decoder_2dto3d(x_3d, encoder_out=encoder_rep_2d, padding_mask=padding_mask, attn_mask=graph_attn_bias_3d_copy, encoder_attn_bias=merged_attn_mask,encoder_padding_mask=None) # graph_attn_bias_3d: torch.Size([4096, 22, 22])

 
            decoder_attn_bias_2dto3d[decoder_attn_bias_2dto3d == float("-inf")] = 0
            graph_attn_bias_3d_copy[graph_attn_bias_3d_copy == float("-inf")] = 0
            # decoder_attn_bias_2dto3d = torch.where(decoder_attn_bias_2dto3d < -1e8, torch.tensor(0.0), decoder_attn_bias_2dto3d
    
            decoder_attn_bias_2dto3d = decoder_attn_bias_2dto3d.permute(0, 3, 1, 2)
            decoder_attn_bias_2dto3d = decoder_attn_bias_2dto3d.reshape(-1,num_atoms,num_atoms)
            # 0824
            # self.decoder_pair_rep_2dto3d_linear = nn.Linear(num_atoms, num_atoms).to(self.device)
            # decoder_attn_bias_2dto3d = self.decoder_pair_rep_2dto3d_linear(decoder_attn_bias_2dto3d)

            #  2d->3d decoder end


            attn_bias = decoder_attn_bias_3dto2d + decoder_attn_bias_2dto3d
            mol_rep = decoder_output_2dto3d + decoder_output_3dto2d
            x_norm = x_norm_2d + x_norm_3d
            x_norm_decoder = x_norm_2dto3d + x_norm_3dto2d
            # encoder_pair_rep = encoder_pair_rep_2d + encoder_pair_rep_3d  # torch.Size([64, 22, 22, 64])
            # delta_encoder_pair_rep = delta_encoder_pair_rep_2d + delta_encoder_pair_rep_3d
            delta_encoder_pair_rep_norm = delta_encoder_pair_rep_norm_2d + delta_encoder_pair_rep_norm_3d
            delta_decoder_pair_rep_norm = delta_encoder_pair_rep_norm_2dto3d + delta_encoder_pair_rep_norm_3dto2d

            # rm_mm:
            # encoder_rep = encoder_rep_3d + encoder_rep_2d
            # # delta_encoder_pair_rep = delta_encoder_pair_rep_3d + delta_encoder_pair_rep_2d
            # encoder_pair_rep = encoder_pair_rep_2d + encoder_pair_rep_3d

        elif self.args.train_with_3d:
             # 3d->2d expert decoder
           
            bsz, num_atoms,_, n_heads = encoder_pair_rep_3d.size()
           
            (
                decoder_output_3dto2d,  # torch.Size([4, 19, 512])
                decoder_attn_bias_3dto2d,  # torch.Size([4, 19, 19, 64])
                delta_encoder_pair_rep_3dto2d,  #  # torch.Size([4, 19, 19, 64])
                x_norm_3dto2d,
                delta_encoder_pair_rep_norm_3dto2d,
            ) = self.decoder_3dto2d(x_2d, encoder_out=encoder_rep_3d, padding_mask=padding_mask, attn_mask=graph_attn_bias_3d_copy, encoder_attn_bias=merged_attn_mask,encoder_padding_mask=None) # graph_attn_bias_3d: torch.Size([4096, 22, 22])

            # decoder_output_3dto2d[decoder_output_3dto2d == float("-inf")] = 0
            decoder_attn_bias_3dto2d[decoder_attn_bias_3dto2d == float("-inf")] = 0
            # decoder_attn_bias_3dto2d = torch.where(decoder_attn_bias_3dto2d < -1e8, torch.tensor(0.0), decoder_attn_bias_3dto2d)
           
            decoder_attn_bias_3dto2d = decoder_attn_bias_3dto2d.permute(0, 3, 1, 2)
            decoder_attn_bias_3dto2d = decoder_attn_bias_3dto2d.reshape(-1,num_atoms,num_atoms)
            delta_encoder_pair_rep_norm = delta_encoder_pair_rep_norm_3d + delta_encoder_pair_rep_norm_3dto2d
            # 3d->2d expert decoder end

            # 3d only
            attn_bias = decoder_attn_bias_3dto2d + graph_attn_bias_3d_copy
            mol_rep = decoder_output_3dto2d + encoder_rep_3d
       
            x_norm = x_norm_3d
            x_norm_decoder = x_norm_3dto2d
            # encoder_pair_rep = encoder_pair_rep_3d  # torch.Size([64, 22, 22, 64])
            delta_encoder_pair_rep = delta_encoder_pair_rep_3d
            delta_encoder_pair_rep_norm = delta_encoder_pair_rep_norm_3d
            delta_decoder_pair_rep_norm = delta_encoder_pair_rep_norm_3dto2d

             # rm_mm:
            # encoder_rep = encoder_rep_3d 
            # delta_encoder_pair_rep = delta_encoder_pair_rep_3d 
            # encoder_pair_rep = encoder_pair_rep_3d

            
        else:
            # 2d only
             # 2d->3d decoder
            bsz, num_atoms, dim = x_2d.size()
            bsz, num_atoms,_, n_heads = encoder_pair_rep_2d.size()
            
            attn_bias = graph_attn_bias_3d_copy
            (
                decoder_output_2dto3d,  # torch.Size([4, 19, 512])
                decoder_attn_bias_2dto3d,  # torch.Size([4, 19, 19, 64])
                delta_encoder_pair_rep_2dto3d,  #  # torch.Size([4, 19, 19, 64])
                x_norm_2dto3d,
                delta_encoder_pair_rep_norm_2dto3d,
            ) = self.decoder_2dto3d(x_3d, encoder_out=encoder_rep_2d, padding_mask=padding_mask, attn_mask=attn_bias, encoder_attn_bias=merged_attn_mask,encoder_padding_mask=None) # graph_attn_bias_3d: torch.Size([4096, 22, 22])

            # decoder_output_2dto3d[decoder_output_2dto3d == float("-inf")] = 0
            decoder_attn_bias_2dto3d[decoder_attn_bias_2dto3d == float("-inf")] = 0
            # decoder_attn_bias_2dto3d = torch.where(decoder_attn_bias_2dto3d < -1e8, torch.tensor(0.0), decoder_attn_bias_2dto3d
    
            decoder_attn_bias_2dto3d = decoder_attn_bias_2dto3d.permute(0, 3, 1, 2)
            decoder_attn_bias_2dto3d = decoder_attn_bias_2dto3d.reshape(-1,num_atoms,num_atoms)
            # 0824
            # self.decoder_pair_rep_2dto3d_linear = nn.Linear(num_atoms, num_atoms).to(self.device)
            # decoder_attn_bias_2dto3d = self.decoder_pair_rep_2dto3d_linear(decoder_attn_bias_2dto3d)

            #  2d->3d decoder end
            attn_bias = decoder_attn_bias_2dto3d + graph_attn_bias_2d_copy
            mol_rep = decoder_output_2dto3d + encoder_rep_2d
 
            x_norm = x_norm_2d
            x_norm_decoder = x_norm_2dto3d
            # encoder_pair_rep = encoder_pair_rep_2d  # torch.Size([64, 22, 22, 64])
            delta_encoder_pair_rep = delta_encoder_pair_rep_2d 
            delta_encoder_pair_rep_norm = delta_encoder_pair_rep_norm_2d 
            delta_decoder_pair_rep_norm = delta_encoder_pair_rep_norm_2dto3d

             # rm_mm:
            # encoder_rep = encoder_rep_2d 
            # delta_encoder_pair_rep = delta_encoder_pair_rep_2d 
            # encoder_pair_rep = encoder_pair_rep_2d    

        (
            encoder_rep_mm,  # torch.Size([4, 19, 512])
            encoder_pair_rep_mm,  # torch.Size([4, 19, 19, 64])
            delta_encoder_pair_rep_mm,  #  # torch.Size([4, 19, 19, 64])
            x_norm_mm,
            delta_encoder_pair_rep_norm_mm,
            _,
        ) = self.encoder_mm(mol_rep, padding_mask=padding_mask, attn_mask=attn_bias)

        encoder_pair_rep_mm[encoder_pair_rep_mm == float("-inf")] = 0
        delta_encoder_pair_rep_mm[delta_encoder_pair_rep_mm == float("-inf")] = 0
        encoder_rep_mm[encoder_rep_mm == float("-inf")] = 0
        encoder_pair_rep_mm[encoder_pair_rep_mm == float("-inf")] = 0


        # stw end

        encoder_distance = None
        encoder_coord = None
        encoder_stp = None
        
       

        if not features_only:
            if self.args.masked_token_loss > 0:
                logits = self.lm_head(encoder_rep_mm, encoder_masked_tokens)
            if self.args.masked_coord_loss > 0:
                coords_emb = src_coord
                if padding_mask is not None:
                    atom_num = torch.sum(1 - padding_mask.type_as(x_3d), dim=1).view(
                        -1, 1, 1, 1
                    )  # consider BOS and EOS as part of the object
                else:
                    atom_num = src_coord.shape[1]
                delta_pos = coords_emb.unsqueeze(1) - coords_emb.unsqueeze(2)
                attn_probs = self.pair2coord_proj(delta_encoder_pair_rep_mm)
                coord_update = delta_pos / atom_num * attn_probs
                # Mask padding
                if padding_mask is not None:
                    pair_coords_mask = (1 - padding_mask.float()).unsqueeze(-1) * (1 - padding_mask.float()).unsqueeze(1)
                    coord_update = coord_update * pair_coords_mask.unsqueeze(-1)
                #
                coord_update = torch.sum(coord_update, dim=2)
                encoder_coord = coords_emb + coord_update
            if self.args.masked_dist_loss > 0:
                encoder_distance = self.dist_head(encoder_pair_rep_mm)

            if self.args.masked_stp_loss > 0:
                encoder_stp = self.stp_head(encoder_pair_rep_mm)

           



        if classification_head_name is not None:
            logits = self.classification_heads[classification_head_name](encoder_rep_mm)
        if self.args.mode == 'infer':
            return encoder_rep, encoder_pair_rep
        else:
            if self.args.train_with_2d and self.args.train_with_3d:
                return (
                    logits,
                    encoder_distance,
                    encoder_coord,
                    x_norm + x_norm_decoder + x_norm_mm,
                    delta_encoder_pair_rep_norm + delta_decoder_pair_rep_norm + delta_encoder_pair_rep_norm_mm,
                    # stw:
                    x_2d,
                    x_3d,
                    x_2d_hat,
                    x_3d_hat,
                    encoder_rep_2d,
                    encoder_rep_3d,
                    decoder_output_2dto3d,
                    decoder_output_3dto2d,
                    #
                    graph_attn_bias_2d_copy,
                    graph_attn_bias_3d_copy,
                    decoder_attn_bias_2dto3d,
                    decoder_attn_bias_3dto2d,
                    encoder_stp,
                    # stw
                )
            elif self.args.train_with_3d:
                return (
                    logits,
                    encoder_distance,
                    encoder_coord,
                    x_norm + x_norm_mm,
                    delta_encoder_pair_rep_norm + delta_encoder_pair_rep_norm_mm +  delta_decoder_pair_rep_norm,
                    # stw:
                    encoder_rep_3d,
                    encoder_rep_3d,
                    decoder_output_3dto2d,
                    decoder_output_3dto2d,
                    #
                    graph_attn_bias_3d_copy,
                    graph_attn_bias_3d_copy,
                    decoder_attn_bias_3dto2d,
                    decoder_attn_bias_3dto2d,
                )


    def register_classification_head(
        self, name, num_classes=None, inner_dim=None, **kwargs
    ):
        """Register a classification head."""
        if name in self.classification_heads:
            prev_num_classes = self.classification_heads[name].out_proj.out_features
            prev_inner_dim = self.classification_heads[name].dense.out_features
            if num_classes != prev_num_classes or inner_dim != prev_inner_dim:
                logger.warning(
                    're-registering head "{}" with num_classes {} (prev: {}) '
                    "and inner_dim {} (prev: {})".format(
                        name, num_classes, prev_num_classes, inner_dim, prev_inner_dim
                    )
                )
        self.classification_heads[name] = ClassificationHead(
            input_dim=self.args.encoder_embed_dim,
            inner_dim=inner_dim or self.args.encoder_embed_dim,
            num_classes=num_classes,
            activation_fn=self.args.pooler_activation_fn,
            pooler_dropout=self.args.pooler_dropout,
        )

    def set_num_updates(self, num_updates):
        """State from trainer to pass along to model at every update."""
        self._num_updates = num_updates

    def get_num_updates(self):
        return self._num_updates
    
class MLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size, activation=nn.ReLU()):
        super(MLP, self).__init__()
        
        layers = []
        prev_size = input_size
        for size in hidden_sizes:
            layers.append(nn.Linear(prev_size, size))
            layers.append(activation)
            prev_size = size
        layers.append(nn.Linear(prev_size, output_size))
        
        self.model = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.model(x)


class MaskLMHead(nn.Module):
    """Head for masked language modeling."""

    def __init__(self, embed_dim, output_dim, activation_fn, weight=None):
        super().__init__()
        self.dense = nn.Linear(embed_dim, embed_dim)
        self.activation_fn = utils.get_activation_fn(activation_fn)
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
        self.activation_fn = utils.get_activation_fn(activation_fn)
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
        self.activation_fn = utils.get_activation_fn(activation_fn)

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
        self.activation_fn = utils.get_activation_fn(activation_fn)

    def forward(self, x):
        bsz, seq_len, seq_len, _ = x.size()
        # x[x == float('-inf')] = 0
        x = self.dense(x)
        x = self.activation_fn(x)
        x = self.layer_norm(x)
        x = self.out_proj(x).view(bsz, seq_len, seq_len)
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
        self.activation_fn = utils.get_activation_fn(activation_fn)

    def forward(self, x):
        bsz, seq_len, seq_len, _ = x.size()
        # x[x == float('-inf')] = 0
        x = self.dense(x)
        x = self.activation_fn(x)
        x = self.layer_norm(x)
        x = self.out_proj(x).view(bsz, seq_len, seq_len)
        x = (x + x.transpose(-1, -2)) * 0.5
        return x

class AtomFeature(nn.Module):
    """
    Compute atom features for each atom in the molecule.
    """

    def __init__(self, num_heads, num_atoms, num_in_degree, hidden_dim):
        super(AtomFeature, self).__init__()
        self.num_heads = num_heads
        self.num_atoms = num_atoms

        # 1 for graph token
        self.atom_encoder = nn.Embedding(512, hidden_dim, padding_idx=0)
        self.in_degree_encoder = nn.Embedding(num_in_degree, hidden_dim, padding_idx=0)
        self.dist_sum_encoder = nn.Embedding(512, hidden_dim, padding_idx=0)
   

        self.graph_token = nn.Embedding(1, hidden_dim)

        # self.apply(lambda module: init_params(module, n_layers=n_layers))

    def forward(self, src_node_feat, src_xd_feat, modality):
        
        if modality == '2d':
            
            # [n_graph, n_node, n_hidden]
            in_degree = src_xd_feat
            degree_feature = self.in_degree_encoder(in_degree) 
            if src_node_feat is not None:
                node_feature = self.atom_encoder(src_node_feat).sum(dim=-2) 
                node_feature = node_feature + degree_feature
            else:
                node_feature = degree_feature
        else:
            dist_feature = src_xd_feat
            dist_sum_feature = dist_feature.sum(dim=-1)
            dist_sum_feature = dist_sum_feature.long()
            dist_sum_feature = torch.clamp(dist_sum_feature, max=511)
            dist_sum_embddding = self.dist_sum_encoder(dist_sum_feature)
            if src_node_feat is not None:
                node_feature = self.atom_encoder(src_node_feat).sum(dim=-2) 
                if node_feature.size(1) != dist_sum_embddding.size(1):
                    node_feature = node_feature.narrow(1, 0, dist_sum_embddding.size(1))
                    # extra_tensor = torch.zeros(node_feature.size(0), 1, node_feature.size(2)).to(dist_sum_embddding.device)
                    # dist_sum_embddding = torch.cat((dist_sum_embddding, extra_tensor), dim=1)
                node_feature = node_feature + dist_sum_embddding
            else:
                node_feature = dist_sum_embddding
            

        # graph_node_feature = node_feature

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


# @register_model_architecture("unimol", "unimol")
def base_architecture(args):
    args.encoder_layers = getattr(args, "encoder_layers", 8)
    args.encoder_embed_dim = getattr(args, "encoder_embed_dim", 512)
    args.encoder_ffn_embed_dim = getattr(args, "encoder_ffn_embed_dim", 2048)
    args.encoder_attention_heads = getattr(args, "encoder_attention_heads", 64)
    args.dropout = getattr(args, "dropout", 0.1)
    args.emb_dropout = getattr(args, "emb_dropout", 0.1)
    args.attention_dropout = getattr(args, "attention_dropout", 0.1)
    args.activation_dropout = getattr(args, "activation_dropout", 0.0)
    args.pooler_dropout = getattr(args, "pooler_dropout", 0.0)
    args.max_seq_len = getattr(args, "max_seq_len", 512)
    args.activation_fn = getattr(args, "activation_fn", "gelu")
    args.pooler_activation_fn = getattr(args, "pooler_activation_fn", "tanh")
    args.post_ln = getattr(args, "post_ln", False)
    args.masked_token_loss = getattr(args, "masked_token_loss", -1.0)
    args.masked_coord_loss = getattr(args, "masked_coord_loss", -1.0)
    args.masked_dist_loss = getattr(args, "masked_dist_loss", -1.0)
    args.masked_stp_loss = getattr(args, "masked_stp_loss", -1.0)
    args.x_norm_loss = getattr(args, "x_norm_loss", -1.0)
    args.delta_pair_repr_norm_loss = getattr(args, "delta_pair_repr_norm_loss", -1.0)


# @register_model_architecture("unimol", "unimol_base")
# def unimol_base_architecture(args):
#     base_architecture(args)


