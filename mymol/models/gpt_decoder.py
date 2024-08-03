import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiModalTransformer(nn.Module):
    def __init__(self, x1_feature_size, embedding_size, d_model, nhead, num_encoder_layers, num_decoder_layers):
        super(MultiModalTransformer, self).__init__()
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead),
            num_layers=num_encoder_layers
        )
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead),
            num_layers=num_decoder_layers
        )
        self.x1_embedding = nn.Linear(x1_feature_size, d_model)
        self.fc_out = nn.Linear(d_model, embedding_size)
        
        # Position encoding
        self.position_encoding = nn.Parameter(torch.randn(1, 100, d_model))  # Adjust size accordingly

    def forward(self, x1, x2, src_key_padding_mask=None, tgt_mask=None, max_len=50):
        x1_emb = self.x1_embedding(x1)
        memory = self.encoder(x1_emb, src_key_padding_mask=src_key_padding_mask)
        
        bsz = x1.size(0)
        seq_len = x2.size(1)
        decoder_input = torch.zeros(bsz, 1, x1_emb.size(-1)).to(x1.device)  # Start with zero vector

        outputs = torch.zeros(bsz, max_len, x1_emb.size(-1)).to(x1.device)
        
        # Adding position encoding to the target embeddings
        position_encoding = self.position_encoding[:, :max_len, :]
        for t in range(1, max_len):
            decoder_input_emb = torch.cat([decoder_input, position_encoding[:, :decoder_input.size(1), :]], dim=1)
            output = self.decoder(decoder_input_emb, memory, tgt_mask=tgt_mask, memory_key_padding_mask=src_key_padding_mask)
            next_token = self.fc_out(output[:, -1])
            outputs[:, t] = next_token

            decoder_input = torch.cat([decoder_input, next_token.unsqueeze(1)], dim=1)

        return outputs

# 超参数
x1_feature_size = 1024  # 例如，分子的特征维度
embedding_size = 128    # 例如，目标embedding维度
d_model = 512
nhead = 8
num_encoder_layers = 6
num_decoder_layers = 6

# 创建模型
model = MultiModalTransformer(x1_feature_size, embedding_size, d_model, nhead, num_encoder_layers, num_decoder_layers)

# 示例数据
x1 = torch.randn(2, 10, x1_feature_size)  # 假设有2个样本，每个样本有10个特征向量
x2 = torch.randn(2, 10, embedding_size)   # 对应的目标embedding

# 生成掩码
src_key_padding_mask = (x1 == 0)  # 填充位置为True
tgt_mask = torch.triu(torch.ones((10, 10)), diagonal=1).bool()  # 目标序列自注意力掩码

# 前向传播
output = model(x1, x2, src_key_padding_mask=src_key_padding_mask, tgt_mask=tgt_mask, max_len=10)

# 计算损失
criterion = nn.MSELoss()
loss = criterion(output, x2)
print(loss)
