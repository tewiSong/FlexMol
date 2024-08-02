import torch
import torch.nn as nn

class MultiModalTransformer(nn.Module):
    def __init__(self, x1_vocab_size, x2_vocab_size, d_model, nhead, num_encoder_layers, num_decoder_layers):
        super(MultiModalTransformer, self).__init__()
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead),
            num_layers=num_encoder_layers
        )
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead),
            num_layers=num_decoder_layers
        )
        self.x1_embedding = nn.Embedding(x1_vocab_size, d_model)
        self.x2_embedding = nn.Embedding(x2_vocab_size, d_model)
        self.fc_out = nn.Linear(d_model, x2_vocab_size)

    def forward(self, x1, x2, src_mask=None, tgt_mask=None):
        x1_emb = self.x1_embedding(x1)
        x2_emb = self.x2_embedding(x2)
        memory = self.encoder(x1_emb, src_key_padding_mask=src_mask)
        output = self.decoder(x2_emb, memory, tgt_mask=tgt_mask, memory_key_padding_mask=src_mask)
        return self.fc_out(output)

# 超参数
x1_vocab_size = 10000
x2_vocab_size = 10000
d_model = 512
nhead = 8
num_encoder_layers = 6
num_decoder_layers = 6

# 创建模型
model = MultiModalTransformer(x1_vocab_size, x2_vocab_size, d_model, nhead, num_encoder_layers, num_decoder_layers)

# 示例数据
x1 = torch.tensor([[1, 2, 3, 4, 5]])
x2 = torch.tensor([[1, 6, 7, 8, 9]])

# 生成掩码（根据需要）
def generate_square_subsequent_mask(sz):
    mask = (torch.triu(torch.ones((sz, sz))) == 1).transpose(0, 1)
    mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
    return mask

src_mask = None
tgt_mask = generate_square_subsequent_mask(x2.size(1))

# 前向传播
output = model(x1, x2, src_mask, tgt_mask)
print(output.shape)  # 输出应为 [批次大小, 目标序列长度, 目标词汇表大小]
