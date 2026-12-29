import math
import torch
from torch import nn


class MedicalTransformer(nn.Module):
    def __init__(self, vocab_size, width=32, heads=2, dropout=0.1, max_len=48):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=0)

        p = torch.arange(max_len).unsqueeze(1)
        angles = p / (10000 ** (torch.arange(0, width, 2) / width))
        pe = torch.zeros(max_len, width)
        pe[:, 0::2] = angles.sin()
        pe[:, 1::2] = angles.cos()
        self.register_buffer("position", pe)

        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, 2 * width), nn.ReLU(), nn.Linear(2 * width, width)
        )
        self.norm2 = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(width, 7)

    def forward(self, tokens):
        padding = tokens.eq(0)
        x = self.embedding(tokens) * math.sqrt(self.embedding.embedding_dim)
        x = self.dropout(x + self.position[:tokens.size(1)])

        context, _ = self.attention(x, x, x, key_padding_mask=padding, need_weights=False)
        x = self.norm1(x + self.dropout(context))
        x = self.norm2(x + self.dropout(self.feed_forward(x)))

        real = (~padding).unsqueeze(-1)
        sentence = (x * real).sum(1) / real.sum(1)
        return self.classifier(sentence)
