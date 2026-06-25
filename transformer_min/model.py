"""A minimal, self-contained Transformer faithful to
"Attention Is All You Need" (Vaswani et al., 2017, arXiv:1706.03762).

Implements the exact mechanisms described in the paper:
  - Scaled dot-product attention            (Sec 3.2.1, Eq. 1)
  - Multi-head attention                    (Sec 3.2.2)
  - Position-wise feed-forward networks      (Sec 3.3)
  - Sinusoidal positional encoding           (Sec 3.5)
  - Encoder-decoder stack with residual      (Sec 3.1)
    connections + layer normalization
  - Shared source/target embedding scaling   (Sec 3.4)

No recurrence, no convolution: the model relies entirely on attention.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(query, key, value, mask=None):
    """Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V   (Eq. 1)."""
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    return torch.matmul(attn, value), attn


class MultiHeadAttention(nn.Module):
    """Multi-head attention (Sec 3.2.2)."""

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        b = query.size(0)
        if mask is not None:
            mask = mask.unsqueeze(1)  # broadcast over heads

        def split(x, lin):
            return lin(x).view(b, -1, self.n_heads, self.d_k).transpose(1, 2)

        q, k, v = split(query, self.w_q), split(key, self.w_k), split(value, self.w_v)
        x, _ = scaled_dot_product_attention(q, k, v, mask)
        x = x.transpose(1, 2).contiguous().view(b, -1, self.n_heads * self.d_k)
        return self.w_o(self.dropout(x))


class PositionwiseFeedForward(nn.Module):
    """FFN(x) = max(0, xW1+b1)W2+b2   (Sec 3.3)."""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Sec 3.5)."""

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class SublayerConnection(nn.Module):
    """Residual connection + layer norm (Sec 3.1). Post-norm as in the paper."""

    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return self.norm(x + self.dropout(sublayer(x)))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.sub = nn.ModuleList([SublayerConnection(d_model, dropout) for _ in range(2)])

    def forward(self, x, mask):
        x = self.sub[0](x, lambda y: self.self_attn(y, y, y, mask))
        return self.sub[1](x, self.ffn)


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.sub = nn.ModuleList([SublayerConnection(d_model, dropout) for _ in range(3)])

    def forward(self, x, mem, src_mask, tgt_mask):
        x = self.sub[0](x, lambda y: self.self_attn(y, y, y, tgt_mask))
        x = self.sub[1](x, lambda y: self.cross_attn(y, mem, mem, src_mask))
        return self.sub[2](x, self.ffn)


class Transformer(nn.Module):
    def __init__(self, vocab, d_model=128, n_heads=8, d_ff=512, n_layers=2, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab, d_model)
        self.pos = PositionalEncoding(d_model, dropout)
        self.encoder = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.decoder = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.enc_norm = nn.LayerNorm(d_model)
        self.dec_norm = nn.LayerNorm(d_model)
        self.generator = nn.Linear(d_model, vocab)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def embed_scaled(self, x):
        # Multiply embeddings by sqrt(d_model)  (Sec 3.4)
        return self.pos(self.embed(x) * math.sqrt(self.d_model))

    def encode(self, src, src_mask):
        x = self.embed_scaled(src)
        for layer in self.encoder:
            x = layer(x, src_mask)
        return self.enc_norm(x)

    def decode(self, tgt, mem, src_mask, tgt_mask):
        x = self.embed_scaled(tgt)
        for layer in self.decoder:
            x = layer(x, mem, src_mask, tgt_mask)
        return self.dec_norm(x)

    def forward(self, src, tgt, src_mask, tgt_mask):
        mem = self.encode(src, src_mask)
        out = self.decode(tgt, mem, src_mask, tgt_mask)
        return self.generator(out)


def subsequent_mask(size):
    """Lower-triangular mask preventing attention to future positions (Sec 3.2.3)."""
    return torch.tril(torch.ones(1, size, size)).long()
