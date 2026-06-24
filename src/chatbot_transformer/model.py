from __future__ import annotations

import math

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor):
        return self.embedding(x) * math.sqrt(self.embedding_dim)


class PositionalEncoding(nn.Module):
    def __init__(self, embedding_dim: int, max_len: int):
        super().__init__()
        pe = torch.zeros(max_len, embedding_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embedding_dim, 2).float() * (-math.log(10000.0) / embedding_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor):
        return x + self.pe[:, : x.size(1)]


class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        if embedding_dim % n_heads != 0:
            raise ValueError("embedding_dim must be divisible by n_heads")

        self.embedding_dim = embedding_dim
        self.n_heads = n_heads
        self.d_k = embedding_dim // n_heads
        self.w_q = nn.Linear(embedding_dim, embedding_dim)
        self.w_k = nn.Linear(embedding_dim, embedding_dim)
        self.w_v = nn.Linear(embedding_dim, embedding_dim)
        self.w_o = nn.Linear(embedding_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)
        q = self.w_q(q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = self.w_k(k).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(v).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn_weights = self.dropout(torch.softmax(scores, dim=-1))
        context = torch.matmul(attn_weights, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.embedding_dim)
        return self.w_o(context)


class PositionWiseFeedForward(nn.Module):
    def __init__(self, embedding_dim: int, ff_dim: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(embedding_dim, ff_dim)
        self.w_2 = nn.Linear(ff_dim, embedding_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(self.relu(self.w_1(x))))


class EncoderBlock(nn.Module):
    def __init__(self, embedding_dim: int, n_heads: int, ff_dim: int = 2048):
        super().__init__()
        self.attention = MultiHeadAttention(embedding_dim, n_heads)
        self.feed_forward = PositionWiseFeedForward(embedding_dim, ff_dim)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x, mask=None):
        x = self.norm1(x + self.attention(x, x, x, mask))
        x = self.norm2(x + self.feed_forward(x))
        return x


class Encoder(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, n_blocks: int, n_heads: int, max_len: int):
        super().__init__()
        self.embedding = TokenEmbedding(vocab_size, embedding_dim)
        self.positional_encoding = PositionalEncoding(embedding_dim, max_len)
        self.blocks = nn.ModuleList([EncoderBlock(embedding_dim, n_heads, embedding_dim) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(embedding_dim)

    def forward(self, x, mask=None):
        x = self.positional_encoding(self.embedding(x))
        for block in self.blocks:
            x = block(x, mask)
        return self.norm(x)


class DecoderBlock(nn.Module):
    def __init__(self, embedding_dim: int, n_heads: int, ff_dim: int = 2048):
        super().__init__()
        self.self_attention = MultiHeadAttention(embedding_dim, n_heads)
        self.cross_attention = MultiHeadAttention(embedding_dim, n_heads)
        self.feed_forward = PositionWiseFeedForward(embedding_dim, ff_dim)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.norm3 = nn.LayerNorm(embedding_dim)

    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        x = self.norm1(x + self.self_attention(x, x, x, tgt_mask))
        x = self.norm2(x + self.cross_attention(x, enc_output, enc_output, src_mask))
        x = self.norm3(x + self.feed_forward(x))
        return x


class Decoder(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, n_blocks: int, n_heads: int, max_len: int):
        super().__init__()
        self.embedding = TokenEmbedding(vocab_size, embedding_dim)
        self.positional_encoding = PositionalEncoding(embedding_dim, max_len)
        self.blocks = nn.ModuleList([DecoderBlock(embedding_dim, n_heads, embedding_dim) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(embedding_dim)

    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        x = self.positional_encoding(self.embedding(x))
        for block in self.blocks:
            x = block(x, enc_output, src_mask, tgt_mask)
        return self.norm(x)


class Transformer(nn.Module):
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, embedding_dim: int, n_blocks: int, n_heads: int, max_len: int):
        super().__init__()
        self.encoder = Encoder(src_vocab_size, embedding_dim, n_blocks, n_heads, max_len)
        self.decoder = Decoder(tgt_vocab_size, embedding_dim, n_blocks, n_heads, max_len)
        self.projection_layer = nn.Linear(embedding_dim, tgt_vocab_size)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        enc_output = self.encoder(src, src_mask)
        dec_output = self.decoder(tgt, enc_output, src_mask, tgt_mask)
        return self.projection_layer(dec_output)


def generate_square_subsequent_mask(size: int):
    mask = torch.tril(torch.ones(size, size))
    return mask.unsqueeze(0).unsqueeze(0)

