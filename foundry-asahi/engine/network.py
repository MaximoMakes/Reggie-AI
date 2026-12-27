"""PyTorch decoder and NumPy export adapted from the Phase 4 starter."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.checkpoint import checkpoint
    import torch.nn.functional as F
except ImportError as exc:
    raise SystemExit("PyTorch is required for train.py. Run the Foundry installer to set up the CPU version.") from exc


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.wqkv = nn.Linear(d_model, 3 * d_model)
        self.wo = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.wqkv(x).split(D, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=self.dropout if self.training else 0.).transpose(1,2).contiguous().view(B,T,D)
        return F.dropout(self.wo(y), p=self.dropout, training=self.training)


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_width: int, max_seq_len: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.w1 = nn.Linear(d_model, ff_width)
        self.w2 = nn.Linear(ff_width, d_model)
        self.dropout = dropout

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        h = F.gelu(self.w1(self.ln2(x)), approximate="tanh")
        return x + F.dropout(self.w2(h), p=self.dropout, training=self.training)


class ReggieV4Torch(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, ff_width: int, max_seq_len: int, dropout: float):
        super().__init__()
        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, ff_width, max_seq_len, dropout) for _ in range(n_layers)])
        self.lnf = nn.LayerNorm(d_model)
        self.cfg = dict(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, ff_width=ff_width, max_seq_len=max_seq_len, dropout=dropout, copy_gate=False)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for blk in self.blocks:
            x = checkpoint(blk,x,use_reentrant=False) if self.training and getattr(self,"recompute",False) else blk(x)
        hf = self.lnf(x)
        return F.linear(hf, self.wte.weight) / (self.wte.embedding_dim // 256)

