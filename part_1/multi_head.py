import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from attn_mask import causal_mask

class MultiHeadSelfAttention(nn.Module):
    """1.4 Multi-head attention with explicit shape tracing.

    Dimensions (before masking):
      x:      (B, T, d_model)
      qkv:    (B, T, 3*d_model)
      view→   (B, T, 3, n_head, d_head)   where d_head = d_model // n_head
      split→  q,k,v each (B, T, n_head, d_head)
      swap→   (B, n_head, T, d_head)
      scores: (B, n_head, T, T) = q @ k^T / sqrt(d_head)
      weights:(B, n_head, T, T) = softmax(scores)
      ctx:    (B, n_head, T, d_head) = weights @ v
      merge:  (B, T, n_head*d_head) = (B, T, d_model)
    """
    def __init__(self, d_model: int, n_head: int, dropout: float = 0.0, trace_shapes: bool = True):
        super().__init__()
        assert d_model % n_head == 0, "d_model must be divisible by n_head"
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False) # not 3 linear layers for each QKV but 1 linear layer for all 3 QKV, which is more efficient 
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.trace_shapes = trace_shapes

    def forward(self, x: torch.Tensor):  # (B,T,d_model)
        B, T, C = x.shape
        qkv = self.qkv(x)                          # (B,T,3*C)
        qkv = qkv.view(B, T, 3, self.n_head, self.d_head)  # (B,T,3,heads,dim)
        if self.trace_shapes:
            print("qkv view:", qkv.shape)
        q, k, v = qkv.unbind(dim=2)               # each: (B,T,heads,dim)
        q = q.transpose(1, 2)                      # (B,heads,T,dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.trace_shapes:
            print("q:", q.shape, "k:", k.shape, "v:", v.shape)

        scale = 1.0 / math.sqrt(self.d_head)
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B,heads,T,T)
        mask = causal_mask(T, device=x.device)
        attn = attn.masked_fill(mask, float('-inf'))
        w = F.softmax(attn, dim=-1)
        w = self.dropout(w)
        ctx = torch.matmul(w, v)                  # (B,heads,T,dim)
        if self.trace_shapes:
            print("weights:", w.shape, "ctx:", ctx.shape)
        out = ctx.transpose(1, 2).contiguous().view(B, T, C)  # (B,T,d_model)
        out = self.proj(out)
        if self.trace_shapes:
            print("out:", out.shape)
        return out, w

'''
Scaled Dot-Product Attention:
-----------------------------
Attention scores are calculated using the dot product of Query (Q)
and Key (K):

    scores = Q @ K.T

Why divide by sqrt(d_k)?
-------------------------
Assume:
    - Query and Key components have mean = 0.
    - Query and Key components have variance = 1.
    - Their components are independent.

The dot product is:

    Q.K = q1*k1 + q2*k2 + ... + q_dk*k_dk

Since the variance of each product (qi * ki) is 1,
and the products are independent:

    Var(Q.K) = d_k

Therefore:

    Standard Deviation(Q.K) = sqrt(d_k)

As d_k increases, the magnitude and variance of attention
scores increase.

Why is this a problem?
----------------------
Softmax converts attention scores into probabilities.

Very large scores can make Softmax excessively peaked,
causing one token to dominate the attention distribution.

This can lead to very small gradients in saturated regions,
making learning difficult.

Solution:
---------
Divide the dot-product scores by sqrt(d_k):

    scores = (Q @ K.T) / sqrt(d_k)

Using Var(aX) = a^2 * Var(X):

    Var(Q.K / sqrt(d_k))
        = (1 / d_k) * d_k
        = 1

Thus, scaling keeps the variance approximately constant,
regardless of the key/query dimensionality.

Important:
----------
d_k is the dimension of the Key/Query vector for EACH attention
head, not the sequence length or number of attention heads.

The scaling is performed BEFORE Softmax.
'''