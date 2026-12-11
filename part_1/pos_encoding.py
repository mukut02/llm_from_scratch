"""1.1 Positional encodings (absolute learned + sinusoidal)."""
import math
import torch
import torch.nn as nn

class LearnedPositionalEncoding(nn.Module):
    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        self.emb = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor):
        # x: (B, T, d_model) — we only need its T and device
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device)
        pos_emb = self.emb(pos)  # (T, d_model)
        return x + pos_emb.unsqueeze(0)  # broadcast over batch

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)  # (max_len, d_model)

    def forward(self, x: torch.Tensor):
        B, T, _ = x.shape
        return x + self.pe[:T].unsqueeze(0)

'''
WHY POSITIONAL ENCODING IS NEEDED IN TRANSFORMERS
=================================================

Self-attention calculates relationships between tokens but does
not inherently understand their original sequence order.

Without positional information, self-attention is
PERMUTATION-EQUIVARIANT:

    Rearranging input tokens rearranges their corresponding
    outputs, but the model does not inherently understand
    the change in word order.

Example:
    "Dog bites man"
    "Man bites dog"

Both sentences contain the same words, but their meanings
are different because the word order changes.

SOLUTION: POSITIONAL ENCODING
-----------------------------
Positional encoding injects information about the position
of each token into its representation.

    Position 0 -> First token
    Position 1 -> Second token
    Position 2 -> Third token

KEY TAKEAWAY:
-------------
Positional encoding enables Transformers to understand not
only WHAT the tokens are, but also WHERE they occur in
the sequence.
'''