import torch
from torch import Tensor

from cs336_basics.softmax import softmax


def scaled_dot_product_attention(Q: Tensor, K: Tensor, V: Tensor, mask: Tensor | None = None) -> Tensor:
    """
    Q:    (..., queries, d_k)
    K:    (..., keys, d_k)
    V:    (..., keys, d_v)
    mask: (..., queries, keys), True = may listen, False = may not
    returns (..., queries, d_v)
    """
    # Compare: how well does each query match each key? One row per query
    scores = Q @ K.transpose(-2, -1)

    # Longer lists give bigger scores, so bring them back to a sensible size
    d_k = K.shape[-1]
    scores = scores / d_k**0.5

    # Mask: -inf becomes exactly 0% after softmax
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))

    # Each row becomes percentages: how much this query listens to each key
    weights = softmax(scores, dim=-1)

    # Blend: each query takes that share of every value
    return weights @ V
