import math

import torch
from torch import Tensor, nn


class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, device=None, dtype=None):
        """
        in_features:  how many numbers go in (e.g. 512)
        out_features: how many numbers come out (e.g. 1344)
        """
        super().__init__()

        shape = (out_features, in_features)
        self.weight = nn.Parameter(torch.empty(shape, device=device, dtype=dtype))

        # Random start: the bigger the layer, the smaller the numbers
        std = math.sqrt(2 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: Tensor) -> Tensor:
        """(..., in_features)  ->  (..., out_features)"""
        return x @ self.weight.T