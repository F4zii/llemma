import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        """
        d_model: how many numbers per token (e.g. 512)
        eps:     a tiny number that prevents dividing by zero
        """
        super().__init__()
        self.eps = eps
        self.d_model = d_model

        # One learned "volume knob" per number, all starting at 1 (no change)
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: Tensor) -> Tensor:
        """(..., d_model)  ->  same shape, each token's vector rescaled"""
        # Squaring can overflow in low precision, so compute in float32
        in_dtype = x.dtype
        x = x.to(torch.float32)

        # RMS: one number per token, the typical size of its vector
        mean_square = x.pow(2).mean(dim=-1, keepdim=True)
        rms = torch.sqrt(mean_square + self.eps)

        # Norm: bring every vector to the same size, then apply the learned gain
        result = x / rms * self.weight

        return result.to(in_dtype)
