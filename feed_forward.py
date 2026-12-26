import torch
from torch import Tensor, nn

from cs336_basics.linear import Linear


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        # Switches: how relevant is each question to the token? (SiLU then silences the negatives)
        # e.g. for "drove": 'cooking' is negative, 'driving' is positive
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        # Turns the filtered advice back into a token-sized update
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        # Advice: what each question would contribute, scaled by its switch from w1
        # This is kinda like the value matrix in self attention
        # Note: this looks on the original token, not the output of w1
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        """(..., d_model)  ->  (..., d_model)"""
        # is this question relevant to the token?
        switches = self.w1(x)

        # Silence the negatives with SiLU (strong "no" disappear)
        switches *= torch.sigmoid(switches)

        # How strongly each question pushes the token?
        push_values = self.w3(x)

        # This isn't a matrix multiplication, we need (push_value * switch) foreach one
        silenced = push_values * switches

        # Turn the pushes into one token-sized update (e.g. towards "pasta")
        return self.w2(silenced)
