import torch
from torch import Tensor


def softmax(x: Tensor, dim: int) -> Tensor:
    """Turns the scores along `dim` into probabilities. Same shape out as in."""
    max_score = x.amax(dim=dim, keepdim=True)
    new_x = x - max_score
    new_x = torch.exp(new_x)
    total = new_x.sum(dim=dim, keepdim=True)
    return new_x / total
