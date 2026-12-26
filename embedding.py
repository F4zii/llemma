import torch
from torch import Tensor, nn


class Embedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, device=None, dtype=None):
        """
        num_embeddings: how many tokens in the vocabulary (e.g. 10,000)
        embedding_dim:  how many numbers per token (e.g. 512)
        """
        super().__init__()

        # The table of learned numbers: one row per token
        self.weight = nn.Parameter(
            torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype)
        )

        # Random start: mean 0, spread 1, nothing beyond +-3
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: Tensor) -> Tensor:
        """(batch, sequence) of IDs  ->  one row of the table per ID"""
        return self.weight[token_ids]
