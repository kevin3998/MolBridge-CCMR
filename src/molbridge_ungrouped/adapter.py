"""Shared token-wise adapter; no predefined molecular level embeddings."""
import torch
from torch import nn


class MolecularAdapter(nn.Module):
    def __init__(self, *, input_dim=768, bottleneck_dim=2048, output_dim=2048,
                 dropout=0.1, mixer_depth=0):
        super().__init__()
        if (input_dim, bottleneck_dim, output_dim, mixer_depth) != (768, 2048, 2048, 0):
            raise ValueError('Ungrouped Intern-S2 adapter requires 768/2048/2048, depth 0')
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.mixer_depth = mixer_depth
        self.input_norm = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, bottleneck_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(bottleneck_dim, output_dim)
        self.output_norm = nn.LayerNorm(output_dim)

    def forward(self, molecular_tokens, *, level_ids=None):
        if molecular_tokens.ndim != 3 or molecular_tokens.shape[1:] != (16, 768):
            raise ValueError('Expected molecular tokens [B,16,768]')
        if level_ids is not None:
            raise ValueError('Ungrouped packets do not carry level IDs')
        return self.output_norm(self.fc2(self.dropout(self.activation(self.fc1(self.input_norm(molecular_tokens))))))


def build_structured_molecular_adapter(*, seed=42, **kwargs):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        adapter = MolecularAdapter(**kwargs)
    return adapter
