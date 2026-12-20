from __future__ import annotations

from torch import nn


class BaseMolecularEncoder(nn.Module):
    def forward(self, batch):
        raise NotImplementedError
