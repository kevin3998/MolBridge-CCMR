"""Compatibility alias for :mod:`molbridge.stage1a.graph_encoder`."""

import sys

from .stage1a import graph_encoder as _implementation

sys.modules[__name__] = _implementation
