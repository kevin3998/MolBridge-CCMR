"""Compatibility alias for :mod:`molbridge.stage1a.graph_builder`."""

import sys

from .stage1a import graph_builder as _implementation

sys.modules[__name__] = _implementation
