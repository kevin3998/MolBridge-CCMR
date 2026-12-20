"""Compatibility alias for :mod:`molbridge.stage1b.v2_factory`."""

import sys

from .stage1b import v2_factory as _implementation

sys.modules[__name__] = _implementation
