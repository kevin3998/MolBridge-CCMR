"""Compatibility alias for shared artifact hashing."""

import sys

from .. import artifact_hashing as _implementation

sys.modules[__name__] = _implementation
