"""Backend-specific mapping from molecular packets into an LLM hidden space."""

from .adapter import (
    CHEMDFM_NATIVE_MEAN_TOKEN_NORM,
    CHEMDFM_NATIVE_SCALE_OUTPUT,
    LEGACY_UNIT_VARIANCE_OUTPUT,
    MolecularAdapter,
    build_structured_molecular_adapter,
    initialize_structured_molecular_adapter,
)
from .schemas import BACKEND_ID, EXECUTION_VERSION, STAGE2_SCHEMA_VERSION

IMPLEMENTATION_STATUS = "frozen_backend_alignment"

__all__ = [
    "BACKEND_ID",
    "CHEMDFM_NATIVE_MEAN_TOKEN_NORM",
    "CHEMDFM_NATIVE_SCALE_OUTPUT",
    "EXECUTION_VERSION",
    "IMPLEMENTATION_STATUS",
    "LEGACY_UNIT_VARIANCE_OUTPUT",
    "MolecularAdapter",
    "STAGE2_SCHEMA_VERSION",
    "build_structured_molecular_adapter",
    "initialize_structured_molecular_adapter",
]
