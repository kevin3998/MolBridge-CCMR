"""Deterministic assembly of roles, electrodes, amounts, and conditions."""

from .compiler import CompiledContext, compile_stage3_context
from .packet import (
    MATERIAL_SYSTEM_EXECUTION_VERSION,
    MATERIAL_SYSTEM_SCHEMA_VERSION,
    CompiledMaterialSystem,
    MaterialSystemBatch,
    assemble_stage3_material_system,
    compile_stage3_material_system,
    diagnostic_numeric_class,
)

IMPLEMENTATION_STATUS = "deterministic_material_system_packet"
SCHEMA_VERSION = MATERIAL_SYSTEM_SCHEMA_VERSION
EXECUTION_VERSION = MATERIAL_SYSTEM_EXECUTION_VERSION

__all__ = [
    "CompiledContext",
    "CompiledMaterialSystem",
    "EXECUTION_VERSION",
    "IMPLEMENTATION_STATUS",
    "MaterialSystemBatch",
    "SCHEMA_VERSION",
    "assemble_stage3_material_system",
    "compile_stage3_context",
    "compile_stage3_material_system",
    "diagnostic_numeric_class",
]
