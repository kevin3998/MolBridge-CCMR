"""Frozen-LLM contextual semantic readout and candidate ordering."""

from .contextual_counterfactual import (
    EXECUTION_VERSION,
    LAYOUT_SHA256,
    SemanticAssessment,
    SemanticQuery,
    Stage4InputBuilder,
    run_contextual_counterfactual_readout,
    validate_stage4_material_inputs,
)

IMPLEMENTATION_STATUS = "contextual_counterfactual_readout_v0"

__all__ = [
    "EXECUTION_VERSION",
    "IMPLEMENTATION_STATUS",
    "LAYOUT_SHA256",
    "SemanticAssessment",
    "SemanticQuery",
    "Stage4InputBuilder",
    "run_contextual_counterfactual_readout",
    "validate_stage4_material_inputs",
]
