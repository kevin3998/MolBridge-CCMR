"""Versioned identifiers shared by Stage 2 artifacts."""

BACKEND_ID = "chemdfm_v2_14b"
STAGE2_SCHEMA_VERSION = 2
EXECUTION_VERSION = "route_b_stage2_adapter_only_prep_v2"
FACT_REGISTRY_VERSION = "structure_facts_v1"
TRAIN_TEMPLATE_VERSION = "train_templates_v1"
EVALUATION_TEMPLATE_VERSION = "evaluation_templates_v1"
PARSER_VERSION = "deterministic_parser_v2"
FIXED_DATA_SEED = 20260716
BOOTSTRAP_SEED = 20260716
REGISTERED_TRAINING_SEEDS = (17, 23, 42)

# Version-isolated contract for future targeted-caption task plans.  The
# historical prep/v3 constants above remain unchanged so frozen artifacts are
# never silently reinterpreted as targeted-caption data.
TARGETED_CAPTION_SCHEMA_VERSION = 4
TARGETED_CAPTION_EXECUTION_VERSION = (
    "route_b_stage2_seed42_adapter_only_targeted_caption_v1"
)
TARGETED_TRAIN_TEMPLATE_VERSION = "train_templates_v2"
TARGETED_EVALUATION_TEMPLATE_VERSION = "evaluation_templates_v2"

# Version-isolated contract for the targeted-facts activation.  Legacy
# constants above intentionally remain available only to their historical
# loaders; v5 formal entry points compare these exact identities.
TARGETED_FACTS_SCHEMA_VERSION = 5
TARGETED_FACTS_EXECUTION_VERSION = (
    "route_b_stage2_seed42_adapter_only_targeted_facts_v1"
)
TARGETED_FACTS_TRAIN_TEMPLATE_VERSION = "train_templates_v3"
TARGETED_FACTS_EVALUATION_TEMPLATE_VERSION = "evaluation_templates_v3"

# Version-isolated contract for the structured-facts adapter activation.  The v3,
# v4, v5, and v6 branches remain immutable; schema 7 artifacts cannot be
# interpreted by their historical loaders.
STRUCTURED_FACTS_SCHEMA_VERSION = 7
STRUCTURED_FACTS_EXECUTION_VERSION = (
    "route_b_stage2_seed42_adapter_only_structured_facts_output_contract_v3"
)
STRUCTURED_FACTS_TRAIN_TEMPLATE_VERSION = "train_templates_v6"
STRUCTURED_FACTS_EVALUATION_TEMPLATE_VERSION = "evaluation_templates_v6"
STRUCTURED_FACTS_PARSER_CONTRACT_VERSION = "deterministic_parser_v3"
STRUCTURED_FACTS_ADAPTER_ARCHITECTURE_VERSION = "molecular_adapter_depth0_v1"
STRUCTURED_FACTS_CAPTION_REGISTRY_VERSION = "qualitative_caption_facts_v1"
STRUCTURED_FACTS_PREFERENCE_CONTRACT_VERSION = "native_preference_answer_v1"
STRUCTURED_FACTS_SYSTEM_PROMPT_VERSION = "compact_molecular_representation_anchor_v2"
STRUCTURED_FACTS_OUTPUT_CONTRACT_VERSION = "compact_exact_short_answer_v2"

# Final Stage 2 adapter release.  The descriptor sidecar is an output-only numeric
# route attached to the selected schema-7 language checkpoint; it does not
# alter the canonical [16, 5120] molecular interface used by Stage 3.
STAGE2_FINAL_EXECUTION_VERSION = "stage2_structure_language_adapter"
STAGE2_FINAL_DESCRIPTOR_SIDECAR_VERSION = "descriptor_sidecar_v1"
