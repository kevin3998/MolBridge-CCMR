"""Zero-tolerance gates for deterministic Stage 3 material-system packets."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Mapping, Sequence

import torch

from .packet import (
    AMOUNT_BASIS_IDS,
    CELL_TYPE_IDS,
    CONDITION_FIELDS,
    ELECTRODE_MATERIAL_IDS,
    ELECTRODE_ROLE_IDS,
    MATERIAL_SYSTEM_EXECUTION_VERSION,
    MAX_MOLECULAR_COMPONENTS,
    ROLE_IDS,
    STATUS_IDS,
    CompiledMaterialSystem,
    MaterialSystemBatch,
    diagnostic_numeric_class,
)
from .tensor_hashing import tensor_content_sha256


TERMINAL_STATES = (
    "material_system_v1_pass",
    "material_binding_blocked",
    "electrode_topology_blocked",
    "interface_integrity_blocked",
    "diagnostic_invalid",
)


def _candidate_retrieval(batch: MaterialSystemBatch) -> float:
    rows = torch.stack(
        [
            batch.molecular_component_tokens[index, int(batch.candidate_indices[index])]
            .float()
            .flatten()
            for index in range(batch.molecular_component_tokens.shape[0])
        ]
    )
    normalized = torch.nn.functional.normalize(rows, dim=1)
    similarity = normalized @ normalized.T
    return float((similarity.argmax(dim=1) == torch.arange(rows.shape[0], device=rows.device)).float().mean())


def evaluate_material_system_batch(
    batch: MaterialSystemBatch,
    compiled_systems: Sequence[CompiledMaterialSystem],
    *,
    repeated_batch: MaterialSystemBatch | None = None,
    artifact_type: str = "stage3_v1_material_interface_report",
) -> dict[str, Any]:
    count = len(compiled_systems)
    shapes_pass = (
        batch.molecular_component_tokens.shape == (count, 6, 16, 5120)
        and batch.molecular_component_mask.shape == (count, 6)
        and batch.condition_values.shape == (count, 7)
        and batch.electrode_material_ids.shape == (count, 2)
    )
    finite_pass = all(
        bool(torch.isfinite(value).all())
        for value in (
            batch.molecular_component_tokens,
            batch.component_amount_values,
            batch.condition_values,
        )
    )
    binding_pass = True
    topology_pass = True
    conditions_pass = True
    bins_pass = True
    packet_hash_pass = True
    candidate_last_pass = True
    ionic_species_pass = True
    for batch_index, compiled in enumerate(compiled_systems):
        components = compiled.canonical["molecular_components"]
        valid_count = len(components)
        candidate_index = int(batch.candidate_indices[batch_index])
        candidate_last_pass &= candidate_index == valid_count - 1
        candidate_last_pass &= ROLE_IDS["candidate_additive"] == int(
            batch.molecular_role_ids[batch_index, candidate_index]
        )
        binding_pass &= tuple(row["component_sha256"] for row in components) == batch.component_identities[batch_index]
        binding_pass &= bool(batch.molecular_component_mask[batch_index, :valid_count].all())
        binding_pass &= not bool(batch.molecular_component_mask[batch_index, valid_count:].any())
        for index, component in enumerate(components):
            binding_pass &= int(batch.molecular_role_ids[batch_index, index]) == ROLE_IDS[component["role"]]
            amount = component["amount"]
            binding_pass &= int(batch.component_amount_status_ids[batch_index, index]) == STATUS_IDS[amount["status"]]
            binding_pass &= int(batch.component_amount_basis_ids[batch_index, index]) == AMOUNT_BASIS_IDS[amount["basis"]]
            expected = (
                torch.tensor(float(Decimal(amount["value"])), dtype=torch.float32).item()
                if amount["status"] == "observed"
                else 0.0
            )
            binding_pass &= float(batch.component_amount_values[batch_index, index]) == expected
            packet_hash_pass &= tensor_content_sha256(
                batch.molecular_component_tokens[batch_index, index]
            ) == batch.component_packet_sha256s[batch_index][index]
        cell = compiled.canonical["cell"]
        ionic_species_pass &= compiled.canonical["ionic_species"] == (
            {"element": "Li", "formal_charge": 1, "stoichiometry": 1},
        )
        ionic_species_pass &= compiled.canonical["salt_relation"]["anion_formal_charge"] == -1
        ionic_species_pass &= compiled.canonical["salt_relation"]["anion_stoichiometry"] == 1
        topology_pass &= int(batch.cell_type_ids[batch_index]) == CELL_TYPE_IDS[cell["type"]]
        for index, electrode in enumerate(cell["electrodes"]):
            topology_pass &= int(batch.electrode_material_ids[batch_index, index]) == ELECTRODE_MATERIAL_IDS[electrode["material"]]
            topology_pass &= int(batch.electrode_role_ids[batch_index, index]) == ELECTRODE_ROLE_IDS[electrode["role"]]
        for index, condition in enumerate(compiled.canonical["conditions"]):
            conditions_pass &= condition["field"] == CONDITION_FIELDS[index]
            conditions_pass &= int(batch.condition_status_ids[batch_index, index]) == STATUS_IDS[condition["status"]]
            expected = (
                torch.tensor(
                    float(Decimal(condition["value"])), dtype=torch.float32
                ).item()
                if condition["status"] == "observed"
                else 0.0
            )
            conditions_pass &= float(batch.condition_values[batch_index, index]) == expected
        by_role = {row["role"]: row for row in components}
        dme = by_role["solvent"]["amount"]
        if dme["status"] == "observed":
            bins_pass &= diagnostic_numeric_class(
                "dme_fraction", {"status": "observed", "value": dme["value"]}
            ) in {"low", "medium", "high"}
    retrieval = _candidate_retrieval(batch)
    repeat_pass = True
    if repeated_batch is not None:
        repeat_pass = (
            torch.equal(batch.molecular_component_tokens, repeated_batch.molecular_component_tokens)
            and torch.equal(batch.molecular_component_mask, repeated_batch.molecular_component_mask)
            and torch.equal(batch.molecular_role_ids, repeated_batch.molecular_role_ids)
            and torch.equal(batch.condition_values, repeated_batch.condition_values)
            and batch.material_system_hashes == repeated_batch.material_system_hashes
        )
    gates = {
        "shape_pass": bool(shapes_pass),
        "finite_pass": bool(finite_pass),
        "material_binding_pass": bool(binding_pass),
        "packet_content_hash_pass": bool(packet_hash_pass),
        "candidate_unique_last_pass": bool(candidate_last_pass),
        "candidate_identity_retrieval_pass": retrieval == 1.0,
        "electrode_topology_pass": bool(topology_pass),
        "ionic_species_stoichiometry_pass": bool(ionic_species_pass),
        "numeric_transport_pass": bool(conditions_pass),
        "diagnostic_bin_pass": bool(bins_pass),
        "repeat_zero_ulp_pass": bool(repeat_pass),
        "chemdfm_loaded": False,
        "trainable_parameters": 0,
        "optimizer_present": False,
        "backward_executed": False,
    }
    all_pass = all(
        value is True
        for key, value in gates.items()
        if key.endswith("_pass")
    ) and gates["chemdfm_loaded"] is False
    state = "material_system_v1_pass"
    if not (shapes_pass and finite_pass and packet_hash_pass and repeat_pass):
        state = "interface_integrity_blocked"
    elif not (binding_pass and candidate_last_pass and retrieval == 1.0):
        state = "material_binding_blocked"
    elif not topology_pass:
        state = "electrode_topology_blocked"
    elif not (conditions_pass and bins_pass):
        state = "diagnostic_invalid"
    return {
        "schema_version": 2,
        "execution_version": MATERIAL_SYSTEM_EXECUTION_VERSION,
        "artifact_type": artifact_type,
        "record_count": count,
        "candidate_identity_retrieval_point": retrieval,
        "gates": gates,
        "all_gates_pass": all_pass and state == "material_system_v1_pass",
        "state": state,
    }
