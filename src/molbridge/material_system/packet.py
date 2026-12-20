"""Deterministic Stage 3 v1 material-system assembly.

The canonical runtime preserves frozen Stage 2 molecular packets and binds them to
explicit electrolyte roles, electrode topology, and exact numeric conditions.
It deliberately does not load ChemDFM or manufacture a context-conditioned
candidate hidden state.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor, nn

from ..artifact_hashing import canonical_json_bytes, canonical_json_sha256, is_sha256
from .artifacts import PARENT_CHECKPOINT_MANIFEST_SHA256
from .compiler import CompiledContext, NCM811_COMPOSITION
from .tensor_hashing import tensor_content_sha256


MATERIAL_SYSTEM_EXECUTION_VERSION = "route_b_stage3_material_system_packet_v1"
MATERIAL_SYSTEM_SCHEMA_VERSION = 2
MAX_MOLECULAR_COMPONENTS = 6
MOLECULAR_SLOTS = 16
STAGE1B_WIDTH = 768
STAGE2_WIDTH = 5120

MOLECULAR_ROLES = (
    "pad",
    "solvent",
    "diluent",
    "background_additive",
    "salt_anion",
    "candidate_additive",
)
ROLE_IDS = {value: index for index, value in enumerate(MOLECULAR_ROLES)}
ROLE_ORDER = {value: index for index, value in enumerate(MOLECULAR_ROLES[1:])}
IDENTITY_DOMAINS = ("pad", "registered_context_structure", "fitting_molecule")
IDENTITY_DOMAIN_IDS = {value: index for index, value in enumerate(IDENTITY_DOMAINS)}
# Preserve all V1 IDs and its schema hash; formal candidates use a new contract.
IDENTITY_DOMAIN_IDS["formal_candidate"] = len(IDENTITY_DOMAINS)

AMOUNT_BASES = (
    "none",
    "mole_fraction",
    "mass_fraction",
    "volume_fraction",
    "wt_percent",
)
AMOUNT_BASIS_IDS = {value: index for index, value in enumerate(AMOUNT_BASES)}
STATUSES = ("observed", "not_provided", "not_applicable")
STATUS_IDS = {value: index for index, value in enumerate(STATUSES)}

CELL_TYPES = ("li_cu", "li_li", "full_cell")
CELL_TYPE_IDS = {value: index for index, value in enumerate(CELL_TYPES)}
ELECTRODE_MATERIALS = (
    "pad",
    "li_metal",
    "cu_metal",
    "ncm811",
)
ELECTRODE_MATERIAL_IDS = {
    value: index for index, value in enumerate(ELECTRODE_MATERIALS)
}
ELECTRODE_ROLES = (
    "pad",
    "working",
    "counter_reference",
    "positive",
    "negative",
)
ELECTRODE_ROLE_IDS = {value: index for index, value in enumerate(ELECTRODE_ROLES)}

CONDITION_FIELDS = (
    "salt_concentration",
    "candidate_dosage",
    "temperature",
    "lower_voltage",
    "upper_voltage",
    "current_density",
    "c_rate",
)
CONDITION_KIND_IDS = {value: index for index, value in enumerate(CONDITION_FIELDS)}

MATERIAL_CAPABILITY = {
    "material_identity_preserved": True,
    "material_role_binding_validated": True,
    "electrode_topology_validated": True,
    "numeric_conditions_transported": True,
    "numeric_condition_effect_validated": False,
    "context_conditioned_hidden_supported": False,
    "performance_prediction_validated": False,
    "ranking_supported": False,
    "descriptor_consumed": False,
    "stage2_quality_gate": "blocked",
}

MOLECULAR_ROLE_REGISTRY = {
    "roles": MOLECULAR_ROLES,
    "required_registered_identities": {
        "dme": "solvent",
        "tte": "diluent",
        "fsi_anion": "salt_anion",
    },
    "candidate_identity_domain": "fitting_molecule",
    "candidate_role": "candidate_additive",
    "candidate_count": 1,
    "candidate_last": True,
    "role_inference_from_structure": False,
}
MOLECULAR_ROLE_REGISTRY_SHA256 = canonical_json_sha256(MOLECULAR_ROLE_REGISTRY)

ELECTRODE_REGISTRY = {
    "materials": {
        "li_metal": {"formula": "Li", "material_class": "metal"},
        "cu_metal": {"formula": "Cu", "material_class": "metal"},
        "ncm811": {
            "formula": NCM811_COMPOSITION,
            "material_class": "layered_oxide",
        },
    },
    "topologies": {
        "li_cu": (
            {"material": "cu_metal", "role": "working"},
            {"material": "li_metal", "role": "counter_reference"},
        ),
        "li_li": (
            {"material": "li_metal", "role": "working"},
            {"material": "li_metal", "role": "counter_reference"},
        ),
        "full_cell": (
            {"material": "ncm811", "role": "positive"},
            {"material": "li_metal", "role": "negative"},
        ),
    },
}
ELECTRODE_REGISTRY_SHA256 = canonical_json_sha256(ELECTRODE_REGISTRY)

NUMERIC_DIAGNOSTIC_RANGES = {
    "dme_fraction": ("0.20", "0.50"),
    "salt_concentration": ("0.5", "2.0"),
    "candidate_dosage": ("0.5", "2.0"),
    "temperature": ("273.15", "333.15"),
    "li_cu_upper_voltage": ("0.5", "1.5"),
    "current_density": ("0.5", "2.0"),
    "full_cell_c_rate": ("0.2", "1.0"),
}
NUMERIC_DIAGNOSTIC_SCHEMA = {
    "fields": NUMERIC_DIAGNOSTIC_RANGES,
    "classes": ("low", "medium", "high"),
    "algorithm": "exact_decimal_equal_thirds_left_closed_v1",
    "model_input": False,
}
NUMERIC_DIAGNOSTIC_SCHEMA_SHA256 = canonical_json_sha256(
    NUMERIC_DIAGNOSTIC_SCHEMA
)

MATERIAL_SYSTEM_SCHEMA = {
    "schema_version": MATERIAL_SYSTEM_SCHEMA_VERSION,
    "execution_version": MATERIAL_SYSTEM_EXECUTION_VERSION,
    "max_molecular_components": MAX_MOLECULAR_COMPONENTS,
    "molecular_roles": MOLECULAR_ROLES,
    "identity_domains": IDENTITY_DOMAINS,
    "amount_bases": AMOUNT_BASES,
    "statuses": STATUSES,
    "cell_types": CELL_TYPES,
    "electrode_materials": ELECTRODE_MATERIALS,
    "electrode_roles": ELECTRODE_ROLES,
    "condition_fields": CONDITION_FIELDS,
    "molecular_packet_shape": (MOLECULAR_SLOTS, STAGE2_WIDTH),
    "molecular_packet_source": "frozen_stage2_adapter_direct",
    "conditioned_hidden_supported": False,
}
MATERIAL_SYSTEM_SCHEMA_SHA256 = canonical_json_sha256(MATERIAL_SYSTEM_SCHEMA)
FORMAL_MATERIAL_SYSTEM_EXECUTION_VERSION = "molbridge_material_system_formal_v1"
FORMAL_MATERIAL_SYSTEM_SCHEMA = {
    **MATERIAL_SYSTEM_SCHEMA,
    "schema_version": 3,
    "execution_version": FORMAL_MATERIAL_SYSTEM_EXECUTION_VERSION,
    "identity_domains": (*IDENTITY_DOMAINS, "formal_candidate"),
}
FORMAL_MATERIAL_SYSTEM_SCHEMA_SHA256 = canonical_json_sha256(FORMAL_MATERIAL_SYSTEM_SCHEMA)


def _component_id(identity_domain: str, source_identity_sha256: str) -> str:
    if identity_domain not in IDENTITY_DOMAIN_IDS or identity_domain == "pad":
        raise ValueError("molecular component identity domain is invalid")
    if not is_sha256(source_identity_sha256):
        raise ValueError("molecular component source identity is invalid")
    return canonical_json_sha256(
        {
            "identity_domain": identity_domain,
            "source_identity_sha256": source_identity_sha256.lower(),
        }
    )


def registered_material_identities(
    registry: Mapping[str, Any],
) -> dict[str, str]:
    """Validate the historical structure registry without exposing its names."""

    rows = registry.get("identities")
    if not isinstance(rows, list):
        raise ValueError("context identity registry is invalid")
    by_id: dict[str, str] = {}
    by_role: dict[str, str] = {}
    expected = MOLECULAR_ROLE_REGISTRY["required_registered_identities"]
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("context identity registry row is invalid")
        identity = str(row.get("identity_id"))
        artifact = str(row.get("artifact_sha256"))
        role = str(row.get("formal_role"))
        if identity in expected:
            if role != expected[identity] or not is_sha256(artifact):
                raise ValueError("registered material identity-role binding is invalid")
            if identity in by_id or role in by_role:
                raise ValueError("registered material identity-role binding is duplicated")
            by_id[identity] = artifact.lower()
            by_role[role] = artifact.lower()
    if set(by_id) != set(expected):
        raise ValueError("registered material identities are incomplete")
    return by_role


def _amount_payload(value: Mapping[str, Any] | None, *, candidate: bool = False) -> dict[str, Any]:
    if value is None:
        return {"status": "not_applicable", "basis": "none"}
    status = str(value.get("status"))
    if status not in STATUS_IDS:
        raise ValueError("component amount status is invalid")
    if status != "observed":
        return {"status": status, "basis": "none"}
    if candidate:
        if value.get("unit") != "wt%":
            raise ValueError("candidate dosage must use canonical wt%")
        basis = "wt_percent"
    else:
        basis = str(value.get("basis"))
        if value.get("unit") != "fraction" or basis not in AMOUNT_BASIS_IDS:
            raise ValueError("background component amount is not canonical")
    decimal = Decimal(str(value.get("value")))
    if not decimal.is_finite():
        raise ValueError("component amount must be finite")
    return {"status": "observed", "value": str(value["value"]), "basis": basis}


def _electrodes(cell_type: str, cathode: object) -> tuple[dict[str, str], ...]:
    if cell_type not in CELL_TYPE_IDS:
        raise ValueError("material system cell type is invalid")
    if cell_type == "full_cell":
        if cathode != NCM811_COMPOSITION:
            raise ValueError("material system full cell requires exact NCM811")
    elif cathode is not None:
        raise ValueError("half-cell material system cannot carry a cathode composition")
    return tuple(dict(row) for row in ELECTRODE_REGISTRY["topologies"][cell_type])


def _condition_payload(canonical: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    load = canonical["operating_load"]
    missing = {"status": "not_applicable"}
    values = {
        "salt_concentration": canonical["salt"]["concentration"],
        "candidate_dosage": canonical["candidate_dosage"],
        "temperature": canonical["temperature"],
        "lower_voltage": canonical["voltage_window"]["lower"],
        "upper_voltage": canonical["voltage_window"]["upper"],
        "current_density": load["value"] if load["kind"] == "current_density" else missing,
        "c_rate": load["value"] if load["kind"] == "c_rate" else missing,
    }
    rows = []
    for field in CONDITION_FIELDS:
        raw = values[field]
        status = str(raw.get("status"))
        if status not in STATUS_IDS:
            raise ValueError("material system condition status is invalid")
        row: dict[str, Any] = {"field": field, "status": status}
        if status == "observed":
            value = Decimal(str(raw.get("value")))
            if not value.is_finite():
                raise ValueError("material system condition value must be finite")
            row.update({"value": str(raw["value"]), "unit": str(raw["unit"])})
        rows.append(row)
    return tuple(rows)


def _observed_in_range(
    value: Mapping[str, Any], minimum: str, maximum: str, *, label: str
) -> None:
    if value.get("status") != "observed":
        return
    observed = Decimal(str(value.get("value")))
    if observed < Decimal(minimum) or observed > Decimal(maximum):
        raise ValueError(f"{label} is outside the Stage 3 v1 registered range")


def _validate_v1_material_scope(canonical: Mapping[str, Any]) -> None:
    backgrounds = canonical["background_components"]
    by_role = {row["role"]: row for row in backgrounds}
    solvent = by_role["solvent"]["amount"]
    diluent = by_role["diluent"]["amount"]
    if (
        solvent.get("status") != "observed"
        or diluent.get("status") != "observed"
        or solvent.get("basis") != "mole_fraction"
        or diluent.get("basis") != "mole_fraction"
        or Decimal(solvent["value"]) + Decimal(diluent["value"]) != Decimal(1)
    ):
        raise ValueError("DME/TTE v1 composition requires observed mole fractions summing to one")
    _observed_in_range(solvent, "0.20", "0.50", label="DME fraction")
    salt = canonical["salt"]
    if (
        salt["cation"] != {"element": "Li", "formal_charge": 1, "stoichiometry": 1}
        or salt["anion"].get("formal_charge") != -1
        or salt["anion"].get("stoichiometry") != 1
    ):
        raise ValueError("Stage 3 v1 requires exact 1:1 LiFSI ionic species")
    _observed_in_range(
        salt["concentration"], "0.5", "2.0", label="LiFSI concentration"
    )
    _observed_in_range(
        canonical["candidate_dosage"], "0.5", "2.0", label="candidate dosage"
    )
    # The compiler preserves source precision and therefore represents the raw
    # registered temperature endpoints as 273.2 and 333.2 K.
    _observed_in_range(canonical["temperature"], "273.2", "333.2", label="temperature")
    cell_type = canonical["cell"]["type"]
    voltage = canonical["voltage_window"]
    load = canonical["operating_load"]
    if cell_type == "full_cell":
        if (
            voltage["lower"]
            != {"status": "observed", "value": "2.8", "unit": "V"}
            or voltage["upper"]
            != {"status": "observed", "value": "4.3", "unit": "V"}
            or load["kind"] != "c_rate"
        ):
            raise ValueError("full-cell v1 requires the fixed NCM811 voltage/C-rate contract")
        _observed_in_range(load["value"], "0.2", "1.0", label="full-cell C-rate")
    elif cell_type == "li_cu":
        _observed_in_range(voltage["upper"], "0.5", "1.5", label="Li-Cu upper voltage")
        if load["kind"] != "current_density":
            raise ValueError("Li-Cu v1 requires current density")
        _observed_in_range(load["value"], "0.5", "2.0", label="current density")
    elif cell_type == "li_li":
        if voltage["lower"].get("status") != "not_applicable":
            raise ValueError("Li-Li voltage window must be not_applicable")
        if load["kind"] != "current_density":
            raise ValueError("Li-Li v1 requires current density")
        _observed_in_range(load["value"], "0.5", "2.0", label="current density")


@dataclass(frozen=True)
class CompiledMaterialSystem:
    canonical: dict[str, Any]
    canonical_bytes: bytes
    material_contract_sha256: str
    context_sha256: str
    candidate_identity: str


def compile_stage3_material_system(
    compiled_context: CompiledContext,
    candidate_identity: str,
    *,
    material_identity_registry: Mapping[str, Any] | None = None,
    candidate_domain: str = "fitting_molecule",
) -> CompiledMaterialSystem:
    """Bind one candidate identity to a canonical Stage 3 context."""

    if not isinstance(compiled_context, CompiledContext):
        raise TypeError("material system compilation requires CompiledContext")
    if not is_sha256(candidate_identity):
        raise ValueError("candidate identity must be SHA256")
    if candidate_domain not in {"fitting_molecule", "formal_candidate"}:
        raise ValueError("unsupported candidate domain")
    formal = candidate_domain == "formal_candidate"
    schema_sha = FORMAL_MATERIAL_SYSTEM_SCHEMA_SHA256 if formal else MATERIAL_SYSTEM_SCHEMA_SHA256
    canonical_context = compiled_context.canonical
    backgrounds = canonical_context.get("background_components")
    if not isinstance(backgrounds, list) or len(backgrounds) != 2:
        raise ValueError("material system v1 requires exactly solvent and diluent")
    if {row.get("role") for row in backgrounds} != {"solvent", "diluent"}:
        raise ValueError("material system v1 requires solvent and diluent roles")
    registered_by_role = (
        registered_material_identities(material_identity_registry)
        if material_identity_registry is not None
        else None
    )
    if registered_by_role is not None and any(
        str(row["artifact_sha256"]) != registered_by_role[str(row["role"])]
        for row in backgrounds
    ):
        raise ValueError("DME/TTE structure-role binding differs from registry")
    _validate_v1_material_scope(canonical_context)
    components = []
    for row in backgrounds:
        source = str(row["artifact_sha256"])
        role = str(row["role"])
        components.append(
            {
                "component_sha256": _component_id("registered_context_structure", source),
                "identity_domain": "registered_context_structure",
                "source_identity_sha256": source,
                "role": role,
                "amount": _amount_payload(row["amount"]),
            }
        )
    anion = canonical_context["salt"]["anion"]
    anion_source = str(anion["artifact_sha256"])
    if (
        registered_by_role is not None
        and anion_source != registered_by_role["salt_anion"]
    ):
        raise ValueError("FSI structure-role binding differs from registry")
    components.append(
        {
            "component_sha256": _component_id("registered_context_structure", anion_source),
            "identity_domain": "registered_context_structure",
            "source_identity_sha256": anion_source,
            "role": "salt_anion",
            "amount": _amount_payload(None),
        }
    )
    components.append(
        {
            "component_sha256": _component_id(candidate_domain, candidate_identity),
            "identity_domain": candidate_domain,
            "source_identity_sha256": candidate_identity.lower(),
            "role": "candidate_additive",
            "amount": _amount_payload(canonical_context["candidate_dosage"], candidate=True),
        }
    )
    components.sort(key=lambda row: (ROLE_ORDER[row["role"]], row["component_sha256"]))
    candidate_indices = [
        index for index, row in enumerate(components) if row["role"] == "candidate_additive"
    ]
    if candidate_indices != [len(components) - 1]:
        raise RuntimeError("candidate component must occur exactly once and last")
    cell = canonical_context["cell"]
    electrodes = _electrodes(str(cell["type"]), cell.get("cathode_composition"))
    canonical = {
        "schema_version": 3 if formal else MATERIAL_SYSTEM_SCHEMA_VERSION,
        "execution_version": FORMAL_MATERIAL_SYSTEM_EXECUTION_VERSION if formal else MATERIAL_SYSTEM_EXECUTION_VERSION,
        "molecular_components": components,
        "candidate_index": candidate_indices[0],
        "ionic_species": (
            {
                "element": "Li",
                "formal_charge": canonical_context["salt"]["cation"]["formal_charge"],
                "stoichiometry": canonical_context["salt"]["cation"]["stoichiometry"],
            },
        ),
        "salt_relation": {
            "cation_index": 0,
            "anion_component_index": next(
                index for index, row in enumerate(components) if row["role"] == "salt_anion"
            ),
            "anion_formal_charge": anion["formal_charge"],
            "anion_stoichiometry": anion["stoichiometry"],
        },
        "cell": {
            "type": str(cell["type"]),
            "electrodes": electrodes,
        },
        "conditions": _condition_payload(canonical_context),
        "source_context_sha256": compiled_context.context_sha256,
        "electrode_registry_sha256": ELECTRODE_REGISTRY_SHA256,
        "material_system_schema_sha256": schema_sha,
        "parent_checkpoint_manifest_sha256": PARENT_CHECKPOINT_MANIFEST_SHA256,
    }
    payload = canonical_json_bytes(canonical)
    return CompiledMaterialSystem(
        canonical=canonical,
        canonical_bytes=payload,
        material_contract_sha256=hashlib.sha256(payload).hexdigest(),
        context_sha256=compiled_context.context_sha256,
        candidate_identity=candidate_identity.lower(),
    )


@dataclass(frozen=True)
class MaterialSystemBatch:
    molecular_component_tokens: Tensor
    molecular_component_mask: Tensor
    molecular_role_ids: Tensor
    molecular_identity_domain_ids: Tensor
    candidate_indices: Tensor
    component_amount_values: Tensor
    component_amount_status_ids: Tensor
    component_amount_basis_ids: Tensor
    electrode_material_ids: Tensor
    electrode_role_ids: Tensor
    electrode_mask: Tensor
    cell_type_ids: Tensor
    condition_values: Tensor
    condition_status_ids: Tensor
    condition_kind_ids: Tensor
    component_identities: tuple[tuple[str, ...], ...]
    component_packet_sha256s: tuple[tuple[str, ...], ...]
    canonical_condition_payloads: tuple[tuple[dict[str, Any], ...], ...]
    context_hashes: tuple[str, ...]
    material_system_hashes: tuple[str, ...]
    parent_checkpoint_manifest_sha256: str
    schema_sha256: str
    electrode_registry_sha256: str
    capability: dict[str, object]


def _adapt_single(adapter: nn.Module, packet: Tensor) -> Tensor:
    if packet.shape != (MOLECULAR_SLOTS, STAGE1B_WIDTH) or not torch.isfinite(packet).all():
        raise ValueError("Stage 1B molecular component packet is invalid")
    if adapter.training or any(parameter.requires_grad for parameter in adapter.parameters()):
        raise RuntimeError("material system assembly requires frozen eval-mode Stage 2 Structure–Language Adapter")
    with torch.inference_mode():
        output = adapter(packet.unsqueeze(0))[0]
    if output.shape != (MOLECULAR_SLOTS, STAGE2_WIDTH) or not torch.isfinite(output).all():
        raise FloatingPointError("Stage 2 molecular component packet is invalid")
    return output.to(torch.bfloat16)


def assemble_stage3_material_system(
    compiled_systems: Sequence[CompiledMaterialSystem],
    candidate_stage1b_packets: Tensor,
    registered_context_stage1b_packets: Sequence[Mapping[str, Tensor]],
    frozen_adapter_adapter: nn.Module,
    *,
    candidate_stage1b_packet_sha256s: Sequence[str] | None = None,
    registered_context_packet_sha256s: Sequence[Mapping[str, str]] | None = None,
) -> MaterialSystemBatch:
    """Assemble a padded, deterministic batch without executing ChemDFM."""

    batch_size = len(compiled_systems)
    if (
        batch_size == 0
        or candidate_stage1b_packets.shape != (batch_size, MOLECULAR_SLOTS, STAGE1B_WIDTH)
        or len(registered_context_stage1b_packets) != batch_size
    ):
        raise ValueError("material system assembly batch inputs differ")
    if candidate_stage1b_packet_sha256s is not None and len(
        candidate_stage1b_packet_sha256s
    ) != batch_size:
        raise ValueError("candidate Stage 1B packet provenance differs")
    if registered_context_packet_sha256s is not None and len(
        registered_context_packet_sha256s
    ) != batch_size:
        raise ValueError("context Stage 1B packet provenance differs")
    schemas = {c.canonical["material_system_schema_sha256"] for c in compiled_systems}
    if len(schemas) != 1 or not schemas <= {MATERIAL_SYSTEM_SCHEMA_SHA256, FORMAL_MATERIAL_SYSTEM_SCHEMA_SHA256}:
        raise ValueError("mixed or unsupported material schemas")
    schema_sha = next(iter(schemas))
    device = candidate_stage1b_packets.device
    tokens = torch.zeros(
        batch_size,
        MAX_MOLECULAR_COMPONENTS,
        MOLECULAR_SLOTS,
        STAGE2_WIDTH,
        dtype=torch.bfloat16,
        device=device,
    )
    component_mask = torch.zeros(batch_size, MAX_MOLECULAR_COMPONENTS, dtype=torch.bool, device=device)
    role_ids = torch.zeros(batch_size, MAX_MOLECULAR_COMPONENTS, dtype=torch.long, device=device)
    domain_ids = torch.zeros_like(role_ids)
    candidate_indices = torch.empty(batch_size, dtype=torch.long, device=device)
    amount_values = torch.zeros(batch_size, MAX_MOLECULAR_COMPONENTS, dtype=torch.float32, device=device)
    amount_status = torch.full_like(role_ids, STATUS_IDS["not_applicable"])
    amount_basis = torch.zeros_like(role_ids)
    electrode_material = torch.zeros(batch_size, 2, dtype=torch.long, device=device)
    electrode_role = torch.zeros_like(electrode_material)
    electrode_mask = torch.ones(batch_size, 2, dtype=torch.bool, device=device)
    cell_types = torch.empty(batch_size, dtype=torch.long, device=device)
    condition_values = torch.zeros(batch_size, len(CONDITION_FIELDS), dtype=torch.float32, device=device)
    condition_status = torch.empty(batch_size, len(CONDITION_FIELDS), dtype=torch.long, device=device)
    condition_kinds = torch.tensor(
        [CONDITION_KIND_IDS[field] for field in CONDITION_FIELDS],
        dtype=torch.long,
        device=device,
    ).repeat(batch_size, 1)
    all_identities = []
    all_packet_shas = []
    all_conditions = []
    system_hashes = []
    for batch_index, (compiled, packet_map) in enumerate(
        zip(compiled_systems, registered_context_stage1b_packets)
    ):
        if not isinstance(compiled, CompiledMaterialSystem):
            raise TypeError("material system batch contains an invalid compiled record")
        components = compiled.canonical["molecular_components"]
        if not 1 <= len(components) <= MAX_MOLECULAR_COMPONENTS:
            raise ValueError("material system component count is invalid")
        identities = []
        packet_shas = []
        for component_index, component in enumerate(components):
            source = component["source_identity_sha256"]
            if component["identity_domain"] in {"fitting_molecule", "formal_candidate"}:
                if source != compiled.candidate_identity:
                    raise ValueError("candidate component identity differs from compiled candidate")
                stage1b = candidate_stage1b_packets[batch_index]
                if (
                    candidate_stage1b_packet_sha256s is not None
                    and tensor_content_sha256(stage1b)
                    != candidate_stage1b_packet_sha256s[batch_index]
                ):
                    raise ValueError("candidate Stage 1B packet SHA differs")
            else:
                stage1b = packet_map.get(source)
                if stage1b is None:
                    raise ValueError("registered context component packet is missing")
                if (
                    registered_context_packet_sha256s is not None
                    and tensor_content_sha256(stage1b)
                    != registered_context_packet_sha256s[batch_index].get(source)
                ):
                    raise ValueError("registered context Stage 1B packet SHA differs")
            adapted = _adapt_single(frozen_adapter_adapter, stage1b.to(device))
            tokens[batch_index, component_index] = adapted
            component_mask[batch_index, component_index] = True
            role_ids[batch_index, component_index] = ROLE_IDS[component["role"]]
            domain_ids[batch_index, component_index] = IDENTITY_DOMAIN_IDS[
                component["identity_domain"]
            ]
            amount = component["amount"]
            amount_status[batch_index, component_index] = STATUS_IDS[amount["status"]]
            amount_basis[batch_index, component_index] = AMOUNT_BASIS_IDS[amount["basis"]]
            if amount["status"] == "observed":
                amount_values[batch_index, component_index] = float(Decimal(amount["value"]))
            identities.append(component["component_sha256"])
            packet_shas.append(tensor_content_sha256(adapted))
        candidate_indices[batch_index] = compiled.canonical["candidate_index"]
        electrodes = compiled.canonical["cell"]["electrodes"]
        for index, electrode in enumerate(electrodes):
            electrode_material[batch_index, index] = ELECTRODE_MATERIAL_IDS[electrode["material"]]
            electrode_role[batch_index, index] = ELECTRODE_ROLE_IDS[electrode["role"]]
        cell_types[batch_index] = CELL_TYPE_IDS[compiled.canonical["cell"]["type"]]
        conditions = compiled.canonical["conditions"]
        for condition_index, condition in enumerate(conditions):
            condition_status[batch_index, condition_index] = STATUS_IDS[condition["status"]]
            if condition["status"] == "observed":
                condition_values[batch_index, condition_index] = float(
                    Decimal(condition["value"])
                )
        packet_binding = {
            "material_contract_sha256": compiled.material_contract_sha256,
            "component_packet_sha256s": packet_shas,
            "component_identities": identities,
            "candidate_index": int(candidate_indices[batch_index]),
            "parent_checkpoint_manifest_sha256": PARENT_CHECKPOINT_MANIFEST_SHA256,
            "schema_sha256": schema_sha,
            "electrode_registry_sha256": ELECTRODE_REGISTRY_SHA256,
        }
        system_hashes.append(canonical_json_sha256(packet_binding))
        all_identities.append(tuple(identities))
        all_packet_shas.append(tuple(packet_shas))
        all_conditions.append(tuple(dict(row) for row in conditions))
    tensors = (
        tokens,
        component_mask,
        role_ids,
        domain_ids,
        candidate_indices,
        amount_values,
        amount_status,
        amount_basis,
        electrode_material,
        electrode_role,
        electrode_mask,
        cell_types,
        condition_values,
        condition_status,
        condition_kinds,
    )
    if any(not torch.isfinite(tensor).all() for tensor in tensors if tensor.is_floating_point()):
        raise FloatingPointError("material system batch contains non-finite tensors")
    return MaterialSystemBatch(
        molecular_component_tokens=tokens,
        molecular_component_mask=component_mask,
        molecular_role_ids=role_ids,
        molecular_identity_domain_ids=domain_ids,
        candidate_indices=candidate_indices,
        component_amount_values=amount_values,
        component_amount_status_ids=amount_status,
        component_amount_basis_ids=amount_basis,
        electrode_material_ids=electrode_material,
        electrode_role_ids=electrode_role,
        electrode_mask=electrode_mask,
        cell_type_ids=cell_types,
        condition_values=condition_values,
        condition_status_ids=condition_status,
        condition_kind_ids=condition_kinds,
        component_identities=tuple(all_identities),
        component_packet_sha256s=tuple(all_packet_shas),
        canonical_condition_payloads=tuple(all_conditions),
        context_hashes=tuple(value.context_sha256 for value in compiled_systems),
        material_system_hashes=tuple(system_hashes),
        parent_checkpoint_manifest_sha256=PARENT_CHECKPOINT_MANIFEST_SHA256,
        schema_sha256=schema_sha,
        electrode_registry_sha256=ELECTRODE_REGISTRY_SHA256,
        capability=dict(MATERIAL_CAPABILITY),
    )


def diagnostic_numeric_class(
    field: str,
    value: Mapping[str, Any],
) -> str:
    """Return a report-only exact-Decimal class; never a model input."""

    status = str(value.get("status"))
    if status in {"not_provided", "not_applicable"}:
        return status
    if status != "observed" or field not in NUMERIC_DIAGNOSTIC_RANGES:
        raise ValueError("numeric diagnostic field or status is invalid")
    minimum, maximum = map(Decimal, NUMERIC_DIAGNOSTIC_RANGES[field])
    observed = Decimal(str(value.get("value")))
    if not observed.is_finite() or observed < minimum or observed > maximum:
        raise ValueError("numeric diagnostic value is outside the registered range")
    normalized = (observed - minimum) / (maximum - minimum)
    if normalized < Decimal(1) / Decimal(3):
        return "low"
    if normalized < Decimal(2) / Decimal(3):
        return "medium"
    return "high"


def tensor_multiset_sha256(batch: MaterialSystemBatch) -> str:
    """Content digest used by replay/rank audits."""

    return canonical_json_sha256(
        {
            "material_system_hashes": sorted(batch.material_system_hashes),
            "packet_sha256s": sorted(
                value for row in batch.component_packet_sha256s for value in row
            ),
        }
    )
