"""Contextual counterfactual semantic readout with a frozen causal LLM."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import math
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import Tensor, nn

from ..artifact_hashing import canonical_json_bytes, canonical_json_sha256, is_sha256
from ..material_system.artifacts import PARENT_CHECKPOINT_MANIFEST_SHA256
from ..material_system.packet import (
    AMOUNT_BASIS_IDS,
    CELL_TYPE_IDS,
    CELL_TYPES,
    CONDITION_KIND_IDS,
    ELECTRODE_REGISTRY,
    ELECTRODE_REGISTRY_SHA256,
    ELECTRODE_MATERIAL_IDS,
    ELECTRODE_ROLE_IDS,
    IDENTITY_DOMAIN_IDS,
    MATERIAL_SYSTEM_EXECUTION_VERSION,
    MATERIAL_SYSTEM_SCHEMA_SHA256,
    FORMAL_MATERIAL_SYSTEM_SCHEMA_SHA256,
    FORMAL_MATERIAL_SYSTEM_EXECUTION_VERSION,
    ROLE_IDS,
    STATUS_IDS,
    CompiledMaterialSystem,
    MaterialSystemBatch,
)
from ..material_system.tensor_hashing import tensor_content_sha256


SCHEMA_VERSION = 1
EXECUTION_VERSION = "route_b_stage4_contextual_counterfactual_readout_v0"
PREFIX_BOUNDARY = 384
CANDIDATE_START = 384
CANDIDATE_END = 400
QUERY_START = 400
ASSESSMENT_START = 496
MAX_TOTAL_LENGTH = 512

SYSTEM_TEXT = (
    "Use only the supplied molecular packets and exact material-system context. "
    "Evaluate semantic relation to the registered target without inventing missing "
    "facts. The internal assessment is not a verified mechanism, performance fact, "
    "or calibrated probability."
)
ASSESSMENT_TEXT = "assistant\nSemantic assessment:"

LAYOUT = {
    "schema_version": SCHEMA_VERSION,
    "execution_version": EXECUTION_VERSION,
    "prefix_boundary": PREFIX_BOUNDARY,
    "candidate_span": [CANDIDATE_START, CANDIDATE_END],
    "query_span": [QUERY_START, ASSESSMENT_START],
    "assessment_start": ASSESSMENT_START,
    "max_total_length": MAX_TOTAL_LENGTH,
    "readout": "last_active_token_last_hidden_layer",
    "baseline": "candidate_absent_zero_wt_percent_masked_packet_v1",
    "system_text": SYSTEM_TEXT,
    "assessment_text": ASSESSMENT_TEXT,
}
LAYOUT_SHA256 = canonical_json_sha256(LAYOUT)

CAPABILITY = {
    "contextual_assessment_hidden_computed": True,
    "counterfactual_projection_computed": True,
    "scenario_query_order_emitted": True,
    "scientific_ranking_validated": False,
    "mechanism_validated": False,
    "performance_prediction_validated": False,
    "probability_calibrated": False,
    "natural_language_explanation_supported": False,
    "stage2_quality_gate": "blocked",
}


@dataclass(frozen=True)
class SemanticQuery:
    schema_version: int
    query_id: str
    query_version: str
    neutral_question: str
    positive_anchor: str
    negative_anchor: str
    query_sha256: str

    def __post_init__(self) -> None:
        content = self._content(self.__dict__)
        texts = tuple(content[field] for field in (
            "query_id",
            "query_version",
            "neutral_question",
            "positive_anchor",
            "negative_anchor",
        ))
        if self.schema_version != SCHEMA_VERSION or any(
            not isinstance(value, str) or not value.strip() for value in texts
        ):
            raise ValueError("semantic query fields are invalid")
        if self.positive_anchor.strip() == self.negative_anchor.strip():
            raise ValueError("semantic query anchors must differ")
        if self.query_sha256 != canonical_json_sha256(content):
            raise ValueError("semantic query SHA differs from its content")

    @staticmethod
    def _content(payload: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "schema_version": payload.get("schema_version"),
            "query_id": payload.get("query_id"),
            "query_version": payload.get("query_version"),
            "neutral_question": payload.get("neutral_question"),
            "positive_anchor": payload.get("positive_anchor"),
            "negative_anchor": payload.get("negative_anchor"),
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "SemanticQuery":
        if not isinstance(payload, Mapping):
            raise TypeError("semantic query must be one mapping")
        content = cls._content(payload)
        texts = (
            content["query_id"],
            content["query_version"],
            content["neutral_question"],
            content["positive_anchor"],
            content["negative_anchor"],
        )
        if content["schema_version"] != SCHEMA_VERSION or any(
            not isinstance(value, str) or not value.strip() for value in texts
        ):
            raise ValueError("semantic query fields are invalid")
        if content["positive_anchor"].strip() == content["negative_anchor"].strip():
            raise ValueError("semantic query anchors must differ")
        expected = canonical_json_sha256(content)
        if payload.get("query_sha256") != expected:
            raise ValueError("semantic query SHA differs from its content")
        return cls(**content, query_sha256=expected)

    def to_dict(self) -> dict[str, Any]:
        return {**self._content(self.__dict__), "query_sha256": self.query_sha256}


@dataclass(frozen=True)
class CausalReadoutInput:
    inputs_embeds: Tensor
    attention_mask: Tensor
    position_ids: Tensor
    readout_index: int
    view_sha256: str


@dataclass(frozen=True)
class SemanticAssessment:
    candidate_identity_sha256: str
    material_system_sha256: str
    scenario_sha256: str
    baseline_view_sha256: str
    semantic_query_sha256: str
    backend_provision_sha256: str
    layout_sha256: str
    raw_counterfactual_projection: float
    rank: int
    rank_percentile: float

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _component_identity(component: Mapping[str, Any]) -> str:
    return canonical_json_sha256(
        {
            "identity_domain": component["identity_domain"],
            "source_identity_sha256": component["source_identity_sha256"],
        }
    )


def _batch_tensors(batch: MaterialSystemBatch) -> tuple[Tensor, ...]:
    return (
        batch.molecular_component_tokens,
        batch.molecular_component_mask,
        batch.molecular_role_ids,
        batch.molecular_identity_domain_ids,
        batch.candidate_indices,
        batch.component_amount_values,
        batch.component_amount_status_ids,
        batch.component_amount_basis_ids,
        batch.electrode_material_ids,
        batch.electrode_role_ids,
        batch.electrode_mask,
        batch.cell_type_ids,
        batch.condition_values,
        batch.condition_status_ids,
        batch.condition_kind_ids,
    )


def validate_stage4_material_inputs(
    compiled_systems: Sequence[CompiledMaterialSystem],
    batch: MaterialSystemBatch,
) -> None:
    """Validate the paired canonical and tensor Stage 3 outputs."""

    count = len(compiled_systems)
    if count == 0 or not isinstance(batch, MaterialSystemBatch):
        raise ValueError("Stage 4 requires a non-empty Stage 3 material batch")
    if any(tensor.shape[0] != count for tensor in _batch_tensors(batch)):
        raise ValueError("Stage 4 canonical and tensor batch sizes differ")
    metadata = (
        batch.component_identities,
        batch.component_packet_sha256s,
        batch.canonical_condition_payloads,
        batch.context_hashes,
        batch.material_system_hashes,
    )
    if any(len(values) != count for values in metadata):
        raise ValueError("Stage 4 material metadata batch sizes differ")
    if (
        batch.parent_checkpoint_manifest_sha256 != PARENT_CHECKPOINT_MANIFEST_SHA256
        or batch.schema_sha256 not in {MATERIAL_SYSTEM_SCHEMA_SHA256, FORMAL_MATERIAL_SYSTEM_SCHEMA_SHA256}
        or batch.electrode_registry_sha256 != ELECTRODE_REGISTRY_SHA256
        or batch.capability.get("stage2_quality_gate") != "blocked"
    ):
        raise ValueError("Stage 4 received an unsupported Stage 3 parent contract")
    formal = batch.schema_sha256 == FORMAL_MATERIAL_SYSTEM_SCHEMA_SHA256
    candidate_domain = "formal_candidate" if formal else "fitting_molecule"
    identities = tuple(
        system.candidate_identity
        for system in compiled_systems
        if isinstance(system, CompiledMaterialSystem)
    )
    if len(identities) == count and len(set(identities)) != count:
        raise ValueError("one Stage 4 ranking run requires unique candidates")
    contexts: set[str] = set()
    candidates: set[str] = set()
    background_packet_sha256s: tuple[str, ...] | None = None
    for index, compiled in enumerate(compiled_systems):
        if not isinstance(compiled, CompiledMaterialSystem):
            raise TypeError("Stage 4 canonical input is not CompiledMaterialSystem")
        if (
            not is_sha256(compiled.context_sha256)
            or not is_sha256(compiled.candidate_identity)
            or not is_sha256(batch.material_system_hashes[index])
        ):
            raise ValueError("Stage 4 material identity SHA is invalid")
        canonical = compiled.canonical
        components = canonical.get("molecular_components")
        expected_roles = ("solvent", "diluent", "salt_anion", "candidate_additive")
        if (
            canonical.get("schema_version") != (3 if formal else 2)
            or canonical.get("execution_version") != (FORMAL_MATERIAL_SYSTEM_EXECUTION_VERSION if formal else MATERIAL_SYSTEM_EXECUTION_VERSION)
            or canonical.get("material_system_schema_sha256") != batch.schema_sha256
            or not isinstance(components, (list, tuple))
            or tuple(row.get("role") for row in components) != expected_roles
            or canonical.get("candidate_index") != 3
            or canonical.get("cell", {}).get("type") not in CELL_TYPES
        ):
            raise ValueError("Stage 4 input is outside the Stage 3 V1 material scope")
        candidate = components[3]
        if (
            candidate.get("identity_domain") != candidate_domain
            or candidate.get("source_identity_sha256") != compiled.candidate_identity
            or candidate.get("amount", {}).get("basis") != "wt_percent"
            or candidate.get("amount", {}).get("status") != "observed"
        ):
            raise ValueError("Stage 4 candidate binding is invalid")
        ionic = canonical.get("ionic_species")
        salt = canonical.get("salt_relation")
        if (
            not isinstance(ionic, (list, tuple))
            or list(ionic)
            != [{"element": "Li", "formal_charge": 1, "stoichiometry": 1}]
            or salt
            != {
                "cation_index": 0,
                "anion_component_index": 2,
                "anion_formal_charge": -1,
                "anion_stoichiometry": 1,
            }
        ):
            raise ValueError("Stage 4 requires the registered 1:1 LiFSI relation")
        canonical_bytes = canonical_json_bytes(canonical)
        if (
            compiled.canonical_bytes != canonical_bytes
            or hashlib.sha256(canonical_bytes).hexdigest()
            != compiled.material_contract_sha256
            or batch.context_hashes[index] != compiled.context_sha256
            or canonical.get("source_context_sha256") != compiled.context_sha256
        ):
            raise ValueError("Stage 4 canonical material hash binding differs")
        expected_identities = tuple(_component_identity(row) for row in components)
        if batch.component_identities[index] != expected_identities:
            raise ValueError("Stage 4 component identities differ from canonical input")
        if batch.candidate_indices[index].item() != 3:
            raise ValueError("Stage 4 candidate index differs")
        if batch.molecular_component_mask[index].tolist() != [True, True, True, True, False, False]:
            raise ValueError("Stage 4 component mask differs from Stage 3 V1")
        for component_index, component in enumerate(components):
            amount = component["amount"]
            expected_amount = (
                torch.tensor(
                    float(amount["value"]),
                    dtype=batch.component_amount_values.dtype,
                ).item()
                if amount["status"] == "observed"
                else 0.0
            )
            if (
                batch.molecular_role_ids[index, component_index].item()
                != ROLE_IDS[component["role"]]
                or batch.molecular_identity_domain_ids[index, component_index].item()
                != IDENTITY_DOMAIN_IDS[component["identity_domain"]]
                or batch.component_amount_status_ids[index, component_index].item()
                != STATUS_IDS[amount["status"]]
                or batch.component_amount_basis_ids[index, component_index].item()
                != AMOUNT_BASIS_IDS[amount["basis"]]
                or batch.component_amount_values[index, component_index].item()
                != expected_amount
                or tensor_content_sha256(
                    batch.molecular_component_tokens[index, component_index]
                )
                != batch.component_packet_sha256s[index][component_index]
            ):
                raise ValueError("Stage 4 component tensor binding differs")
        expected_binding = {
            "material_contract_sha256": compiled.material_contract_sha256,
            "component_packet_sha256s": list(batch.component_packet_sha256s[index]),
            "component_identities": list(batch.component_identities[index]),
            "candidate_index": 3,
            "parent_checkpoint_manifest_sha256": batch.parent_checkpoint_manifest_sha256,
            "schema_sha256": batch.schema_sha256,
            "electrode_registry_sha256": batch.electrode_registry_sha256,
        }
        if canonical_json_sha256(expected_binding) != batch.material_system_hashes[index]:
            raise ValueError("Stage 4 material-system SHA differs")
        current_background = batch.component_packet_sha256s[index][:3]
        if background_packet_sha256s is None:
            background_packet_sha256s = current_background
        elif current_background != background_packet_sha256s:
            raise ValueError("Stage 4 candidates differ outside the candidate packet")
        if tuple(canonical["conditions"]) != batch.canonical_condition_payloads[index]:
            raise ValueError("Stage 4 canonical conditions differ")
        cell = canonical["cell"]
        if (
            batch.cell_type_ids[index].item() != CELL_TYPE_IDS[cell["type"]]
            or batch.electrode_mask[index].tolist() != [True, True]
        ):
            raise ValueError("Stage 4 cell tensor binding differs")
        for electrode_index, electrode in enumerate(cell["electrodes"]):
            if (
                batch.electrode_material_ids[index, electrode_index].item()
                != ELECTRODE_MATERIAL_IDS[electrode["material"]]
                or batch.electrode_role_ids[index, electrode_index].item()
                != ELECTRODE_ROLE_IDS[electrode["role"]]
            ):
                raise ValueError("Stage 4 electrode tensor binding differs")
        for condition_index, condition in enumerate(canonical["conditions"]):
            expected_value = (
                torch.tensor(
                    float(condition["value"]), dtype=batch.condition_values.dtype
                ).item()
                if condition["status"] == "observed"
                else 0.0
            )
            if (
                batch.condition_kind_ids[index, condition_index].item()
                != CONDITION_KIND_IDS[condition["field"]]
                or batch.condition_status_ids[index, condition_index].item()
                != STATUS_IDS[condition["status"]]
                or batch.condition_values[index, condition_index].item()
                != expected_value
            ):
                raise ValueError("Stage 4 condition tensor binding differs")
        contexts.add(compiled.context_sha256)
        candidates.add(compiled.candidate_identity)
    if len(contexts) != 1:
        raise ValueError("one Stage 4 ranking run requires exactly one scenario")
    if len(candidates) != count:
        raise ValueError("one Stage 4 ranking run requires unique candidates")


class Stage4InputBuilder:
    """Build position-aligned candidate, baseline, and semantic-anchor inputs."""

    def __init__(
        self,
        *,
        tokenizer,
        token_embedding: nn.Module | Callable[[Tensor], Tensor],
    ) -> None:
        if getattr(tokenizer, "padding_side", None) != "right":
            raise ValueError("Stage 4 tokenizer must use right padding")
        self.tokenizer = tokenizer
        self.token_embedding = token_embedding
        self.im_start_id = self._special_id("<|im_start|>")
        self.im_end_id = self._special_id("<|im_end|>")

    def _special_id(self, token: str) -> int:
        value = self.tokenizer.convert_tokens_to_ids(token)
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"Stage 4 tokenizer does not define {token}")
        return value

    def _ids(self, text: str) -> list[int]:
        values = self.tokenizer.encode(text, add_special_tokens=False)
        if not isinstance(values, list) or not all(
            isinstance(value, int) and value >= 0 for value in values
        ):
            raise ValueError("Stage 4 tokenizer returned invalid IDs")
        return values

    def _embed(self, ids: Sequence[int], reference: Tensor) -> Tensor:
        output = self.token_embedding(
            torch.tensor(ids, dtype=torch.long, device=reference.device)
        )
        if output.ndim != 2 or output.shape[1] != reference.shape[1]:
            raise ValueError("Stage 4 token embedding hidden size mismatch")
        return output.to(dtype=reference.dtype)

    @staticmethod
    def _amount_text(amount: Mapping[str, Any]) -> str:
        if amount["status"] != "observed":
            return f"Amount: {amount['status']}."
        return f"Amount: {amount['value']} on {amount['basis']} basis."

    @staticmethod
    def _condition_text(condition: Mapping[str, Any]) -> str:
        if condition["status"] != "observed":
            return f"{condition['field']}: {condition['status']}.\n"
        return f"{condition['field']}: {condition['value']} {condition['unit']}.\n"

    def _chat_prefix(self, *, anchor: bool) -> list[int]:
        mode = (
            "Encode the registered semantic pole; no material system is supplied.\n"
            if anchor
            else "Structured material system begins.\n"
        )
        return (
            [self.im_start_id]
            + self._ids("system\n" + SYSTEM_TEXT + "\n")
            + [self.im_end_id]
            + self._ids("\n")
            + [self.im_start_id]
            + self._ids("user\n" + mode)
        )

    def _material_prefix(
        self,
        compiled: CompiledMaterialSystem,
        batch: MaterialSystemBatch,
        index: int,
        *,
        baseline: bool,
    ) -> Tensor:
        reference = batch.molecular_component_tokens[index, 3]
        segments = [self._embed(self._chat_prefix(anchor=False), reference)]
        components = compiled.canonical["molecular_components"]
        for component_index, component in enumerate(components[:3]):
            text = (
                f"Molecular component. Role: {component['role']}. "
                f"{self._amount_text(component['amount'])} "
                "Molecular structure packet follows.\n"
            )
            segments.append(self._embed(self._ids(text), reference))
            segments.append(batch.molecular_component_tokens[index, component_index])
            segments.append(self._embed(self._ids("\nEnd molecular component.\n"), reference))
        ionic = compiled.canonical["ionic_species"][0]
        salt = compiled.canonical["salt_relation"]
        segments.append(
            self._embed(
                self._ids(
                    "Ionic species. Element: Li. Formal charge: "
                    f"{ionic['formal_charge']:+d}. Stoichiometry: "
                    f"{ionic['stoichiometry']}. Salt anion component index: "
                    f"{salt['anion_component_index']}. Anion formal charge: "
                    f"{salt['anion_formal_charge']:+d}. Anion stoichiometry: "
                    f"{salt['anion_stoichiometry']}.\n"
                ),
                reference,
            )
        )
        cell = compiled.canonical["cell"]
        cell_text = f"Cell type: {cell['type']}.\n"
        for electrode in cell["electrodes"]:
            material = ELECTRODE_REGISTRY["materials"][electrode["material"]]
            cell_text += (
                f"Electrode role: {electrode['role']}. Material: "
                f"{electrode['material']}. Formula: {material['formula']}.\n"
            )
        for condition in compiled.canonical["conditions"]:
            if condition["field"] == "candidate_dosage" and baseline:
                cell_text += "candidate_dosage: 0 wt%.\n"
            else:
                cell_text += self._condition_text(condition)
        cell_text += (
            "Candidate additive state: absent. Candidate dosage: 0 wt%. "
            "Reserved candidate packet is masked.\n"
            if baseline
            else "Candidate additive state: present. Candidate molecular structure packet follows.\n"
        )
        segments.append(self._embed(self._ids(cell_text), reference))
        prefix = torch.cat(segments)
        if prefix.shape[0] > PREFIX_BOUNDARY:
            raise ValueError("Stage 4 material prefix exceeds its fixed boundary")
        return prefix

    def _compose(
        self,
        *,
        prefix: Tensor,
        reference: Tensor,
        query_text: str,
        candidate_packet: Tensor | None,
        view_payload: Mapping[str, Any],
    ) -> CausalReadoutInput:
        if prefix.ndim != 2 or reference.ndim != 2 or reference.shape[0] != 16:
            raise ValueError("Stage 4 input packet shape is invalid")
        if prefix.shape[0] > PREFIX_BOUNDARY:
            raise ValueError("Stage 4 prefix exceeds its fixed boundary")
        query = self._embed(
            self._ids("Target semantic statement: " + query_text.strip() + "\n")
            + [self.im_end_id]
            + self._ids("\n"),
            reference,
        )
        if query.shape[0] > ASSESSMENT_START - QUERY_START:
            raise ValueError("Stage 4 semantic query exceeds its fixed boundary")
        assessment = self._embed(
            [self.im_start_id] + self._ids(ASSESSMENT_TEXT), reference
        )
        total = ASSESSMENT_START + assessment.shape[0]
        if total > MAX_TOTAL_LENGTH:
            raise ValueError("Stage 4 assessment prefix exceeds maximum length")
        inputs = reference.new_zeros((1, total, reference.shape[1]))
        attention = torch.zeros((1, total), dtype=torch.long, device=reference.device)
        positions = torch.zeros_like(attention)

        def place(start: int, values: Tensor) -> None:
            end = start + values.shape[0]
            inputs[0, start:end] = values
            attention[0, start:end] = 1
            positions[0, start:end] = torch.arange(start, end, device=reference.device)

        place(0, prefix)
        if candidate_packet is not None:
            if candidate_packet.shape != reference.shape or not torch.isfinite(candidate_packet).all():
                raise ValueError("Stage 4 candidate packet is invalid")
            place(CANDIDATE_START, candidate_packet)
        place(QUERY_START, query)
        place(ASSESSMENT_START, assessment)
        if not torch.isfinite(inputs).all():
            raise FloatingPointError("Stage 4 causal input is non-finite")
        return CausalReadoutInput(
            inputs_embeds=inputs,
            attention_mask=attention,
            position_ids=positions,
            readout_index=total - 1,
            view_sha256=canonical_json_sha256(dict(view_payload)),
        )

    def build_material(
        self,
        compiled: CompiledMaterialSystem,
        batch: MaterialSystemBatch,
        index: int,
        query: SemanticQuery,
        *,
        baseline: bool,
    ) -> CausalReadoutInput:
        reference = batch.molecular_component_tokens[index, 3]
        prefix = self._material_prefix(compiled, batch, index, baseline=baseline)
        payload = {
            "execution_version": EXECUTION_VERSION,
            "layout_sha256": LAYOUT_SHA256,
            "scenario_sha256": compiled.context_sha256,
            "semantic_query_sha256": query.query_sha256,
            "view": "baseline_candidate_absent_zero_wt_percent"
            if baseline
            else "candidate_present",
        }
        if not baseline:
            payload["material_system_sha256"] = batch.material_system_hashes[index]
        return self._compose(
            prefix=prefix,
            reference=reference,
            query_text=query.neutral_question,
            candidate_packet=None if baseline else reference,
            view_payload=payload,
        )

    def build_anchor(
        self,
        query: SemanticQuery,
        reference: Tensor,
        *,
        positive: bool,
    ) -> CausalReadoutInput:
        prefix = self._embed(self._chat_prefix(anchor=True), reference)
        anchor = query.positive_anchor if positive else query.negative_anchor
        return self._compose(
            prefix=prefix,
            reference=reference,
            query_text=anchor,
            candidate_packet=None,
            view_payload={
                "execution_version": EXECUTION_VERSION,
                "layout_sha256": LAYOUT_SHA256,
                "semantic_query_sha256": query.query_sha256,
                "view": "positive_anchor" if positive else "negative_anchor",
            },
        )


@torch.inference_mode()
def _read_last_hidden(model: nn.Module, causal: CausalReadoutInput) -> Tensor:
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("Stage 4 requires a fully frozen eval-mode backend")
    output = model(
        inputs_embeds=causal.inputs_embeds,
        attention_mask=causal.attention_mask,
        position_ids=causal.position_ids,
        use_cache=False,
        output_hidden_states=True,
        return_dict=True,
    )
    hidden_states = getattr(output, "hidden_states", None)
    if not isinstance(hidden_states, (tuple, list)) or not hidden_states:
        raise ValueError("Stage 4 backend did not expose hidden states")
    final = hidden_states[-1]
    if (
        final.ndim != 3
        or final.shape[:2] != causal.inputs_embeds.shape[:2]
        or causal.attention_mask[0, causal.readout_index].item() != 1
    ):
        raise ValueError("Stage 4 backend hidden layout differs")
    selected = final[0, causal.readout_index].float()
    if not torch.isfinite(selected).all():
        raise FloatingPointError("Stage 4 assessment hidden is non-finite")
    return selected


def _project_and_rank(
    *,
    positive_anchor: Tensor,
    negative_anchor: Tensor,
    baseline: Tensor,
    candidates: Sequence[Tensor],
    candidate_identities: Sequence[str],
    material_system_hashes: Sequence[str],
    scenario_sha256: str,
    baseline_view_sha256: str,
    semantic_query_sha256: str,
    backend_provision_sha256: str,
) -> tuple[SemanticAssessment, ...]:
    count = len(candidates)
    run_hashes = (
        scenario_sha256,
        baseline_view_sha256,
        semantic_query_sha256,
        backend_provision_sha256,
    )
    if not (
        count
        == len(candidate_identities)
        == len(material_system_hashes)
        and all(is_sha256(value) for value in candidate_identities)
        and all(is_sha256(value) for value in material_system_hashes)
        and all(is_sha256(value) for value in run_hashes)
    ):
        raise ValueError("Stage 4 score metadata differs")
    if (
        positive_anchor.ndim != 1
        or positive_anchor.shape != negative_anchor.shape
        or positive_anchor.shape != baseline.shape
        or not torch.isfinite(positive_anchor).all()
        or not torch.isfinite(negative_anchor).all()
        or not torch.isfinite(baseline).all()
    ):
        raise FloatingPointError("Stage 4 anchor or baseline hidden is invalid")
    axis = positive_anchor.float() - negative_anchor.float()
    norm = torch.linalg.vector_norm(axis)
    if not torch.isfinite(norm) or norm.item() <= torch.finfo(torch.float32).eps:
        raise FloatingPointError("Stage 4 semantic anchor axis is degenerate")
    direction = axis / norm
    unranked: list[SemanticAssessment] = []
    for hidden, identity, material_hash in zip(
        candidates, candidate_identities, material_system_hashes
    ):
        if hidden.shape != baseline.shape or not torch.isfinite(hidden).all():
            raise FloatingPointError("Stage 4 candidate hidden is invalid")
        score = torch.dot(hidden.float() - baseline.float(), direction).item()
        if not math.isfinite(score):
            raise FloatingPointError("Stage 4 counterfactual projection is non-finite")
        unranked.append(
            SemanticAssessment(
                candidate_identity_sha256=identity,
                material_system_sha256=material_hash,
                scenario_sha256=scenario_sha256,
                baseline_view_sha256=baseline_view_sha256,
                semantic_query_sha256=semantic_query_sha256,
                backend_provision_sha256=backend_provision_sha256,
                layout_sha256=LAYOUT_SHA256,
                raw_counterfactual_projection=float(score),
                rank=0,
                rank_percentile=0.0,
            )
        )
    ordered = sorted(
        unranked,
        key=lambda row: (-row.raw_counterfactual_projection, row.candidate_identity_sha256),
    )
    denominator = len(ordered) - 1
    return tuple(
        replace(
            row,
            rank=index + 1,
            rank_percentile=1.0 if denominator == 0 else (denominator - index) / denominator,
        )
        for index, row in enumerate(ordered)
    )


def run_contextual_counterfactual_readout(
    model: nn.Module,
    builder: Stage4InputBuilder,
    compiled_systems: Sequence[CompiledMaterialSystem],
    batch: MaterialSystemBatch,
    query: SemanticQuery,
    *,
    backend_provision_sha256: str,
) -> tuple[SemanticAssessment, ...]:
    """Run exactly N+3 frozen forwards and return one scenario/query ranking."""

    if not is_sha256(backend_provision_sha256):
        raise ValueError("Stage 4 backend provision SHA is invalid")
    validate_stage4_material_inputs(compiled_systems, batch)
    reference = batch.molecular_component_tokens[0, 3]
    positive = _read_last_hidden(
        model, builder.build_anchor(query, reference, positive=True)
    )
    negative = _read_last_hidden(
        model, builder.build_anchor(query, reference, positive=False)
    )
    baseline_input = builder.build_material(
        compiled_systems[0], batch, 0, query, baseline=True
    )
    baseline = _read_last_hidden(model, baseline_input)
    candidate_hidden = [
        _read_last_hidden(
            model,
            builder.build_material(compiled, batch, index, query, baseline=False),
        )
        for index, compiled in enumerate(compiled_systems)
    ]
    return _project_and_rank(
        positive_anchor=positive,
        negative_anchor=negative,
        baseline=baseline,
        candidates=candidate_hidden,
        candidate_identities=[row.candidate_identity for row in compiled_systems],
        material_system_hashes=batch.material_system_hashes,
        scenario_sha256=compiled_systems[0].context_sha256,
        baseline_view_sha256=baseline_input.view_sha256,
        semantic_query_sha256=query.query_sha256,
        backend_provision_sha256=backend_provision_sha256,
    )
