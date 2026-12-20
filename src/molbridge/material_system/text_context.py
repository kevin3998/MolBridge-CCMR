"""Registry-driven text conditioning for formal Stage 3."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import Tensor, nn

from ..artifact_hashing import canonical_json_sha256, is_sha256


EXECUTION_VERSION = "molbridge_stage3_environment_context"
CANDIDATE_START = 256
MOLECULAR_SLOTS = 16
SYSTEM_TEXT = (
    "Read the exact material-system context and the candidate molecular packet. "
    "Keep candidate identity separate from electrolyte components and electrode roles."
)
ACCEPTANCE = {
    "repeat_byte_exact": True,
    "candidate_identity_top1": "all",
    "candidate_cyclic_source_top1": "all",
    "context_leave_one_candidate_out_top1": "all",
    "minimum_context_effect_rms": 1e-4,
    "component_order_invariant": True,
    "target_electrode_bound": True,
    "numeric_conditions_transported": True,
    "numeric_condition_effect_validated": False,
}
ACCEPTANCE_SHA256 = canonical_json_sha256(ACCEPTANCE)


@dataclass(frozen=True)
class TextContextRegistry:
    payload: Mapping[str, Any]
    sha256: str


@dataclass(frozen=True)
class TextContext:
    registry_sha256: str
    salt: tuple[str, str]
    components: tuple[tuple[str, str, str, str, str], ...]
    role_order: tuple[str, ...]
    cell: tuple[str, str]
    electrodes: tuple[tuple[str, str, str], ...]
    target_electrode: tuple[str, str]
    candidate_role: tuple[str, str]
    conditions: tuple[tuple[str, str, str, str], ...]

    def __post_init__(self) -> None:
        if not is_sha256(self.registry_sha256):
            raise ValueError("text context registry SHA is invalid")

    @property
    def sha256(self) -> str:
        return canonical_json_sha256(
            {
                "registry_sha256": self.registry_sha256,
                "salt": self.salt,
                "components": self.components,
                "role_order": self.role_order,
                "cell": self.cell,
                "electrodes": self.electrodes,
                "target_electrode": self.target_electrode,
                "candidate_role": self.candidate_role,
                "conditions": self.conditions,
            }
        )


def validate_text_context_registry(payload: Mapping[str, Any]) -> TextContextRegistry:
    """Validate one versioned menu of allowed Stage 3 environment values."""

    if not isinstance(payload, Mapping) or payload.get("schema_version") != 1:
        raise ValueError("Stage 3 text registry schema is invalid")
    required = (
        "registry_id", "component_roles", "required_component_roles", "component_amount_bases", "numeric_fields", "salts",
        "components", "electrode_materials", "cell_types", "candidate_roles",
    )
    if any(key not in payload for key in required):
        raise ValueError("Stage 3 text registry is incomplete")
    roles = payload["component_roles"]
    required_roles = payload["required_component_roles"]
    amount_bases = payload["component_amount_bases"]
    if (
        not isinstance(payload["registry_id"], str)
        or not isinstance(roles, list)
        or len(roles) != len(set(roles))
        or not roles
        or not isinstance(required_roles, list)
        or not set(required_roles) <= set(roles)
        or not isinstance(amount_bases, list)
        or not amount_bases
        or len(amount_bases) != len(set(amount_bases))
    ):
        raise ValueError("Stage 3 component role registry is invalid")
    for field in ("salts", "components", "electrode_materials", "cell_types", "candidate_roles"):
        values = payload[field]
        if not isinstance(values, Mapping) or not values:
            raise ValueError(f"Stage 3 registry field {field} is invalid")
        for identity, row in values.items():
            if not isinstance(identity, str) or not identity or not isinstance(row, Mapping):
                raise ValueError(f"Stage 3 registry field {field} has an invalid entry")
            if not isinstance(row.get("display_name"), str) or not row["display_name"].strip():
                raise ValueError(f"Stage 3 registry field {field} lacks a display name")
    for row in payload["salts"].values():
        if not isinstance(row.get("species_text"), str) or not row["species_text"].strip():
            raise ValueError("Stage 3 salt species text is invalid")
    for row in payload["components"].values():
        allowed = row.get("allowed_roles")
        if not isinstance(allowed, list) or not allowed or not set(allowed) <= set(roles):
            raise ValueError("Stage 3 component allowed roles are invalid")
    numeric_fields = payload["numeric_fields"]
    if not isinstance(numeric_fields, Mapping) or not numeric_fields:
        raise ValueError("Stage 3 numeric field registry is invalid")
    for row in numeric_fields.values():
        try:
            minimum, maximum = Decimal(str(row["minimum"])), Decimal(str(row["maximum"]))
        except (KeyError, TypeError, ValueError, InvalidOperation) as error:
            raise ValueError("Stage 3 numeric range is invalid") from error
        if (
            not minimum.is_finite() or not maximum.is_finite() or minimum > maximum
            or not isinstance(row.get("display_name"), str)
            or not isinstance(row.get("unit"), str)
        ):
            raise ValueError("Stage 3 numeric range is invalid")
    electrode_ids = set(payload["electrode_materials"])
    for row in payload["cell_types"].values():
        topology = row.get("electrodes")
        if not isinstance(topology, list) or not topology:
            raise ValueError("Stage 3 cell topology is invalid")
        for electrode in topology:
            if (
                not isinstance(electrode, Mapping)
                or electrode.get("material_id") not in electrode_ids
                or not isinstance(electrode.get("role"), str)
                or not electrode["role"].strip()
            ):
                raise ValueError("Stage 3 electrode binding is invalid")
    canonical = json.loads(json.dumps(payload, sort_keys=True))
    return TextContextRegistry(payload=canonical, sha256=canonical_json_sha256(canonical))


def load_text_context_registry(path: str | Path) -> TextContextRegistry:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Stage 3 text registry is unreadable") from error
    return validate_text_context_registry(payload)


def compile_text_context(record: Mapping[str, Any], registry: TextContextRegistry) -> TextContext:
    """Fill the fixed Stage 3 grammar using only registered choices."""

    if not isinstance(record, Mapping) or set(record) != {
        "schema_version", "salt_id", "components", "cell_type", "target_electrode_id", "candidate_role", "conditions"
    } or record.get("schema_version") != 2:
        raise ValueError("Stage 3 environment form is invalid")
    menu = registry.payload
    try:
        salt = menu["salts"][record["salt_id"]]
        cell = menu["cell_types"][record["cell_type"]]
        target_electrode = menu["electrode_materials"][record["target_electrode_id"]]
        candidate_role = menu["candidate_roles"][record["candidate_role"]]
    except (KeyError, TypeError) as error:
        raise ValueError("Stage 3 environment contains an unregistered choice") from error
    raw_components = record["components"]
    if not isinstance(raw_components, list) or not 1 <= len(raw_components) <= 6:
        raise ValueError("Stage 3 environment requires one to six components")
    components = []
    identities = set()
    observed_roles = set()
    for raw in raw_components:
        if not isinstance(raw, Mapping) or set(raw) != {"identity_id", "role", "amount"}:
            raise ValueError("Stage 3 component form is invalid")
        identity, role = raw["identity_id"], raw["role"]
        try:
            entry = menu["components"][identity]
        except (KeyError, TypeError) as error:
            raise ValueError("Stage 3 component identity is unregistered") from error
        amount = raw["amount"]
        if not isinstance(amount, Mapping) or set(amount) != {"value", "basis"}:
            raise ValueError("Stage 3 component amount form is invalid")
        try:
            amount_value = Decimal(str(amount["value"]))
        except (TypeError, ValueError, InvalidOperation) as error:
            raise ValueError("Stage 3 component amount is invalid") from error
        if (
            identity in identities or role not in entry["allowed_roles"]
            or amount["basis"] not in menu["component_amount_bases"]
            or not amount_value.is_finite() or not Decimal(0) <= amount_value <= Decimal(1)
        ):
            raise ValueError("Stage 3 component identity or role is invalid")
        identities.add(identity)
        observed_roles.add(role)
        components.append((identity, entry["display_name"], role, _decimal_text(amount_value), amount["basis"]))
    if not set(menu["required_component_roles"]) <= observed_roles:
        raise ValueError("Stage 3 environment lacks a required component role")
    role_rank = {role: index for index, role in enumerate(menu["component_roles"])}
    if len({row[4] for row in components}) != 1 or sum(Decimal(row[3]) for row in components) != Decimal(1):
        raise ValueError("Stage 3 component amounts must share one basis and sum to one")
    components.sort(key=lambda row: (role_rank[row[2]], row[0]))
    raw_conditions = record["conditions"]
    if not isinstance(raw_conditions, Mapping):
        raise ValueError("Stage 3 conditions form is invalid")
    conditions = []
    for field, raw in raw_conditions.items():
        if field not in menu["numeric_fields"] or not isinstance(raw, Mapping) or set(raw) != {"value", "unit"}:
            raise ValueError("Stage 3 condition is unregistered or malformed")
        rule = menu["numeric_fields"][field]
        try:
            value = Decimal(str(raw["value"]))
        except (TypeError, ValueError, InvalidOperation) as error:
            raise ValueError("Stage 3 condition value is invalid") from error
        if (
            raw["unit"] != rule["unit"] or not value.is_finite()
            or value < Decimal(str(rule["minimum"])) or value > Decimal(str(rule["maximum"]))
        ):
            raise ValueError("Stage 3 condition is outside its registered range")
        conditions.append((field, rule["display_name"], _decimal_text(value), rule["unit"]))
    conditions.sort(key=lambda row: list(menu["numeric_fields"]).index(row[0]))
    electrodes = tuple(
        (
            row["material_id"],
            menu["electrode_materials"][row["material_id"]]["display_name"],
            row["role"],
        )
        for row in cell["electrodes"]
    )
    if record["target_electrode_id"] not in {row[0] for row in electrodes}:
        raise ValueError("Stage 3 target electrode is not present in the selected cell")
    return TextContext(
        registry_sha256=registry.sha256,
        salt=(salt["display_name"], salt["species_text"]),
        components=tuple(components),
        role_order=tuple(menu["component_roles"]),
        cell=(str(record["cell_type"]), cell["display_name"]),
        electrodes=electrodes,
        target_electrode=(str(record["target_electrode_id"]), target_electrode["display_name"]),
        candidate_role=(str(record["candidate_role"]), candidate_role["display_name"]),
        conditions=tuple(conditions),
    )


def _decimal_text(value: Decimal) -> str:
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def render_context(context: TextContext) -> str:
    lines = ["Material-system context:", f"Salt: {context.salt[0]} ({context.salt[1]})."]
    lines.extend(
        f"Component: {name}. Role: {role}. Amount: {value} {basis}."
        for _, name, role, value, basis in context.components
    )
    lines.append(f"Cell type: {context.cell[1]}.")
    lines.extend(f"Electrode: {name}. Role: {role}." for _, name, role in context.electrodes)
    lines.append(f"Interaction target electrode: {context.target_electrode[1]}.")
    lines.extend(
        (
            f"Candidate role: {context.candidate_role[1]}.",
        )
    )
    lines.extend(f"Condition: {name}. Value: {value} {unit}." for _, name, value, unit in context.conditions)
    lines.extend((
        "Numerical conditions are transported as text; their semantic effect is not yet validated.",
        "Candidate molecular structure packet follows.",
    ))
    return "\n".join(lines)


@dataclass(frozen=True)
class TextConditioningBatch:
    inputs_embeds: Tensor
    attention_mask: Tensor
    position_ids: Tensor
    candidate_spans: tuple[tuple[int, int], ...]
    context_texts: tuple[str, ...]
    context_sha256s: tuple[str, ...]


class TextContextInputBuilder:
    def __init__(self, *, tokenizer, token_embedding: nn.Module | Callable[[Tensor], Tensor]):
        if getattr(tokenizer, "padding_side", None) != "right":
            raise ValueError("Stage 3 tokenizer must use right padding")
        self.tokenizer = tokenizer
        self.token_embedding = token_embedding
        self.im_start = self._special("<|im_start|>")
        self.im_end = self._special("<|im_end|>")

    def _special(self, token: str) -> int:
        value = self.tokenizer.convert_tokens_to_ids(token)
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"tokenizer does not define {token}")
        return value

    def _ids(self, text: str) -> list[int]:
        values = self.tokenizer.encode(text, add_special_tokens=False)
        if not isinstance(values, list) or not all(isinstance(x, int) and x >= 0 for x in values):
            raise ValueError("tokenizer returned invalid IDs")
        return values

    def _embed(self, ids: Sequence[int], reference: Tensor) -> Tensor:
        output = self.token_embedding(torch.tensor(ids, dtype=torch.long, device=reference.device))
        if output.ndim != 2 or output.shape[1] != reference.shape[1]:
            raise ValueError("token and molecular hidden widths differ")
        return output

    def build(self, candidate_packets: Tensor, contexts: Sequence[TextContext]) -> TextConditioningBatch:
        if candidate_packets.ndim != 3 or candidate_packets.shape[1] != MOLECULAR_SLOTS:
            raise ValueError("candidate packets must have shape [B,16,H]")
        if len(contexts) != candidate_packets.shape[0] or not torch.isfinite(candidate_packets).all():
            raise ValueError("candidate/context batch differs or is non-finite")
        batch, _, width = candidate_packets.shape
        total = CANDIDATE_START + MOLECULAR_SLOTS
        inputs = candidate_packets.new_zeros((batch, total, width))
        mask = torch.zeros((batch, total), dtype=torch.long, device=candidate_packets.device)
        positions = torch.zeros_like(mask)
        texts = []
        for index, context in enumerate(contexts):
            text = render_context(context)
            ids = [self.im_start] + self._ids("system\n" + SYSTEM_TEXT + "\n") + [self.im_end]
            ids += self._ids("\n") + [self.im_start] + self._ids("user\n" + text + "\n")
            if len(ids) > CANDIDATE_START:
                raise ValueError("Stage 3 text exceeds the fixed candidate boundary")
            prefix = self._embed(ids, candidate_packets[index])
            inputs[index, : len(ids)] = prefix
            inputs[index, CANDIDATE_START:total] = candidate_packets[index].to(dtype=prefix.dtype)
            mask[index, : len(ids)] = 1
            mask[index, CANDIDATE_START:total] = 1
            positions[index, : len(ids)] = torch.arange(len(ids), device=positions.device)
            positions[index, CANDIDATE_START:total] = torch.arange(CANDIDATE_START, total, device=positions.device)
            texts.append(text)
        return TextConditioningBatch(
            inputs_embeds=inputs,
            attention_mask=mask,
            position_ids=positions,
            candidate_spans=tuple((CANDIDATE_START, total) for _ in contexts),
            context_texts=tuple(texts),
            context_sha256s=tuple(context.sha256 for context in contexts),
        )


@torch.inference_mode()
def condition_candidate_hidden(model: nn.Module, batch: TextConditioningBatch) -> Tensor:
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("Stage 3 requires a fully frozen eval-mode backend")
    output = model(
        inputs_embeds=batch.inputs_embeds, attention_mask=batch.attention_mask,
        position_ids=batch.position_ids, use_cache=False,
        output_hidden_states=True, return_dict=True,
    )
    final = output.hidden_states[-1]
    hidden = torch.stack([final[i, start:end] for i, (start, end) in enumerate(batch.candidate_spans)])
    if hidden.shape[1:] != (MOLECULAR_SLOTS, batch.inputs_embeds.shape[-1]) or not torch.isfinite(hidden).all():
        raise ValueError("Stage 3 conditioned hidden is invalid")
    return hidden.float().cpu()
