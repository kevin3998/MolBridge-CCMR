"""Risk-aware Stage 4 readout using explicit next-token choices.

This V1 path leaves the historical hidden-state projection implementation intact.
It emits separate, uncalibrated evidence axes and never combines them into a
single suitability score.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import torch
from torch import Tensor, nn

from ..artifact_hashing import canonical_json_sha256, is_sha256
from ..material_system.packet import CompiledMaterialSystem, MaterialSystemBatch
from .contextual_counterfactual import (
    ASSESSMENT_START,
    CANDIDATE_START,
    MAX_TOTAL_LENGTH,
    QUERY_START,
    Stage4InputBuilder,
    validate_stage4_material_inputs,
)


EXECUTION_VERSION = "route_b_stage4_risk_aware_direct_choice_v1"
CHOICE_LABELS = ("A", "B", "C")

CAPABILITY = {
    "explicit_next_token_choice_computed": True,
    "separate_evidence_axes_emitted": True,
    "single_compensatory_suitability_score_emitted": False,
    "probability_calibrated": False,
    "scientific_ranking_validated": False,
    "performance_prediction_validated": False,
    "stage2_quality_gate": "blocked",
}

RISK_QUERY_ID = "candidate_electrode_direct_chemical_reactivity_risk_v1"
BENEFIT_QUERY_IDS = (
    "electrochemical_stability_support_v1",
    "ion_transport_support_v1",
    "high_current_support_v1",
)
REQUIRED_QUERY_IDS = (RISK_QUERY_ID, *BENEFIT_QUERY_IDS)


@dataclass(frozen=True)
class DirectChoiceQuery:
    query_id: str
    question: str
    choice_meanings: tuple[str, str, str]

    def __post_init__(self) -> None:
        values = (self.query_id, self.question, *self.choice_meanings)
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("direct-choice query fields must be non-empty text")

    @property
    def query_sha256(self) -> str:
        return canonical_json_sha256(
            {
                "execution_version": EXECUTION_VERSION,
                "query_id": self.query_id,
                "question": self.question,
                "choice_labels": list(CHOICE_LABELS),
                "choice_meanings": list(self.choice_meanings),
            }
        )


DEFAULT_QUERIES = (
    DirectChoiceQuery(
        query_id=RISK_QUERY_ID,
        question=(
            "For the candidate in the supplied electrolyte and cell, assess direct "
            "chemical reactivity with either electrode, including active-material "
            "consumption, gas evolution, corrosive reaction, and sustained parasitic reaction."
        ),
        choice_meanings=(
            "high direct reactivity risk",
            "low direct chemical reactivity risk",
            "insufficient structural or contextual evidence",
        ),
    ),
    DirectChoiceQuery(
        query_id="electrochemical_stability_support_v1",
        question="Assess the candidate's electrochemical-stability contribution in the supplied system.",
        choice_meanings=("favorable", "unfavorable", "insufficient evidence"),
    ),
    DirectChoiceQuery(
        query_id="ion_transport_support_v1",
        question="Assess the candidate's ion-transport contribution in the supplied system.",
        choice_meanings=("favorable", "unfavorable", "insufficient evidence"),
    ),
    DirectChoiceQuery(
        query_id="high_current_support_v1",
        question="Assess the candidate's high-current-performance contribution in the supplied system.",
        choice_meanings=("favorable", "unfavorable", "insufficient evidence"),
    ),
)


@dataclass(frozen=True)
class DirectChoiceInput:
    inputs_embeds: Tensor
    attention_mask: Tensor
    position_ids: Tensor
    readout_index: int
    choice_token_ids: tuple[int, int, int]


@dataclass(frozen=True)
class DirectChoiceAssessment:
    candidate_identity_sha256: str
    material_system_sha256: str
    scenario_sha256: str
    query_id: str
    query_sha256: str
    choice_log_scores: tuple[float, float, float]
    predicted_label: str
    top_two_margin: float

    def __post_init__(self) -> None:
        if self.predicted_label not in CHOICE_LABELS:
            raise ValueError("direct-choice prediction label is invalid")
        if any(
            not is_sha256(value)
            for value in (
                self.candidate_identity_sha256,
                self.material_system_sha256,
                self.scenario_sha256,
                self.query_sha256,
            )
        ):
            raise ValueError("direct-choice provenance hash is invalid")
        if len(self.choice_log_scores) != 3 or not all(
            math.isfinite(value) for value in (*self.choice_log_scores, self.top_two_margin)
        ):
            raise ValueError("direct-choice scores must be finite")


class DirectChoiceInputBuilder(Stage4InputBuilder):
    """Reuse the exact Stage 3 material layout and ask for one explicit label."""

    def __init__(self, *, tokenizer, token_embedding) -> None:
        super().__init__(tokenizer=tokenizer, token_embedding=token_embedding)
        token_ids = tuple(tuple(self._ids(label)) for label in CHOICE_LABELS)
        if any(len(values) != 1 for values in token_ids):
            raise ValueError("A, B and C must each be one tokenizer token")
        self.choice_token_ids = tuple(values[0] for values in token_ids)
        if len(set(self.choice_token_ids)) != 3:
            raise ValueError("A, B and C must map to distinct tokenizer tokens")

    def build_material(
        self,
        compiled: CompiledMaterialSystem,
        batch: MaterialSystemBatch,
        index: int,
        query: DirectChoiceQuery,
    ) -> DirectChoiceInput:
        reference = batch.molecular_component_tokens[index, 3]
        prefix = self._material_prefix(compiled, batch, index, baseline=False)
        choices = " ".join(
            f"{label}: {meaning}."
            for label, meaning in zip(CHOICE_LABELS, query.choice_meanings)
        )
        query_text = (
            f"Decision task: {query.question.strip()} {choices} "
            "Return exactly A, B, or C.\n"
        )
        query_embeddings = self._embed(self._ids(query_text), reference)
        if query_embeddings.shape[0] > ASSESSMENT_START - QUERY_START:
            raise ValueError("direct-choice query exceeds its fixed boundary")
        assistant = self._embed(
            [self.im_start_id] + self._ids("assistant\n"), reference
        )
        total = ASSESSMENT_START + assistant.shape[0]
        if total > MAX_TOTAL_LENGTH:
            raise ValueError("direct-choice prompt exceeds maximum length")

        inputs = reference.new_zeros((1, total, reference.shape[1]))
        attention = torch.zeros((1, total), dtype=torch.long, device=reference.device)
        positions = torch.zeros_like(attention)

        def place(start: int, values: Tensor) -> None:
            end = start + values.shape[0]
            inputs[0, start:end] = values
            attention[0, start:end] = 1
            positions[0, start:end] = torch.arange(start, end, device=reference.device)

        place(0, prefix)
        place(CANDIDATE_START, reference)
        place(QUERY_START, query_embeddings)
        place(ASSESSMENT_START, assistant)
        if not torch.isfinite(inputs).all():
            raise FloatingPointError("direct-choice prompt is non-finite")
        return DirectChoiceInput(
            inputs_embeds=inputs,
            attention_mask=attention,
            position_ids=positions,
            readout_index=total - 1,
            choice_token_ids=self.choice_token_ids,
        )


@torch.inference_mode()
def score_direct_choices(model: nn.Module, causal: DirectChoiceInput) -> tuple[tuple[float, float, float], str, float]:
    """Return relative log scores for the three explicit next-token choices."""

    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("direct-choice readout requires a fully frozen eval-mode backend")
    base_model = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)
    if isinstance(base_model, nn.Module) and isinstance(lm_head, nn.Linear):
        output = base_model(
            inputs_embeds=causal.inputs_embeds,
            attention_mask=causal.attention_mask,
            position_ids=causal.position_ids,
            use_cache=False,
            return_dict=True,
        )
        hidden = output.last_hidden_state[0, causal.readout_index]
        token_ids = torch.tensor(
            causal.choice_token_ids, dtype=torch.long, device=hidden.device
        )
        weight = lm_head.weight.index_select(0, token_ids)
        bias = None if lm_head.bias is None else lm_head.bias.index_select(0, token_ids)
        selected = torch.nn.functional.linear(hidden, weight, bias).float()
    else:
        output = model(
            inputs_embeds=causal.inputs_embeds,
            attention_mask=causal.attention_mask,
            position_ids=causal.position_ids,
            use_cache=False,
            return_dict=True,
        )
        selected = output.logits[0, causal.readout_index][
            list(causal.choice_token_ids)
        ].float()
    if selected.shape != (3,) or not torch.isfinite(selected).all():
        raise FloatingPointError("direct-choice logits are invalid")
    log_scores = torch.log_softmax(selected, dim=0)
    order = torch.argsort(log_scores, descending=True)
    winner = int(order[0])
    margin = float(log_scores[order[0]] - log_scores[order[1]])
    return tuple(float(value) for value in log_scores), CHOICE_LABELS[winner], margin


def run_direct_choice_readout(
    model: nn.Module,
    builder: DirectChoiceInputBuilder,
    compiled_systems: Sequence[CompiledMaterialSystem],
    batch: MaterialSystemBatch,
    queries: Sequence[DirectChoiceQuery] = DEFAULT_QUERIES,
) -> tuple[DirectChoiceAssessment, ...]:
    """Evaluate separate evidence axes without emitting a combined ranking."""

    validate_stage4_material_inputs(compiled_systems, batch)
    if not queries or len({query.query_id for query in queries}) != len(queries):
        raise ValueError("direct-choice queries must be non-empty and uniquely identified")
    rows = []
    for index, compiled in enumerate(compiled_systems):
        for query in queries:
            scores, label, margin = score_direct_choices(
                model, builder.build_material(compiled, batch, index, query)
            )
            rows.append(
                DirectChoiceAssessment(
                    candidate_identity_sha256=compiled.candidate_identity,
                    material_system_sha256=batch.material_system_hashes[index],
                    scenario_sha256=compiled.context_sha256,
                    query_id=query.query_id,
                    query_sha256=query.query_sha256,
                    choice_log_scores=scores,
                    predicted_label=label,
                    top_two_margin=margin,
                )
            )
    return tuple(rows)


def risk_first_decision(
    assessments: Mapping[str, DirectChoiceAssessment],
    *,
    validated_margin_thresholds: Mapping[str, float],
    calibration_manifest_sha256: str | None = None,
    controlled_interphase_evidence_sha256: str | None = None,
) -> dict[str, object]:
    """Apply a non-compensatory risk gate after external calibration."""

    if set(assessments) != set(REQUIRED_QUERY_IDS):
        raise ValueError("risk-first decision requires all four registered axes")
    if (
        not is_sha256(calibration_manifest_sha256)
        or set(validated_margin_thresholds) != set(REQUIRED_QUERY_IDS)
        or any(
            isinstance(value, bool) or not math.isfinite(value) or value < 0
            for value in validated_margin_thresholds.values()
        )
    ):
        return {
            "decision": "blocked_uncalibrated",
            "scientific_recommendation_valid": False,
            "risk_veto_applied": False,
        }
    if any(
        assessments[query_id].top_two_margin < validated_margin_thresholds[query_id]
        for query_id in REQUIRED_QUERY_IDS
    ):
        return {
            "decision": "insufficient_evidence",
            "scientific_recommendation_valid": False,
            "risk_veto_applied": False,
        }

    risk_label = assessments[RISK_QUERY_ID].predicted_label
    if risk_label == "A":
        controlled_exception = is_sha256(controlled_interphase_evidence_sha256)
        return {
            "decision": (
                "mechanism_validation_only"
                if controlled_exception
                else "deprioritized_high_reactivity_risk"
            ),
            "scientific_recommendation_valid": True,
            "risk_veto_applied": not controlled_exception,
        }
    if risk_label != "B":
        return {
            "decision": "insufficient_evidence",
            "scientific_recommendation_valid": False,
            "risk_veto_applied": False,
        }

    benefit_labels = [
        assessments[query_id].predicted_label for query_id in BENEFIT_QUERY_IDS
    ]
    if "C" in benefit_labels:
        decision = "insufficient_evidence"
        valid = False
    elif "B" in benefit_labels:
        decision = "deprioritized_unfavorable_axis"
        valid = True
    else:
        decision = "eligible_for_experimental_validation"
        valid = True
    return {
        "decision": decision,
        "scientific_recommendation_valid": valid,
        "risk_veto_applied": False,
    }
