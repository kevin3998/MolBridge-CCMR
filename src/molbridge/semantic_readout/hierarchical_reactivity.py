"""Frozen S1→S4 candidate–electrode reactivity readout for MolBridge."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import torch
from safetensors.torch import load_file
from torch import Tensor, nn
import torch.nn.functional as F

from ..material_system.packet import (
    CompiledMaterialSystem,
    ELECTRODE_REGISTRY,
    MaterialSystemBatch,
)
from ..material_system.text_context import TextContext, TextContextInputBuilder
from .contextual_counterfactual import (
    ASSESSMENT_START,
    CANDIDATE_END,
    CANDIDATE_START,
    MAX_TOTAL_LENGTH,
    PREFIX_BOUNDARY,
    QUERY_START,
    Stage4InputBuilder,
)

S1_LABELS = ("present", "absent", "uncertain")
IR2_LABELS = ("likely", "unlikely", "uncertain")
IR3_LABELS = (
    "proton_transfer",
    "reductive_decomposition",
    "no_clear_direct_reaction",
    "uncertain",
)
ROTATIONS = ((0, 1, 2), (2, 0, 1), (1, 2, 0))
S1_QUESTION = (
    "Does the candidate contain a protic heteroatom-hydrogen group, such as "
    "O-H, S-H, or N-H, that can donate a proton?"
)
IR2_QUERY = (
    "Verified upstream S1 structural fact: a protic heteroatom-hydrogen group is {s1}.\n"
    "IR2 interaction readout. Considering only direct chemical interaction with lithium metal "
    "in the supplied cell, classify the expected direct candidate-lithium reaction as likely, "
    "unlikely, or uncertain.\n"
)
IR3_QUERY = (
    "Verified upstream S1 structural fact: a protic heteroatom-hydrogen group is {s1}.\n"
    "Verified upstream IR2 interaction readout: direct candidate-lithium reaction is {ir2}.\n"
    "IR3 mechanism readout. Considering only direct chemical interaction with lithium metal in "
    "the supplied cell, classify the best-supported mechanism as proton transfer, reductive "
    "decomposition, no clear direct reaction, or uncertain.\n"
)
TARGET_IDENTITY_LABELS = ("li_metal", "cu_metal")
STAGE3_CONDITIONED_SYSTEM_TEXT = (
    "Read the supplied Stage 3 packet as one candidate molecular structure conditioned on one "
    "registered material environment. Use the target electrode encoded in the packet."
)
LEGACY_STAGE3_TARGET_QUERY = (
    "Stage 3 factual readout. Which registered interaction target electrode is encoded in the "
    "conditioned packet: li_metal or cu_metal?\n"
)
LEGACY_STAGE3_IR2_QUERY = (
    "Verified upstream S1 structural fact: a protic heteroatom-hydrogen group is {s1}.\n"
    "IR2 interaction readout. Considering only direct chemical interaction between the candidate "
    "and the registered target electrode encoded in the Stage 3 packet, classify the expected "
    "direct reaction as likely, unlikely, or uncertain.\n"
)
STAGE3_TARGET_QUERY = (
    "Stage 3 factual readout. Which registered interaction target electrode is supplied in the "
    "material-system context: li_metal or cu_metal?\n"
)
STAGE3_IR2_QUERY = (
    "Verified upstream S1 structural fact: a protic heteroatom-hydrogen group is {s1}.\n"
    "IR2 interaction readout. Considering only direct chemical interaction between the candidate "
    "and the registered target electrode in the material-system context, classify the expected "
    "direct reaction as likely, unlikely, or uncertain.\n"
)
STAGE3_IR3_QUERY = (
    "Verified upstream S1 structural fact: a protic heteroatom-hydrogen group is {s1}.\n"
    "Verified upstream IR2 interaction readout: direct reaction with the registered target "
    "electrode is {ir2}.\nIR3 mechanism readout. Classify the best-supported mechanism as "
    "proton transfer, reductive decomposition, no clear direct reaction, or uncertain.\n"
)


@dataclass(frozen=True)
class StagePrediction:
    label: str
    probabilities: tuple[float, ...]
    margin: float


@dataclass(frozen=True)
class HierarchicalReactivityAssessment:
    s1: StagePrediction
    ir2: StagePrediction
    ir3: StagePrediction
    s4_label: str
    s4_reason: str
    s1_mapping_invariant: bool


@dataclass(frozen=True)
class HierarchicalInput:
    inputs_embeds: Tensor
    attention_mask: Tensor
    position_ids: Tensor
    readout_index: int


class FrozenLinearReadout:
    """A content-validated linear head over an L2-normalized frozen hidden state."""

    def __init__(self, weight: Tensor, bias: Tensor, labels: Sequence[str]) -> None:
        if weight.ndim != 2 or bias.shape != (weight.shape[0],):
            raise ValueError("linear readout tensors have incompatible shapes")
        if len(labels) != weight.shape[0] or len(set(labels)) != len(labels):
            raise ValueError("linear readout labels differ from its output dimension")
        if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
            raise ValueError("linear readout contains non-finite values")
        self.weight = weight.detach()
        self.bias = bias.detach()
        self.labels = tuple(labels)

    @classmethod
    def load(cls, path: str | Path, labels: Sequence[str], device: str | torch.device):
        state = load_file(str(Path(path).expanduser().resolve()), device=str(device))
        if set(state) != {"weight", "bias"}:
            raise ValueError("linear readout checkpoint must contain only weight and bias")
        return cls(state["weight"], state["bias"], labels)

    def predict(self, hidden: Tensor) -> StagePrediction:
        if hidden.ndim != 1 or hidden.shape[0] != self.weight.shape[1]:
            raise ValueError("linear readout hidden size differs")
        hidden = F.normalize(hidden.float(), dim=0).to(self.weight.device)
        probabilities = F.linear(hidden, self.weight.float(), self.bias.float()).softmax(0)
        order = probabilities.argsort(descending=True)
        return StagePrediction(
            label=self.labels[int(order[0])],
            probabilities=tuple(float(x) for x in probabilities),
            margin=float(probabilities[order[0]] - probabilities[order[1]]),
        )


class HierarchicalReactivityInputBuilder(Stage4InputBuilder):
    """Use text for fixed context and reserve the MolBridge packet for the candidate."""

    def __init__(self, *, tokenizer, token_embedding, background_identities: Mapping[str, str]):
        super().__init__(tokenizer=tokenizer, token_embedding=token_embedding)
        required = {"solvent", "diluent", "salt_anion"}
        if set(background_identities) != required or any(not value.strip() for value in background_identities.values()):
            raise ValueError("background identities must define solvent, diluent and salt_anion")
        self.background_identities = dict(background_identities)
        ids = [self._ids(label) for label in "ABC"]
        if any(len(values) != 1 for values in ids):
            raise ValueError("A, B and C must each be one tokenizer token")
        self.choice_token_ids = tuple(values[0] for values in ids)

    def _material_prefix(self, compiled, batch, index, *, baseline=False):
        if baseline:
            raise ValueError("hierarchical readout requires a candidate packet")
        reference = batch.molecular_component_tokens[index, 3]
        segments = [self._embed(self._chat_prefix(anchor=False), reference)]
        for component in compiled.canonical["molecular_components"][:3]:
            role = component["role"]
            text = (
                f"Known molecular component. Role: {role}. Identity: "
                f"{self.background_identities[role]}. {self._amount_text(component['amount'])}\n"
            )
            segments.append(self._embed(self._ids(text), reference))
        ionic = compiled.canonical["ionic_species"][0]
        salt = compiled.canonical["salt_relation"]
        segments.append(self._embed(self._ids(
            "Known salt: LiFSI. Ionic species. Element: Li. Formal charge: "
            f"{ionic['formal_charge']:+d}. Stoichiometry: {ionic['stoichiometry']}. "
            f"Salt anion component index: {salt['anion_component_index']}. "
            f"Anion formal charge: {salt['anion_formal_charge']:+d}. "
            f"Anion stoichiometry: {salt['anion_stoichiometry']}.\n"
        ), reference))
        cell = compiled.canonical["cell"]
        text = f"Cell type: {cell['type']}.\n"
        for electrode in cell["electrodes"]:
            material = ELECTRODE_REGISTRY["materials"][electrode["material"]]
            text += (
                f"Electrode role: {electrode['role']}. Material: "
                f"{electrode['material']}. Formula: {material['formula']}.\n"
            )
        text += "".join(self._condition_text(x) for x in compiled.canonical["conditions"])
        text += "Candidate additive state: present. Candidate molecular structure packet follows.\n"
        segments.append(self._embed(self._ids(text), reference))
        prefix = torch.cat(segments)
        if len(prefix) > PREFIX_BOUNDARY:
            raise ValueError("hierarchical material prefix exceeds its fixed boundary")
        return prefix

    def build(self, compiled: CompiledMaterialSystem, batch: MaterialSystemBatch, index: int, query: str) -> HierarchicalInput:
        reference = batch.molecular_component_tokens[index, 3]
        prefix = self._material_prefix(compiled, batch, index)
        query_embeddings = self._embed(self._ids(query) + [self.im_end_id] + self._ids("\n"), reference)
        if len(query_embeddings) > ASSESSMENT_START - QUERY_START:
            raise ValueError("hierarchical query exceeds its fixed boundary")
        assistant = self._embed([self.im_start_id] + self._ids("assistant\n"), reference)
        total = ASSESSMENT_START + len(assistant)
        if total > MAX_TOTAL_LENGTH:
            raise ValueError("hierarchical prompt exceeds maximum length")
        inputs = reference.new_zeros((1, total, reference.shape[1]))
        attention = torch.zeros((1, total), dtype=torch.long, device=reference.device)
        positions = torch.arange(total, device=reference.device).unsqueeze(0)
        for start, values in ((0, prefix), (CANDIDATE_START, reference), (QUERY_START, query_embeddings), (ASSESSMENT_START, assistant)):
            inputs[:, start:start + len(values)] = values
            attention[:, start:start + len(values)] = 1
        return HierarchicalInput(inputs, attention, positions, total - 1)

    def build_s1(self, compiled, batch, index, mapping: Sequence[str]):
        mapping_text = "; ".join(f"{letter}={meaning}" for letter, meaning in zip("ABC", mapping))
        query = (
            f"Atomic scientific readout. {S1_QUESTION}\nLabel mapping: {mapping_text}. "
            "Output exactly one label: A, B, or C.\n"
        )
        return self.build(compiled, batch, index, query)

    def build_ir2(self, compiled, batch, index, s1):
        return self.build(compiled, batch, index, IR2_QUERY.format(s1=s1))

    def build_ir3(self, compiled, batch, index, s1, ir2):
        return self.build(compiled, batch, index, IR3_QUERY.format(s1=s1, ir2=ir2))


class Stage3TextReadoutBuilder(Stage4InputBuilder):
    """Append a readout query to explicit Stage 3 context plus one candidate packet."""

    def __init__(self, *, tokenizer, token_embedding):
        super().__init__(tokenizer=tokenizer, token_embedding=token_embedding)
        self.stage3_builder = TextContextInputBuilder(
            tokenizer=tokenizer, token_embedding=token_embedding
        )

    def build(self, packet: Tensor, context: TextContext, query: str) -> HierarchicalInput:
        base = self.stage3_builder.build(packet.unsqueeze(0), (context,))
        query_embeddings = self._embed(
            self._ids(query) + [self.im_end_id] + self._ids("\n"), packet
        )
        assistant = self._embed(
            [self.im_start_id] + self._ids("assistant\n"), packet
        )
        if len(query_embeddings) > ASSESSMENT_START - QUERY_START:
            raise ValueError("Stage 3 readout query exceeds its fixed boundary")
        total = ASSESSMENT_START + len(assistant)
        inputs = packet.new_zeros((1, total, packet.shape[1]))
        attention = torch.zeros((1, total), dtype=torch.long, device=packet.device)
        positions = torch.arange(total, device=packet.device).unsqueeze(0)
        prefix_length = base.inputs_embeds.shape[1]
        inputs[:, :prefix_length] = base.inputs_embeds
        attention[:, :prefix_length] = base.attention_mask
        for start, values in ((QUERY_START, query_embeddings), (ASSESSMENT_START, assistant)):
            inputs[:, start : start + len(values)] = values
            attention[:, start : start + len(values)] = 1
        return HierarchicalInput(inputs, attention, positions, total - 1)

    def build_target_identity(self, packet: Tensor, context: TextContext) -> HierarchicalInput:
        return self.build(packet, context, STAGE3_TARGET_QUERY)

    def build_ir2(self, packet: Tensor, context: TextContext, s1: str) -> HierarchicalInput:
        return self.build(packet, context, STAGE3_IR2_QUERY.format(s1=s1))

    def build_ir3(self, packet: Tensor, context: TextContext, s1: str, ir2: str) -> HierarchicalInput:
        return self.build(packet, context, STAGE3_IR3_QUERY.format(s1=s1, ir2=ir2))


class Stage3ConditionedReadoutBuilder(Stage4InputBuilder):
    """Legacy two-pass diagnostic builder retained to reproduce superseded artifacts."""

    def build(self, packet: Tensor, query: str) -> HierarchicalInput:
        if packet.ndim != 2 or packet.shape[0] != CANDIDATE_END - CANDIDATE_START:
            raise ValueError("Stage 3 packet must have shape [16,H]")
        if not torch.isfinite(packet).all():
            raise ValueError("Stage 3 packet is non-finite")
        prefix_ids = (
            [self.im_start_id]
            + self._ids("system\n" + STAGE3_CONDITIONED_SYSTEM_TEXT + "\n")
            + [self.im_end_id]
            + self._ids("\n")
            + [self.im_start_id]
            + self._ids("user\nStage 3 conditioned candidate packet follows.\n")
        )
        prefix = self._embed(prefix_ids, packet)
        query_embeddings = self._embed(
            self._ids(query) + [self.im_end_id] + self._ids("\n"), packet
        )
        assistant = self._embed([self.im_start_id] + self._ids("assistant\n"), packet)
        if len(prefix) > CANDIDATE_START or len(query_embeddings) > ASSESSMENT_START - QUERY_START:
            raise ValueError("Stage 3 conditioned readout text exceeds its fixed boundary")
        total = ASSESSMENT_START + len(assistant)
        inputs = packet.new_zeros((1, total, packet.shape[1]))
        attention = torch.zeros((1, total), dtype=torch.long, device=packet.device)
        positions = torch.arange(total, device=packet.device).unsqueeze(0)
        for start, values in (
            (0, prefix),
            (CANDIDATE_START, packet),
            (QUERY_START, query_embeddings),
            (ASSESSMENT_START, assistant),
        ):
            inputs[:, start : start + len(values)] = values
            attention[:, start : start + len(values)] = 1
        return HierarchicalInput(inputs, attention, positions, total - 1)

    def build_target_identity(self, packet: Tensor) -> HierarchicalInput:
        return self.build(packet, LEGACY_STAGE3_TARGET_QUERY)

    def build_ir2(self, packet: Tensor, s1: str) -> HierarchicalInput:
        return self.build(packet, LEGACY_STAGE3_IR2_QUERY.format(s1=s1))

    def build_ir3(self, packet: Tensor, s1: str, ir2: str) -> HierarchicalInput:
        return self.build(packet, STAGE3_IR3_QUERY.format(s1=s1, ir2=ir2))


def _hidden(model: nn.Module, value: HierarchicalInput) -> Tensor:
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("hierarchical readout requires a fully frozen eval-mode backend")
    backend = getattr(model, "model", model)
    output = backend(
        inputs_embeds=value.inputs_embeds,
        attention_mask=value.attention_mask,
        position_ids=value.position_ids,
        use_cache=False,
        return_dict=True,
    )
    hidden = output.last_hidden_state[0, value.readout_index].float()
    if hidden.ndim != 1 or not torch.isfinite(hidden).all():
        raise FloatingPointError("hierarchical readout hidden state is invalid")
    return hidden


def _s1(model, builder, compiled, batch, index):
    scores = {label: [] for label in S1_LABELS}
    rotation_predictions = []
    token_ids = torch.tensor(builder.choice_token_ids, device=batch.molecular_component_tokens.device)
    for rotation in ROTATIONS:
        mapping = tuple(S1_LABELS[i] for i in rotation)
        hidden = _hidden(model, builder.build_s1(compiled, batch, index, mapping))
        logits = F.linear(hidden, model.lm_head.weight.index_select(0, token_ids).float())
        log_scores = logits.log_softmax(0)
        for value, score in zip(mapping, log_scores):
            scores[value].append(float(score))
        rotation_predictions.append(mapping[int(log_scores.argmax())])
    means = torch.tensor([sum(scores[label]) / len(scores[label]) for label in S1_LABELS])
    probabilities = means.softmax(0)
    order = probabilities.argsort(descending=True)
    return StagePrediction(S1_LABELS[int(order[0])], tuple(float(x) for x in probabilities), float(probabilities[order[0]] - probabilities[order[1]])), len(set(rotation_predictions)) == 1


def protic_heteroatom_h_fact(molecule) -> StagePrediction:
    """Read the registered S1 fact directly from the source molecular graph."""

    if molecule is None or not hasattr(molecule, "GetAtoms"):
        raise ValueError("S1 requires a parsed source molecular graph")
    present = any(
        atom.GetAtomicNum() in {7, 8, 16} and atom.GetTotalNumHs() > 0
        for atom in molecule.GetAtoms()
    )
    probabilities = (1.0, 0.0, 0.0) if present else (0.0, 1.0, 0.0)
    return StagePrediction("present" if present else "absent", probabilities, 1.0)


def noncompensatory_s4(ir2: str, ir3: str) -> tuple[str, str]:
    if ir2 == "uncertain" or ir3 == "uncertain":
        return "uncertain", "upstream_uncertain"
    if ir2 == "likely" and ir3 == "proton_transfer":
        return "high", "direct_proton_transfer_to_lithium"
    if ir2 == "unlikely" and ir3 == "no_clear_direct_reaction":
        return "low", "concordant_no_clear_direct_reaction"
    if ir3 == "reductive_decomposition":
        return "uncertain", "reductive_outcome_or_persistence_not_supplied"
    return "uncertain", "upstream_conflict"


@torch.inference_mode()
def run_hierarchical_reactivity_readout(model, builder, compiled, batch, index, ir2_head, ir3_head, *, s1=None):
    if s1 is None:
        s1, invariant = _s1(model, builder, compiled, batch, index)
    else:
        if not isinstance(s1, StagePrediction) or s1.label not in S1_LABELS:
            raise ValueError("verified S1 input is invalid")
        invariant = True
    ir2 = ir2_head.predict(_hidden(model, builder.build_ir2(compiled, batch, index, s1.label)))
    ir3 = ir3_head.predict(_hidden(model, builder.build_ir3(compiled, batch, index, s1.label, ir2.label)))
    s4, reason = noncompensatory_s4(ir2.label, ir3.label)
    return HierarchicalReactivityAssessment(s1, ir2, ir3, s4, reason, invariant)


@torch.inference_mode()
def run_stage3_text_hierarchical_reactivity_readout(
    model, builder, packet, context, ir2_head, ir3_head, *, s1
):
    """Run the qualified Li-target hierarchy over explicit context and one Stage 2 adapter packet."""

    if context.target_electrode[0] != "li_metal":
        raise ValueError("Stage 3 IR2/IR3 heads are qualified only for li_metal")
    if not isinstance(s1, StagePrediction) or s1.label not in S1_LABELS:
        raise ValueError("verified S1 input is invalid")
    ir2 = ir2_head.predict(_hidden(model, builder.build_ir2(packet, context, s1.label)))
    ir3 = ir3_head.predict(
        _hidden(model, builder.build_ir3(packet, context, s1.label, ir2.label))
    )
    s4, reason = noncompensatory_s4(ir2.label, ir3.label)
    return HierarchicalReactivityAssessment(s1, ir2, ir3, s4, reason, True)
