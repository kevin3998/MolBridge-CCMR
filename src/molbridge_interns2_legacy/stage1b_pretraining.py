from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .data_schema import MolecularGraph
from .hierarchical_motif_builder import collate_hierarchical_graphs
from .hierarchy_schema import HierarchicalMotif, MotifBuildResult, MotifBuildStatus
from .level_qformer import HierarchicalGraphTokenModel, HierarchicalTokenOutput
from .stage1b_structure_targets import (
    ATOM_FEATURE_CARDINALITIES,
    BOND_FEATURE_CARDINALITIES,
)


@dataclass
class Stage1BTrainingBatch:
    hierarchy: Any
    corrupted_hierarchy: Any | None
    corruption_indices: Tensor
    targets: dict[str, Tensor]
    descriptor_mean: Tensor
    descriptor_std: Tensor

    def to(self, device: Any) -> "Stage1BTrainingBatch":
        self.hierarchy.to(device)
        if self.corrupted_hierarchy is not None:
            self.corrupted_hierarchy.to(device)
        self.corruption_indices = self.corruption_indices.to(device)
        self.targets = {key: value.to(device) for key, value in self.targets.items()}
        self.descriptor_mean = self.descriptor_mean.to(device)
        self.descriptor_std = self.descriptor_std.to(device)
        return self


def _graph_from_payload(record: Mapping[str, Any], *, corrupted: bool) -> MolecularGraph:
    prefix = "corrupted_" if corrupted else ""
    molecule_id = str(record["molecule_id"])
    if corrupted:
        molecule_id += "__corrupted"
    return MolecularGraph(
        x=record[f"{prefix}x"],
        edge_index=record[f"{prefix}edge_index"],
        edge_attr=record[f"{prefix}edge_attr"],
        molecule_id=molecule_id,
        canonical_smiles=str(record[f"{prefix}canonical_smiles"]),
        net_charge=int(record.get("net_charge", 0)),
    )


def _motif_result_from_payload(
    record: Mapping[str, Any],
    graph: MolecularGraph,
    *,
    corrupted: bool,
) -> MotifBuildResult:
    prefix = "corrupted_" if corrupted else ""
    membership = record[f"{prefix}motif_atom_index"]
    ptr = record[f"{prefix}motif_atom_ptr"]
    masks = record[f"{prefix}motif_source_mask"]
    motifs = tuple(
        HierarchicalMotif(
            atom_indices=tuple(
                int(value)
                for value in membership[int(ptr[index]) : int(ptr[index + 1])].tolist()
            ),
            source_mask=int(masks[index]),
        )
        for index in range(len(masks))
    )
    return MotifBuildResult(
        status=MotifBuildStatus.OK,
        molecule_id=graph.molecule_id,
        motifs=motifs,
        graph=graph,
        raw_motif_count=len(motifs),
    )


class Stage1BCollator:
    def __init__(self, descriptor_mean: Tensor, descriptor_std: Tensor):
        self.descriptor_mean = torch.as_tensor(descriptor_mean, dtype=torch.float32)
        self.descriptor_std = torch.as_tensor(descriptor_std, dtype=torch.float32)
        if self.descriptor_mean.shape != (10,) or self.descriptor_std.shape != (10,):
            raise ValueError("Stage 1B descriptor statistics must have shape [10].")

    def __call__(self, records: Sequence[Mapping[str, Any]]) -> Stage1BTrainingBatch:
        if not records:
            raise ValueError("Stage1BCollator requires at least one record.")
        correct_results = []
        corrupted_results = []
        corruption_indices = []
        for index, record in enumerate(records):
            graph = _graph_from_payload(record, corrupted=False)
            correct_results.append(
                _motif_result_from_payload(record, graph, corrupted=False)
            )
            if bool(record["corruption_available"]):
                corrupted_graph = _graph_from_payload(record, corrupted=True)
                corrupted_results.append(
                    _motif_result_from_payload(record, corrupted_graph, corrupted=True)
                )
                corruption_indices.append(index)
        target_keys = sorted(
            key.removeprefix("target_")
            for key in records[0]
            if key.startswith("target_")
        )
        targets = {
            key: torch.stack([record[f"target_{key}"] for record in records])
            for key in target_keys
        }
        return Stage1BTrainingBatch(
            hierarchy=collate_hierarchical_graphs(correct_results),
            corrupted_hierarchy=(
                collate_hierarchical_graphs(corrupted_results)
                if corrupted_results
                else None
            ),
            corruption_indices=torch.tensor(corruption_indices, dtype=torch.long),
            targets=targets,
            descriptor_mean=self.descriptor_mean.clone(),
            descriptor_std=self.descriptor_std.clone(),
        )


class _PredictionHead(nn.Module):
    def __init__(self, hidden_dim: int, output_dim: int):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, output_dim))

    def forward(self, values: Tensor) -> Tensor:
        return self.layers(values)


class Stage1BAuxiliaryHeads(nn.Module):
    def __init__(self, *, hidden_dim: int = 768):
        super().__init__()
        self.atom_head = _PredictionHead(hidden_dim, sum(ATOM_FEATURE_CARDINALITIES) + 1)
        self.bond_head = _PredictionHead(hidden_dim, sum(BOND_FEATURE_CARDINALITIES) + 1)
        self.motif_head = _PredictionHead(hidden_dim, 3 + 3 + 3 + 8)
        self.descriptor_head = _PredictionHead(hidden_dim, 10)
        self.fingerprint_head = _PredictionHead(hidden_dim, 512)
        self.preference_head = _PredictionHead(hidden_dim, 1)

    def forward(self, tokens: Tensor) -> dict[str, Tensor]:
        if tokens.ndim != 3 or tokens.shape[1:] != (16, 768):
            raise ValueError("Stage 1B auxiliary heads require [B,16,768] tokens.")
        atom_summary = tokens[:, :8].mean(dim=1)
        motif_summary = tokens[:, 8:14].mean(dim=1)
        global_summary = tokens[:, 14:16].mean(dim=1)
        bond_summary = tokens[:, :14].mean(dim=1)
        all_summary = tokens.mean(dim=1)
        atom = self.atom_head(atom_summary)
        bond = self.bond_head(bond_summary)
        motif = self.motif_head(motif_summary)
        return {
            "atom_logits": atom[:, :-1],
            "atom_count_prediction": atom[:, -1],
            "bond_logits": bond[:, :-1],
            "bond_count_prediction": bond[:, -1],
            "motif_presence_logits": motif[:, :3],
            "motif_count_prediction": motif[:, 3:6],
            "motif_coverage_prediction": motif[:, 6:9],
            "motif_size_logits": motif[:, 9:17],
            "descriptor_prediction": self.descriptor_head(global_summary),
            "fingerprint_logits": self.fingerprint_head(all_summary),
            "preference_score": self.preference_head(all_summary).squeeze(-1),
        }


def _soft_histogram_cross_entropy(
    logits: Tensor,
    targets: Tensor,
    cardinalities: tuple[int, ...],
    mask: Tensor | None = None,
) -> Tensor:
    losses = []
    offset = 0
    for cardinality in cardinalities:
        field_logits = logits[:, offset : offset + cardinality]
        field_targets = targets[:, offset : offset + cardinality]
        per_sample = -(field_targets * F.log_softmax(field_logits, dim=-1)).sum(dim=-1)
        if mask is not None:
            selected = per_sample[mask]
            losses.append(selected.mean() if selected.numel() else per_sample.sum() * 0)
        else:
            losses.append(per_sample.mean())
        offset += cardinality
    return torch.stack(losses).mean()


def compute_stage1b_motif_loss_per_sample(
    correct: Mapping[str, Tensor],
    batch: Stage1BTrainingBatch,
) -> Tensor:
    targets = batch.targets
    presence = F.binary_cross_entropy_with_logits(
        correct["motif_presence_logits"],
        targets["motif_presence"],
        reduction="none",
    ).mean(dim=-1)
    counts = F.smooth_l1_loss(
        correct["motif_count_prediction"],
        targets["motif_log_counts"],
        reduction="none",
    ).mean(dim=-1)
    coverage = F.smooth_l1_loss(
        correct["motif_coverage_prediction"],
        targets["motif_coverage"],
        reduction="none",
    ).mean(dim=-1)
    size = -(
        targets["motif_size_histogram"]
        * F.log_softmax(correct["motif_size_logits"], dim=-1)
    ).sum(dim=-1)
    return presence + counts + coverage + size


def compute_stage1b_losses(
    correct: Mapping[str, Tensor],
    corrupted: Mapping[str, Tensor] | None,
    batch: Stage1BTrainingBatch,
) -> dict[str, Tensor]:
    targets = batch.targets
    atom = _soft_histogram_cross_entropy(
        correct["atom_logits"], targets["atom_histogram"], ATOM_FEATURE_CARDINALITIES
    ) + F.smooth_l1_loss(
        correct["atom_count_prediction"], torch.log1p(targets["atom_count"].squeeze(-1))
    )
    bond_mask = targets["bond_histogram_mask"].squeeze(-1).bool()
    bond = _soft_histogram_cross_entropy(
        correct["bond_logits"],
        targets["bond_histogram"],
        BOND_FEATURE_CARDINALITIES,
        mask=bond_mask,
    ) + F.smooth_l1_loss(
        correct["bond_count_prediction"], torch.log1p(targets["bond_count"].squeeze(-1))
    )
    motif = compute_stage1b_motif_loss_per_sample(correct, batch).mean()
    standardized_descriptors = (
        targets["descriptors"] - batch.descriptor_mean
    ) / batch.descriptor_std.clamp_min(1e-8)
    descriptor = F.smooth_l1_loss(
        correct["descriptor_prediction"], standardized_descriptors
    )
    fingerprint = F.binary_cross_entropy_with_logits(
        correct["fingerprint_logits"], targets["morgan_fingerprint"]
    )
    if corrupted is not None and batch.corruption_indices.numel():
        correct_scores = correct["preference_score"][batch.corruption_indices]
        preference = F.softplus(
            0.2 - correct_scores + corrupted["preference_score"]
        ).mean()
    else:
        preference = correct["preference_score"].sum() * 0
    total = atom + bond + motif + 0.5 * descriptor + fingerprint + preference
    return {
        "atom": atom,
        "bond": bond,
        "motif": motif,
        "descriptor": descriptor,
        "fingerprint": fingerprint,
        "preference": preference,
        "total": total,
    }


@dataclass(frozen=True)
class Stage1BPretrainingOutput:
    token_output: HierarchicalTokenOutput
    auxiliary: Mapping[str, Tensor]
    corrupted_token_output: HierarchicalTokenOutput | None
    corrupted_auxiliary: Mapping[str, Tensor] | None
    losses: Mapping[str, Tensor]


class Stage1BPretrainingModel(nn.Module):
    def __init__(
        self,
        *,
        token_model: HierarchicalGraphTokenModel,
        heads: Stage1BAuxiliaryHeads,
    ):
        super().__init__()
        self.token_model = token_model
        self.heads = heads

    def forward(self, batch: Stage1BTrainingBatch) -> Stage1BPretrainingOutput:
        token_output = self.token_model(batch.hierarchy)
        auxiliary = self.heads(token_output.tokens)
        corrupted_token_output = None
        corrupted_auxiliary = None
        if batch.corrupted_hierarchy is not None:
            corrupted_token_output = self.token_model(batch.corrupted_hierarchy)
            corrupted_auxiliary = self.heads(corrupted_token_output.tokens)
        losses = compute_stage1b_losses(auxiliary, corrupted_auxiliary, batch)
        return Stage1BPretrainingOutput(
            token_output=token_output,
            auxiliary=auxiliary,
            corrupted_token_output=corrupted_token_output,
            corrupted_auxiliary=corrupted_auxiliary,
            losses=losses,
        )
