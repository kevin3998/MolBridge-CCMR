"""Direct ChatML `inputs_embeds` construction for molecular conditioning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch
from torch import Tensor, nn

from .model_loader import NON_THINKING_PREFIX


SYSTEM_TEXT = (
    "You answer only verifiable two-dimensional molecular-structure questions.\n"
    "Do not infer molecular names, applications, mechanisms, or performance."
)

STRUCTURED_FACTS_SYSTEM_TEXT = (
    "Use only the molecular representation immediately above. Give only the "
    "requested structural answer in its exact format. Never give molecule names, "
    "applications, mechanisms, or performance claims."
)


@dataclass(frozen=True)
class MolecularCausalBatch:
    inputs_embeds: Tensor
    attention_mask: Tensor
    position_ids: Tensor
    labels: Tensor
    lengths: tuple[int, ...]
    molecular_spans: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class PreferenceInputPair:
    correct: MolecularCausalBatch
    corrupted: MolecularCausalBatch


@dataclass(frozen=True)
class MolecularGenerationBatch:
    inputs_embeds: Tensor
    attention_mask: Tensor
    position_ids: Tensor
    lengths: tuple[int, ...]
    molecular_spans: tuple[tuple[int, int], ...]


class ChatMLInputBuilder:
    """Compose text-token embeddings around 16 molecular embedding positions."""

    def __init__(
        self,
        *,
        tokenizer,
        token_embedding: nn.Module | Callable[[Tensor], Tensor],
        max_total_length: int = 256,
        system_text: str = SYSTEM_TEXT,
    ) -> None:
        if getattr(tokenizer, "padding_side", None) != "right":
            raise ValueError("Stage 2 tokenizer must use right padding")
        if not isinstance(getattr(tokenizer, "pad_token_id", None), int):
            raise ValueError("Stage 2 tokenizer must define pad_token_id")
        self.tokenizer = tokenizer
        self.token_embedding = token_embedding
        self.max_total_length = max_total_length
        if not isinstance(system_text, str) or not system_text.strip():
            raise ValueError("Stage 2 system text must be non-empty text")
        self.system_text = system_text
        self.im_start_id = self._special_id("<|im_start|>")
        self.im_end_id = self._special_id("<|im_end|>")

    def _special_id(self, token: str) -> int:
        value = self.tokenizer.convert_tokens_to_ids(token)
        if value != {"<|im_start|>": 248045, "<|im_end|>": 248046}[token]:
            raise ValueError(f"tokenizer does not define {token}")
        return value

    def _encode(self, text: str) -> list[int]:
        values = self.tokenizer.encode(text, add_special_tokens=False)
        if not isinstance(values, list) or not all(
            isinstance(value, int) and value >= 0 for value in values
        ):
            raise ValueError("tokenizer.encode must return non-negative integer IDs")
        return values

    def _embed_ids(self, token_ids: Sequence[int], reference: Tensor) -> Tensor:
        ids = torch.tensor(token_ids, dtype=torch.long, device=getattr(getattr(self.token_embedding, "weight", None), "device", reference.device))
        embeddings = self.token_embedding(ids)
        if embeddings.ndim != 2 or embeddings.shape[1] != reference.shape[1]:
            raise ValueError("token embedding hidden size does not match molecular adapter")
        return embeddings.to(device=reference.device, dtype=reference.dtype)

    def _text_segments(
        self,
        question: str,
        answer: str,
    ) -> tuple[list[int], list[int], list[int]]:
        marker = "<|molbridge_packet|>"
        if marker in question or marker in self.system_text:
            raise ValueError("Reserved molecular marker in text")
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": self.system_text},
             {"role": "user", "content": marker + "\n" + question.strip()}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        if rendered.count(marker) != 1 or not rendered.endswith("assistant\n" + NON_THINKING_PREFIX):
            raise ValueError("Unexpected S2 chat template")
        prefix, after_molecule = rendered.split(marker)
        return self._encode(prefix), self._encode(after_molecule), self._encode(answer)

    def build(
        self,
        molecular_embeddings: Tensor,
        *,
        questions: Sequence[str],
        answers: Sequence[str],
        task_types: Sequence[str],
    ) -> MolecularCausalBatch:
        if molecular_embeddings.ndim != 3 or molecular_embeddings.shape[1] != 16:
            raise ValueError("adapted molecular embeddings must have shape [B, 16, H]")
        batch_size = molecular_embeddings.shape[0]
        if not (
            len(questions) == len(answers) == len(task_types) == batch_size
        ):
            raise ValueError("text fields must have one entry per molecular sample")

        sequences: list[Tensor] = []
        sequence_labels: list[Tensor] = []
        spans: list[tuple[int, int]] = []
        for index, (question, answer, task_type) in enumerate(
            zip(questions, answers, task_types)
        ):
            if not isinstance(question, str) or not isinstance(answer, str):
                raise ValueError("question and answer must be strings")
            prefix_ids, suffix_ids, answer_ids = self._text_segments(question, answer)
            target_limit = 96 if task_type == "caption" else 32
            if len(answer_ids) > target_limit:
                raise ValueError(
                    f"{task_type} answer token limit exceeded: "
                    f"{len(answer_ids)} > {target_limit}"
                )
            reference = molecular_embeddings[index]
            prefix_embeddings = self._embed_ids(prefix_ids, reference)
            suffix_embeddings = self._embed_ids(suffix_ids, reference)
            answer_with_end = answer_ids + [self.im_end_id]
            answer_embeddings = self._embed_ids(answer_with_end, reference)
            start = len(prefix_ids)
            end = start + 16
            sequence = torch.cat(
                [
                    prefix_embeddings,
                    reference,
                    suffix_embeddings,
                    answer_embeddings,
                ],
                dim=0,
            )
            if sequence.shape[0] > self.max_total_length:
                raise ValueError(
                    "input exceeds maximum total length; question and target "
                    "are never truncated"
                )
            labels = torch.full(
                (sequence.shape[0],),
                -100,
                dtype=torch.long,
                device=sequence.device,
            )
            labels[-len(answer_with_end) :] = torch.tensor(
                answer_with_end,
                dtype=torch.long,
                device=sequence.device,
            )
            sequences.append(sequence)
            sequence_labels.append(labels)
            spans.append((start, end))

        lengths = tuple(sequence.shape[0] for sequence in sequences)
        padded_length = max(lengths)
        hidden_size = molecular_embeddings.shape[2]
        inputs_embeds = molecular_embeddings.new_zeros(
            (batch_size, padded_length, hidden_size)
        )
        attention_mask = torch.zeros(
            (batch_size, padded_length),
            dtype=torch.long,
            device=molecular_embeddings.device,
        )
        position_ids = torch.zeros_like(attention_mask)
        labels = torch.full_like(attention_mask, -100)
        for index, (sequence, target, length) in enumerate(
            zip(sequences, sequence_labels, lengths)
        ):
            inputs_embeds[index, :length] = sequence
            attention_mask[index, :length] = 1
            position_ids[index, :length] = torch.arange(
                length,
                dtype=torch.long,
                device=position_ids.device,
            )
            labels[index, :length] = target
        return MolecularCausalBatch(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            labels=labels,
            lengths=lengths,
            molecular_spans=tuple(spans),
        )

    def build_generation_prompts(
        self,
        molecular_embeddings: Tensor,
        *,
        questions: Sequence[str],
    ) -> MolecularGenerationBatch:
        if molecular_embeddings.ndim != 3 or molecular_embeddings.shape[1] != 16:
            raise ValueError("adapted molecular embeddings must have shape [B, 16, H]")
        if len(questions) != molecular_embeddings.shape[0]:
            raise ValueError("generation questions must match the molecular batch")
        sequences = []
        spans = []
        for index, question in enumerate(questions):
            if not isinstance(question, str):
                raise ValueError("generation question must be text")
            prefix_ids, suffix_ids, answer_ids = self._text_segments(question, "")
            if answer_ids:
                raise RuntimeError("generation prompt unexpectedly contains an answer")
            reference = molecular_embeddings[index]
            sequence = torch.cat(
                [
                    self._embed_ids(prefix_ids, reference),
                    reference,
                    self._embed_ids(suffix_ids, reference),
                ],
                dim=0,
            )
            if sequence.shape[0] > self.max_total_length:
                raise ValueError(
                    "generation prompt exceeds maximum total length and is not truncated"
                )
            start = len(prefix_ids)
            sequences.append(sequence)
            spans.append((start, start + 16))
        lengths = tuple(sequence.shape[0] for sequence in sequences)
        padded_length = max(lengths)
        inputs_embeds = molecular_embeddings.new_zeros(
            (len(sequences), padded_length, molecular_embeddings.shape[2])
        )
        attention_mask = torch.zeros(
            (len(sequences), padded_length),
            dtype=torch.long,
            device=molecular_embeddings.device,
        )
        position_ids = torch.zeros_like(attention_mask)
        for index, (sequence, length) in enumerate(zip(sequences, lengths)):
            inputs_embeds[index, :length] = sequence
            attention_mask[index, :length] = 1
            position_ids[index, :length] = torch.arange(
                length,
                dtype=torch.long,
                device=position_ids.device,
            )
        return MolecularGenerationBatch(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            lengths=lengths,
            molecular_spans=tuple(spans),
        )


def build_structured_facts_input_builder(
    *,
    tokenizer,
    token_embedding: nn.Module | Callable[[Tensor], Tensor],
    max_total_length: int = 256,
) -> ChatMLInputBuilder:
    """Build the schema-6 input path with its versioned representation anchor."""

    return ChatMLInputBuilder(
        tokenizer=tokenizer,
        token_embedding=token_embedding,
        max_total_length=max_total_length,
        system_text=STRUCTURED_FACTS_SYSTEM_TEXT,
    )


def build_preference_inputs(
    builder: ChatMLInputBuilder,
    correct_embeddings: Tensor,
    corrupted_embeddings: Tensor,
    *,
    questions: Sequence[str],
    answers: Sequence[str],
    task_types: Sequence[str],
) -> PreferenceInputPair:
    if correct_embeddings.shape != corrupted_embeddings.shape:
        raise ValueError("preference molecular tensors must have identical shapes")
    correct = builder.build(
        correct_embeddings,
        questions=questions,
        answers=answers,
        task_types=task_types,
    )
    corrupted = builder.build(
        corrupted_embeddings,
        questions=questions,
        answers=answers,
        task_types=task_types,
    )
    if not (
        torch.equal(correct.labels, corrupted.labels)
        and torch.equal(correct.attention_mask, corrupted.attention_mask)
        and torch.equal(correct.position_ids, corrupted.position_ids)
        and correct.molecular_spans == corrupted.molecular_spans
    ):
        raise RuntimeError("preference text and target paths must be identical")
    return PreferenceInputPair(correct=correct, corrupted=corrupted)
