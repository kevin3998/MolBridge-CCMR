"""Isolated, versioned train and evaluation prompt-template registries."""

from __future__ import annotations

import re
import string
from dataclasses import dataclass
from pathlib import Path

import yaml

from .hashing import canonical_json_sha256
from .schemas import (
    STRUCTURED_FACTS_EVALUATION_TEMPLATE_VERSION,
    STRUCTURED_FACTS_TRAIN_TEMPLATE_VERSION,
    TARGETED_FACTS_EVALUATION_TEMPLATE_VERSION,
    TARGETED_FACTS_TRAIN_TEMPLATE_VERSION,
    TARGETED_EVALUATION_TEMPLATE_VERSION,
    TARGETED_TRAIN_TEMPLATE_VERSION,
    TRAIN_TEMPLATE_VERSION,
)


TASK_TYPES = ("caption", "binary", "count", "local", "preference")


@dataclass(frozen=True)
class PromptTemplate:
    template_id: str
    task_type: str
    text: str
    subtype: str | None = None


class TemplateRegistry:
    def __init__(self, version: str, templates: list[PromptTemplate]) -> None:
        if not version:
            raise ValueError("template registry version is required")
        if len({item.template_id for item in templates}) != len(templates):
            raise ValueError("template registry contains duplicate IDs")
        if any(item.task_type not in TASK_TYPES or not item.text for item in templates):
            raise ValueError("template registry contains an invalid template")
        self.version = version
        self.templates = tuple(templates)
        self.registry_sha256 = canonical_json_sha256(
            {
                "version": version,
                "templates": [
                    {
                        "template_id": item.template_id,
                        "task_type": item.task_type,
                        "text": item.text,
                        **({"subtype": item.subtype} if item.subtype is not None else {}),
                    }
                    for item in templates
                ],
            }
        )

    def for_task(self, task_type: str) -> tuple[PromptTemplate, ...]:
        return tuple(item for item in self.templates if item.task_type == task_type)

    def for_subtype(self, subtype: str) -> tuple[PromptTemplate, ...]:
        return tuple(item for item in self.templates if item.subtype == subtype)


def normalize_template_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().casefold())


def _validate_targeted_task_templates(
    registry: TemplateRegistry,
    task_types: tuple[str, ...],
) -> None:
    formatter = string.Formatter()
    for task_type in task_types:
        for template in registry.for_task(task_type):
            fields = []
            try:
                parsed = tuple(formatter.parse(template.text))
            except ValueError as error:
                raise ValueError("targeted task template format is invalid") from error
            for _literal, field_name, format_spec, conversion in parsed:
                if field_name is None:
                    continue
                fields.append(field_name)
                if format_spec or conversion:
                    raise ValueError(
                        "targeted task templates may use only the subject field"
                    )
            if fields.count("subject") != 1:
                raise ValueError(
                    "targeted task templates require exactly one subject field"
                )
            if fields != ["subject"]:
                raise ValueError(
                    "targeted task templates may use only the subject field"
                )


def load_template_registry(
    path: str | Path,
    *,
    require_targeted_captions: bool = False,
) -> TemplateRegistry:
    try:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError(f"cannot load template registry: {error}") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("templates"), list):
        raise ValueError("template registry must contain a templates list")
    templates = []
    for record in payload["templates"]:
        if not isinstance(record, dict):
            raise ValueError("template record must be a mapping")
        templates.append(
            PromptTemplate(
                template_id=str(record.get("template_id", "")),
                task_type=str(record.get("task_type", "")),
                text=str(record.get("text", "")),
                subtype=(
                    str(record["subtype"])
                    if record.get("subtype") is not None
                    else None
                ),
            )
        )
    registry = TemplateRegistry(str(payload.get("version", "")), templates)
    for task_type in TASK_TYPES:
        if len(registry.for_task(task_type)) < 4:
            raise ValueError(f"template task {task_type} has fewer than four templates")
    if require_targeted_captions:
        _validate_targeted_task_templates(registry, ("caption",))
    return registry


def assert_template_registries_disjoint(
    train: TemplateRegistry,
    evaluation: TemplateRegistry,
) -> None:
    train_text = {normalize_template_text(item.text) for item in train.templates}
    evaluation_text = {
        normalize_template_text(item.text) for item in evaluation.templates
    }
    overlap = train_text & evaluation_text
    if overlap:
        raise ValueError(f"train/evaluation template leakage: {sorted(overlap)}")


def load_default_train_templates() -> TemplateRegistry:
    project_root = Path(__file__).resolve().parents[3]
    registry = load_template_registry(
        project_root / "configs/molbridge/stage2/train_templates_v1.yaml"
    )
    if registry.version != TRAIN_TEMPLATE_VERSION:
        raise ValueError("default train template version mismatch")
    return registry


def load_targeted_train_templates() -> TemplateRegistry:
    project_root = Path(__file__).resolve().parents[3]
    registry = load_template_registry(
        project_root / "configs/molbridge/stage2/train_templates_v2.yaml",
        require_targeted_captions=True,
    )
    if registry.version != TARGETED_TRAIN_TEMPLATE_VERSION:
        raise ValueError("targeted train template version mismatch")
    return registry


def load_targeted_evaluation_templates() -> TemplateRegistry:
    project_root = Path(__file__).resolve().parents[3]
    registry = load_template_registry(
        project_root / "configs/molbridge/stage2/evaluation_templates_v2.yaml",
        require_targeted_captions=True,
    )
    if registry.version != TARGETED_EVALUATION_TEMPLATE_VERSION:
        raise ValueError("targeted evaluation template version mismatch")
    return registry


def load_targeted_facts_train_templates() -> TemplateRegistry:
    project_root = Path(__file__).resolve().parents[3]
    registry = load_template_registry(
        project_root / "configs/molbridge/stage2/train_templates_v3.yaml"
    )
    _validate_targeted_task_templates(registry, ("caption", "preference"))
    if registry.version != TARGETED_FACTS_TRAIN_TEMPLATE_VERSION:
        raise ValueError("targeted-facts train template version mismatch")
    return registry


def load_targeted_facts_evaluation_templates() -> TemplateRegistry:
    project_root = Path(__file__).resolve().parents[3]
    registry = load_template_registry(
        project_root / "configs/molbridge/stage2/evaluation_templates_v3.yaml"
    )
    _validate_targeted_task_templates(registry, ("caption", "preference"))
    if registry.version != TARGETED_FACTS_EVALUATION_TEMPLATE_VERSION:
        raise ValueError("targeted-facts evaluation template version mismatch")
    return registry


def _validate_structured_preference_templates(registry: TemplateRegistry) -> None:
    expected = {
        "preference_binary",
        "preference_count",
    }
    preferences = registry.for_task("preference")
    if {item.subtype for item in preferences} != expected:
        raise ValueError("structured preference template subtypes are incomplete")
    if any(len(registry.for_subtype(subtype)) < 4 for subtype in expected):
        raise ValueError("structured preference subtype has fewer than four templates")
    if any("subject is value" in item.text.casefold() for item in preferences):
        raise ValueError("structured preference templates use the legacy answer format")


def load_structured_facts_train_templates() -> TemplateRegistry:
    project_root = Path(__file__).resolve().parents[3]
    registry = load_template_registry(
        project_root / "configs/molbridge/stage2/train_templates_v6.yaml"
    )
    _validate_targeted_task_templates(registry, ("caption", "preference"))
    _validate_structured_preference_templates(registry)
    if registry.version != STRUCTURED_FACTS_TRAIN_TEMPLATE_VERSION:
        raise ValueError("structured-facts train template version mismatch")
    return registry


def load_structured_facts_evaluation_templates() -> TemplateRegistry:
    project_root = Path(__file__).resolve().parents[3]
    registry = load_template_registry(
        project_root / "configs/molbridge/stage2/evaluation_templates_v6.yaml"
    )
    _validate_targeted_task_templates(registry, ("caption", "preference"))
    _validate_structured_preference_templates(registry)
    if registry.version != STRUCTURED_FACTS_EVALUATION_TEMPLATE_VERSION:
        raise ValueError("structured-facts evaluation template version mismatch")
    return registry


def load_structured_facts_v6_train_templates() -> TemplateRegistry:
    """Load the immutable v6 registry for diagnostics only."""

    project_root = Path(__file__).resolve().parents[3]
    registry = load_template_registry(
        project_root / "configs/molbridge/stage2/train_templates_v5.yaml"
    )
    if registry.version != "train_templates_v5":
        raise ValueError("legacy v6 train template version mismatch")
    return registry


def load_structured_facts_v6_evaluation_templates() -> TemplateRegistry:
    """Load the immutable v6 evaluation registry for diagnostics only."""

    project_root = Path(__file__).resolve().parents[3]
    registry = load_template_registry(
        project_root / "configs/molbridge/stage2/evaluation_templates_v5.yaml"
    )
    if registry.version != "evaluation_templates_v5":
        raise ValueError("legacy v6 evaluation template version mismatch")
    return registry
