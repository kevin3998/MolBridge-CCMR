"""Strict, deterministic Stage 3 v1 context compiler."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Mapping

from ..artifact_hashing import canonical_json_bytes, canonical_json_sha256, is_sha256


ROLE_ORDER = {"solvent": 0, "diluent": 1, "background_additive": 2}
CELL_TYPES = {"li_cu", "li_li", "full_cell"}
STATUSES = {"observed", "not_provided", "not_applicable"}
AMOUNT_BASES = {"mole_fraction", "mass_fraction", "volume_fraction"}
NCM811_COMPOSITION = "LiNi0.8Co0.1Mn0.1O2"


@dataclass(frozen=True)
class CompiledContext:
    canonical: dict[str, Any]
    context_sha256: str
    canonical_bytes: bytes


def _decimal(value: object, *, label: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise ValueError(f"{label} must be a finite decimal value")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as error:
        raise ValueError(f"{label} must be a finite decimal value") from error
    if not result.is_finite():
        raise ValueError(f"{label} must be finite")
    return result


def _format(value: Decimal, quantum: str) -> str:
    quantized = value.quantize(Decimal(quantum), rounding=ROUND_HALF_UP)
    text = format(quantized, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in {"-0", ""} else text


def _status(record: Mapping[str, Any], *, label: str) -> str:
    value = record.get("status")
    if value not in STATUSES:
        raise ValueError(f"{label} status is invalid")
    return str(value)


def _numeric(
    record: object,
    *,
    label: str,
    conversions: Mapping[str, tuple[Decimal, Decimal]],
    canonical_unit: str,
    quantum: str,
    minimum: Decimal | None = None,
    maximum: Decimal | None = None,
) -> dict[str, str]:
    if not isinstance(record, Mapping):
        raise ValueError(f"{label} must be one object")
    status = _status(record, label=label)
    if status != "observed":
        if any(key in record for key in ("value", "unit")):
            raise ValueError(f"{label} cannot carry a value when {status}")
        return {"status": status}
    unit = record.get("unit")
    if unit not in conversions:
        raise ValueError(f"{label} unit is unsupported")
    raw = _decimal(record.get("value"), label=label)
    scale, offset = conversions[str(unit)]
    value = raw * scale + offset
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} is below its valid domain")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label} is above its valid domain")
    return {
        "status": "observed",
        "value": _format(value, quantum),
        "unit": canonical_unit,
    }


def _amount(record: object, *, label: str) -> dict[str, str]:
    if not isinstance(record, Mapping):
        raise ValueError(f"{label} amount must be one object")
    status = _status(record, label=f"{label} amount")
    if status != "observed":
        if any(key in record for key in ("value", "unit", "basis")):
            raise ValueError(f"{label} amount cannot carry a missing value")
        return {"status": status}
    basis = record.get("basis")
    unit = record.get("unit")
    if basis not in AMOUNT_BASES or unit not in {"fraction", "percent"}:
        raise ValueError(f"{label} amount basis or unit is unsupported")
    value = _decimal(record.get("value"), label=f"{label} amount")
    if unit == "percent":
        value /= Decimal(100)
    if value < 0 or value > 1:
        raise ValueError(f"{label} amount must be in [0,1]")
    return {
        "status": "observed",
        "value": _format(value, "0.001"),
        "unit": "fraction",
        "basis": str(basis),
    }


def _artifact(value: object, *, label: str) -> str:
    if not is_sha256(value):
        raise ValueError(f"{label} must be a SHA256 artifact identity")
    return str(value).lower()


def compile_stage3_context(record: Mapping[str, Any]) -> CompiledContext:
    """Validate and canonicalize a target-scope Stage 3 context."""

    if not isinstance(record, Mapping):
        raise ValueError("Stage 3 context must be one object")
    forbidden = {
        "name",
        "smiles",
        "canonical_smiles",
        "role_hypothesis",
        "notes",
        "performance",
        "mechanism",
        "ranking",
    }
    if forbidden & set(record):
        raise ValueError("Stage 3 context contains forbidden free-text or claim fields")

    raw_components = record.get("background_components")
    if not isinstance(raw_components, list) or not 1 <= len(raw_components) <= 4:
        raise ValueError("Stage 3 requires one to four background components")
    components = []
    seen_roles: set[tuple[str, str]] = set()
    observed_bases = set()
    for index, raw in enumerate(raw_components):
        if not isinstance(raw, Mapping):
            raise ValueError("background component must be one object")
        if forbidden & set(raw):
            raise ValueError("background component leaks a forbidden identity field")
        role = raw.get("role")
        if role not in ROLE_ORDER:
            raise ValueError("background component role is invalid")
        artifact = _artifact(raw.get("artifact_sha256"), label="component artifact")
        identity = (str(role), artifact)
        if identity in seen_roles:
            raise ValueError("duplicate background component role/artifact pair")
        seen_roles.add(identity)
        amount = _amount(raw.get("amount"), label=f"component {index}")
        if amount.get("status") == "observed":
            observed_bases.add(amount["basis"])
        components.append(
            {"artifact_sha256": artifact, "role": str(role), "amount": amount}
        )
    if len(observed_bases) > 1:
        raise ValueError("background component amount bases cannot be mixed")
    components.sort(key=lambda item: (ROLE_ORDER[item["role"]], item["artifact_sha256"]))

    salt = record.get("salt")
    if not isinstance(salt, Mapping) or forbidden & set(salt):
        raise ValueError("salt must be a structure-only object")
    cation = salt.get("cation")
    anion = salt.get("anion")
    if not isinstance(cation, Mapping) or not isinstance(anion, Mapping):
        raise ValueError("salt cation and anion are required")
    if set(cation) != {"element", "formal_charge", "stoichiometry"}:
        raise ValueError("Stage 3 v1 cation contract is invalid")
    if cation.get("element") != "Li":
        raise ValueError("Stage 3 v1 supports Li+ only")
    cation_charge = cation.get("formal_charge")
    cation_stoich = cation.get("stoichiometry")
    anion_charge = anion.get("formal_charge")
    anion_stoich = anion.get("stoichiometry")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (
        cation_charge, cation_stoich, anion_charge, anion_stoich
    )):
        raise ValueError("salt charges and stoichiometries must be integers")
    if cation_stoich <= 0 or anion_stoich <= 0:
        raise ValueError("salt stoichiometries must be positive")
    if cation_charge * cation_stoich + anion_charge * anion_stoich != 0:
        raise ValueError("salt species-set must be charge neutral")
    canonical_salt = {
        "cation": {
            "element": "Li",
            "formal_charge": cation_charge,
            "stoichiometry": cation_stoich,
        },
        "anion": {
            "artifact_sha256": _artifact(
                anion.get("artifact_sha256"), label="salt anion artifact"
            ),
            "formal_charge": anion_charge,
            "stoichiometry": anion_stoich,
        },
        "concentration": _numeric(
            salt.get("concentration"),
            label="salt concentration",
            conversions={
                "mol/L": (Decimal(1), Decimal(0)),
                "mmol/L": (Decimal("0.001"), Decimal(0)),
            },
            canonical_unit="mol/L",
            quantum="0.001",
            minimum=Decimal(0),
        ),
    }

    cell = record.get("cell")
    if not isinstance(cell, Mapping) or cell.get("type") not in CELL_TYPES:
        raise ValueError("cell type is invalid")
    cell_type = str(cell["type"])
    cathode = cell.get("cathode_composition")
    if cell_type == "full_cell":
        if cathode != NCM811_COMPOSITION:
            raise ValueError("Stage 3 v1 full cell requires NCM811 composition")
    elif cathode is not None:
        raise ValueError("Li-Cu and Li-Li contexts cannot carry a cathode")

    voltage = record.get("voltage_window")
    if not isinstance(voltage, Mapping):
        raise ValueError("voltage_window must be one object")
    lower = _numeric(
        voltage.get("lower"),
        label="lower voltage",
        conversions={"V": (Decimal(1), Decimal(0)), "mV": (Decimal("0.001"), Decimal(0))},
        canonical_unit="V",
        quantum="0.01",
    )
    upper = _numeric(
        voltage.get("upper"),
        label="upper voltage",
        conversions={"V": (Decimal(1), Decimal(0)), "mV": (Decimal("0.001"), Decimal(0))},
        canonical_unit="V",
        quantum="0.01",
    )
    if lower.get("status") != upper.get("status"):
        raise ValueError("voltage limits must share one status")
    if lower.get("status") == "observed" and Decimal(lower["value"]) >= Decimal(upper["value"]):
        raise ValueError("voltage lower bound must be below upper bound")

    load = record.get("operating_load")
    if not isinstance(load, Mapping) or load.get("kind") not in {"current_density", "c_rate"}:
        raise ValueError("operating_load kind is invalid")
    if load["kind"] == "current_density":
        canonical_load = {
            "kind": "current_density",
            "value": _numeric(
                load.get("value"),
                label="current density",
                conversions={
                    "mA/cm2": (Decimal(1), Decimal(0)),
                    "A/m2": (Decimal("0.1"), Decimal(0)),
                },
                canonical_unit="mA/cm2",
                quantum="0.01",
                minimum=Decimal(0),
            ),
        }
    else:
        canonical_load = {
            "kind": "c_rate",
            "value": _numeric(
                load.get("value"),
                label="C-rate",
                conversions={"C": (Decimal(1), Decimal(0))},
                canonical_unit="C",
                quantum="0.01",
                minimum=Decimal(0),
            ),
        }

    canonical = {
        "schema_version": 1,
        "background_components": components,
        "salt": canonical_salt,
        "candidate_dosage": _numeric(
            record.get("candidate_dosage"),
            label="candidate dosage",
            conversions={
                "wt%": (Decimal(1), Decimal(0)),
                "mass_fraction": (Decimal(100), Decimal(0)),
            },
            canonical_unit="wt%",
            quantum="0.01",
            minimum=Decimal(0),
            maximum=Decimal(100),
        ),
        "cell": {"type": cell_type, "cathode_composition": cathode},
        "temperature": _numeric(
            record.get("temperature"),
            label="temperature",
            conversions={
                "K": (Decimal(1), Decimal(0)),
                "degC": (Decimal(1), Decimal("273.15")),
            },
            canonical_unit="K",
            quantum="0.1",
            minimum=Decimal("273.15"),
            maximum=Decimal("333.15"),
        ),
        "voltage_window": {"lower": lower, "upper": upper},
        "operating_load": canonical_load,
    }
    payload = canonical_json_bytes(canonical)
    return CompiledContext(
        canonical=canonical,
        context_sha256=canonical_json_sha256(canonical),
        canonical_bytes=payload,
    )
