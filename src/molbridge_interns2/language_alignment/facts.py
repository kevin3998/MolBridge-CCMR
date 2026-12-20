"""Versioned RDKit-only registry for verifiable two-dimensional facts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

from .hashing import canonical_json_sha256
from .schemas import FACT_REGISTRY_VERSION


FactValue = bool | int | float
FactEvaluator = Callable[[Chem.Mol], FactValue]

_BINARY_ENGLISH = ("yes", "no", "present", "absent")
_COUNT_ENGLISH = ("0", "1", "2", "3", "zero", "one", "two", "three")
_SIGNED_INTEGER_ENGLISH = ("-2", "-1", "0", "1", "2")
_FLOAT_ENGLISH = ("finite decimal", "scientific notation")
_APPLICABILITY = "valid single-component RDKit molecular graph"


@dataclass(frozen=True)
class StructureFact:
    fact_id: str
    group: str
    answer_type: str
    applicability: str
    positive_examples: tuple[str, ...]
    negative_examples: tuple[str, ...]
    confusing_examples: tuple[str, ...]
    allowed_english: tuple[str, ...]
    implementation_id: str
    evaluator: FactEvaluator
    smarts: str | None = None


class FactRegistry:
    def __init__(self, facts: list[StructureFact]) -> None:
        self.version = FACT_REGISTRY_VERSION
        if len({fact.fact_id for fact in facts}) != len(facts):
            raise ValueError("fact registry contains duplicate fact IDs")
        for fact in facts:
            if fact.smarts is not None and Chem.MolFromSmarts(fact.smarts) is None:
                raise ValueError(f"invalid SMARTS for fact {fact.fact_id}")
        self._facts = tuple(facts)
        self._by_id = {fact.fact_id: fact for fact in facts}
        metadata = [
            {
                "fact_id": fact.fact_id,
                "group": fact.group,
                "answer_type": fact.answer_type,
                "applicability": fact.applicability,
                "positive_examples": fact.positive_examples,
                "negative_examples": fact.negative_examples,
                "confusing_examples": fact.confusing_examples,
                "allowed_english": fact.allowed_english,
                "implementation_id": fact.implementation_id,
                "smarts": fact.smarts,
            }
            for fact in facts
        ]
        self.registry_sha256 = canonical_json_sha256(
            {"version": self.version, "facts": metadata}
        )

    def __len__(self) -> int:
        return len(self._facts)

    def __iter__(self) -> Iterator[StructureFact]:
        return iter(self._facts)

    @property
    def fact_ids(self) -> tuple[str, ...]:
        return tuple(fact.fact_id for fact in self._facts)

    @property
    def groups(self) -> tuple[str, ...]:
        return tuple(sorted({fact.group for fact in self._facts}))

    def get(self, fact_id: str) -> StructureFact:
        try:
            return self._by_id[fact_id]
        except KeyError as error:
            raise KeyError(f"unknown structure fact: {fact_id}") from error

    def evaluate(self, fact_id: str, molecule: Chem.Mol) -> FactValue:
        if molecule is None or molecule.GetNumAtoms() == 0:
            raise ValueError("fact evaluation requires a non-empty RDKit molecule")
        value = self.get(fact_id).evaluator(molecule)
        if isinstance(value, float) and not (-float("inf") < value < float("inf")):
            raise ValueError(f"non-finite fact value: {fact_id}")
        return value


def _fact(
    fact_id: str,
    group: str,
    answer_type: str,
    evaluator: FactEvaluator,
    *,
    implementation_id: str,
    positive: str = "CCO",
    negative: str = "CC",
    confusing: str = "COC",
    smarts: str | None = None,
) -> StructureFact:
    if answer_type == "binary":
        allowed = _BINARY_ENGLISH
    elif answer_type in {"count", "integer"}:
        allowed = _COUNT_ENGLISH
    elif answer_type == "signed_integer":
        allowed = _SIGNED_INTEGER_ENGLISH
    else:
        allowed = _FLOAT_ENGLISH
    return StructureFact(
        fact_id=fact_id,
        group=group,
        answer_type=answer_type,
        applicability=_APPLICABILITY,
        positive_examples=(positive,),
        negative_examples=(negative,),
        confusing_examples=(confusing,),
        allowed_english=allowed,
        implementation_id=implementation_id,
        evaluator=evaluator,
        smarts=smarts,
    )


def _atom_count(atomic_number: int) -> FactEvaluator:
    return lambda molecule: sum(
        atom.GetAtomicNum() == atomic_number for atom in molecule.GetAtoms()
    )


def _bond_type_count(bond_type: Chem.BondType) -> FactEvaluator:
    return lambda molecule: sum(
        bond.GetBondType() == bond_type for bond in molecule.GetBonds()
    )


def _pair_bond_count(first: int, second: int) -> FactEvaluator:
    expected = {first, second}
    return lambda molecule: sum(
        {bond.GetBeginAtom().GetAtomicNum(), bond.GetEndAtom().GetAtomicNum()}
        == expected
        for bond in molecule.GetBonds()
    )


def _ring_count(molecule: Chem.Mol) -> int:
    return len(molecule.GetRingInfo().AtomRings())


def _aromatic_ring_count(molecule: Chem.Mol) -> int:
    return sum(
        all(molecule.GetAtomWithIdx(index).GetIsAromatic() for index in ring)
        for ring in molecule.GetRingInfo().AtomRings()
    )


def _ring_size_count(size: int | None) -> FactEvaluator:
    if size is None:
        return lambda molecule: sum(
            len(ring) >= 8 for ring in molecule.GetRingInfo().AtomRings()
        )
    return lambda molecule: sum(
        len(ring) == size for ring in molecule.GetRingInfo().AtomRings()
    )


def _fused_ring_present(molecule: Chem.Mol) -> bool:
    rings = [set(ring) for ring in molecule.GetRingInfo().AtomRings()]
    return any(
        len(rings[first] & rings[second]) >= 2
        for first in range(len(rings))
        for second in range(first + 1, len(rings))
    )


def _smarts_present(smarts: str) -> FactEvaluator:
    query = Chem.MolFromSmarts(smarts)
    if query is None:
        raise ValueError(f"invalid SMARTS: {smarts}")
    return lambda molecule: molecule.HasSubstructMatch(query)


def _composition_facts() -> list[StructureFact]:
    facts = [
        _fact(
            "heavy_atom_count",
            "composition_count",
            "count",
            lambda molecule: molecule.GetNumHeavyAtoms(),
            implementation_id="rdkit.Mol.GetNumHeavyAtoms",
            positive="CCO",
            negative="[H][H]",
            confusing="[Na+]",
        )
    ]
    elements = [
        ("carbon", 6, "C", "O", "C#N"),
        ("nitrogen", 7, "N", "C", "C#N"),
        ("oxygen", 8, "O", "C", "C=O"),
        ("sulfur", 16, "S", "O", "CS(=O)C"),
        ("phosphorus", 15, "P", "N", "OP(=O)(O)O"),
        ("boron", 5, "B", "C", "B(O)O"),
        ("silicon", 14, "[Si]", "C", "C[Si](C)C"),
        ("fluorine", 9, "F", "Cl", "CF"),
        ("chlorine", 17, "Cl", "F", "CCl"),
        ("bromine", 35, "Br", "Cl", "CBr"),
        ("iodine", 53, "I", "Br", "CI"),
    ]
    for name, atomic_number, positive, negative, confusing in elements:
        facts.append(
            _fact(
                f"{name}_atom_count",
                "composition_count",
                "count",
                _atom_count(atomic_number),
                implementation_id=f"atomic_number_count:{atomic_number}",
                positive=positive,
                negative=negative,
                confusing=confusing,
            )
        )
    facts.extend(
        [
            _fact(
                "heteroatom_count",
                "composition_count",
                "count",
                lambda molecule: sum(
                    atom.GetAtomicNum() not in {1, 6} for atom in molecule.GetAtoms()
                ),
                implementation_id="non_hydrogen_non_carbon_atom_count",
            ),
            _fact(
                "total_formal_charge",
                "composition_count",
                "signed_integer",
                lambda molecule: sum(
                    atom.GetFormalCharge() for atom in molecule.GetAtoms()
                ),
                implementation_id="sum_atom_formal_charge",
                positive="[NH4+]",
                negative="N",
                confusing="[O-]C=O",
            ),
            _fact(
                "total_bond_count",
                "composition_count",
                "count",
                lambda molecule: molecule.GetNumBonds(),
                implementation_id="rdkit.Mol.GetNumBonds",
            ),
        ]
    )
    return facts


def _bond_facts() -> list[StructureFact]:
    facts = [
        _fact(
            "single_bond_count",
            "bond",
            "count",
            _bond_type_count(Chem.BondType.SINGLE),
            implementation_id="bond_type_count:SINGLE",
        ),
        _fact(
            "double_bond_count",
            "bond",
            "count",
            _bond_type_count(Chem.BondType.DOUBLE),
            implementation_id="bond_type_count:DOUBLE",
            positive="C=C",
            negative="CC",
            confusing="c1ccccc1",
        ),
        _fact(
            "triple_bond_count",
            "bond",
            "count",
            _bond_type_count(Chem.BondType.TRIPLE),
            implementation_id="bond_type_count:TRIPLE",
            positive="C#N",
            negative="C=N",
            confusing="C=C",
        ),
        _fact(
            "aromatic_bond_count",
            "bond",
            "count",
            _bond_type_count(Chem.BondType.AROMATIC),
            implementation_id="bond_type_count:AROMATIC",
            positive="c1ccccc1",
            negative="C1CCCCC1",
            confusing="C1=CC=CC=C1",
        ),
    ]
    for fact_id, first, second, positive in (
        ("carbon_oxygen_bond_count", 6, 8, "CO"),
        ("carbon_nitrogen_bond_count", 6, 7, "CN"),
        ("carbon_fluorine_bond_count", 6, 9, "CF"),
        ("carbon_chlorine_bond_count", 6, 17, "CCl"),
    ):
        facts.append(
            _fact(
                fact_id,
                "bond",
                "count",
                _pair_bond_count(first, second),
                implementation_id=f"atomic_pair_bond_count:{first}-{second}",
                positive=positive,
                negative="CC",
                confusing="C=O",
            )
        )
    return facts


def _ring_facts() -> list[StructureFact]:
    facts = [
        _fact(
            "any_ring_present",
            "ring_topology",
            "binary",
            lambda molecule: _ring_count(molecule) > 0,
            implementation_id="ring_count_gt_zero",
            positive="C1CCCCC1",
            negative="CCCCCC",
            confusing="C=CC=CC=C",
        ),
        _fact(
            "ring_count",
            "ring_topology",
            "count",
            _ring_count,
            implementation_id="rdkit.atom_ring_count",
            positive="C1CCCCC1",
            negative="CCCCCC",
            confusing="c1ccccc1",
        ),
        _fact(
            "aromatic_ring_present",
            "ring_topology",
            "binary",
            lambda molecule: _aromatic_ring_count(molecule) > 0,
            implementation_id="aromatic_ring_count_gt_zero",
            positive="c1ccccc1",
            negative="C1CCCCC1",
            confusing="C1=CC=CC=C1",
        ),
        _fact(
            "aromatic_ring_count",
            "ring_topology",
            "count",
            _aromatic_ring_count,
            implementation_id="all_ring_atoms_aromatic_count",
            positive="c1ccccc1",
            negative="C1CCCCC1",
            confusing="c1ccncc1",
        ),
    ]
    names = ("three", "four", "five", "six", "seven")
    for size, name in zip(range(3, 8), names):
        facts.append(
            _fact(
                f"{name}_membered_ring_count",
                "ring_topology",
                "count",
                _ring_size_count(size),
                implementation_id=f"atom_ring_size_count:{size}",
                positive="C1CCCCC1" if size == 6 else "C1CCCC1",
                negative="CCCC",
                confusing="c1ccccc1",
            )
        )
    facts.extend(
        [
            _fact(
                "eight_plus_membered_ring_count",
                "ring_topology",
                "count",
                _ring_size_count(None),
                implementation_id="atom_ring_size_count:8+",
                positive="C1CCCCCCC1",
                negative="C1CCCCC1",
                confusing="CCCCCCCC",
            ),
            _fact(
                "fused_ring_present",
                "ring_topology",
                "binary",
                _fused_ring_present,
                implementation_id="shared_two_ring_atoms",
                positive="c1ccc2ccccc2c1",
                negative="c1ccccc1",
                confusing="C1CCC2(CC1)CCCC2",
            ),
            _fact(
                "spiro_atom_present",
                "ring_topology",
                "binary",
                lambda molecule: rdMolDescriptors.CalcNumSpiroAtoms(molecule) > 0,
                implementation_id="rdMolDescriptors.CalcNumSpiroAtoms",
                positive="C1CCC2(CC1)CCCC2",
                negative="C1CCCCC1",
                confusing="c1ccc2ccccc2c1",
            ),
            _fact(
                "bridgehead_atom_present",
                "ring_topology",
                "binary",
                lambda molecule: rdMolDescriptors.CalcNumBridgeheadAtoms(molecule) > 0,
                implementation_id="rdMolDescriptors.CalcNumBridgeheadAtoms",
                positive="C1CC2CCC1C2",
                negative="C1CCCCC1",
                confusing="C1CCC2(CC1)CCCC2",
            ),
            _fact(
                "rotatable_bond_count",
                "ring_topology",
                "count",
                lambda molecule: rdMolDescriptors.CalcNumRotatableBonds(molecule),
                implementation_id="rdMolDescriptors.CalcNumRotatableBonds",
                positive="CCCC",
                negative="C1CCCCC1",
                confusing="CC(=O)NC",
            ),
        ]
    )
    return facts


def _smarts_facts() -> list[StructureFact]:
    definitions = [
        ("nitrile_present", "[C]#[N]", "N#CC", "C=NC", "CC#C"),
        ("ether_present", "[OD2]([#6])[#6]", "COC", "CO", "CC(=O)OC"),
        ("cyclic_ether_present", "[O;r]", "C1COCC1", "COC", "C1CCCCC1"),
        ("carbonyl_present", "[CX3]=[OX1]", "CC=O", "CCO", "C=N"),
        ("aldehyde_present", "[CX3H1](=O)[#6]", "CC=O", "CC(=O)C", "O=C(O)C"),
        ("ketone_present", "[#6][CX3](=O)[#6]", "CC(=O)C", "CC=O", "CC(=O)O"),
        ("ester_present", "[CX3](=O)[OX2][#6]", "CC(=O)OC", "CC(=O)O", "CC(=O)N"),
        ("carboxylic_acid_present", "[CX3](=O)[OX2H1]", "CC(=O)O", "CC(=O)OC", "CCO"),
        ("amide_present", "[CX3](=O)[NX3]", "CC(=O)N", "CC(=O)O", "CN"),
        ("urea_present", "[NX3][CX3](=O)[NX3]", "NC(=O)N", "CC(=O)N", "NC(=N)N"),
        ("carbonate_present", "[OX2][CX3](=O)[OX2]", "COC(=O)OC", "CC(=O)OC", "COC"),
        ("primary_amine_present", "[NH2;!$(N-C=O)][#6]", "CN", "CNC", "CC(=O)N"),
        ("secondary_amine_present", "[NH1;!$(N-C=O)]([#6])[#6]", "CNC", "CN(C)C", "CC(=O)NC"),
        ("tertiary_amine_present", "[N;H0;!$(N-C=O)]([#6])([#6])[#6]", "CN(C)C", "CNC", "C[N+](C)(C)C"),
        ("nitro_present", "[N+](=O)[O-]", "C[N+](=O)[O-]", "CNO", "C=N(=O)O"),
        ("sulfoxide_present", "[SX3](=O)([#6])[#6]", "CS(=O)C", "CSC", "CS(=O)(=O)C"),
        ("sulfone_present", "[SX4](=O)(=O)([#6])[#6]", "CS(=O)(=O)C", "CS(=O)C", "CS(=O)(=O)N"),
        ("sulfonamide_present", "[SX4](=O)(=O)[NX3]", "CS(=O)(=O)N", "CS(=O)(=O)C", "CC(=O)N"),
        ("phosphate_present", "[PX4](=O)([OX2,OX1-])([OX2,OX1-])[OX2,OX1-]", "OP(=O)(O)O", "COP(=O)(C)O", "OS(=O)(=O)O"),
        ("phosphonate_present", "[PX4](=O)([#6])([OX2,OX1-])[OX2,OX1-]", "CP(=O)(O)O", "OP(=O)(O)O", "COP(=O)(O)OC"),
        ("boronate_present", "[BX3]([OX2])[OX2]", "B(O)O", "BO", "C(=O)(O)O"),
        ("aryl_halide_present", "[c][F,Cl,Br,I]", "c1ccccc1Cl", "CCl", "c1ccccc1C"),
    ]
    return [
        _fact(
            fact_id,
            "functional_group",
            "binary",
            _smarts_present(smarts),
            implementation_id=f"smarts:{smarts}",
            positive=positive,
            negative=negative,
            confusing=confusing,
            smarts=smarts,
        )
        for fact_id, smarts, positive, negative, confusing in definitions
    ]


def _local_environment_facts() -> list[StructureFact]:
    definitions = [
        ("aromatic_attached_heteroatom_present", "[c]-[!#6;!#1]", "c1ccccc1O", "CCO", "c1ccncc1"),
        ("carbonyl_carbon_attached_to_heteroatom_present", "[CX3](=O)-[!#6;!#1]", "CC(=O)O", "CC(=O)C", "COC"),
        ("halogen_attached_to_carbon_present", "[#6]-[F,Cl,Br,I]", "CCl", "ClCl", "C[O-]"),
        ("oxygen_attached_to_two_carbons_present", "[OD2]([#6])[#6]", "COC", "CO", "CC(=O)O"),
        ("amide_nitrogen_environment_present", "[CX3](=O)[NX3]", "CC(=O)N", "CN", "NC(=O)N"),
        ("sulfur_double_bonded_to_two_oxygens_present", "[SX4](=O)(=O)", "CS(=O)(=O)C", "CS(=O)C", "OS(=O)(=O)O"),
        ("phosphorus_attached_to_three_oxygens_present", "[P]([O])([O])[O]", "OP(=O)(O)O", "CP(=O)(C)O", "OS(=O)(O)O"),
    ]
    return [
        _fact(
            fact_id,
            "local_environment",
            "binary",
            _smarts_present(smarts),
            implementation_id=f"smarts:{smarts}",
            positive=positive,
            negative=negative,
            confusing=confusing,
            smarts=smarts,
        )
        for fact_id, smarts, positive, negative, confusing in definitions
    ]


def _descriptor_facts() -> list[StructureFact]:
    return [
        _fact(
            "molecular_weight",
            "descriptor_proxy",
            "float",
            lambda molecule: float(Descriptors.MolWt(molecule)),
            implementation_id="Descriptors.MolWt",
        ),
        _fact(
            "tpsa",
            "descriptor_proxy",
            "float",
            lambda molecule: float(rdMolDescriptors.CalcTPSA(molecule)),
            implementation_id="rdMolDescriptors.CalcTPSA",
        ),
        _fact(
            "mol_log_p",
            "descriptor_proxy",
            "float",
            lambda molecule: float(Crippen.MolLogP(molecule)),
            implementation_id="Crippen.MolLogP",
        ),
        _fact(
            "h_bond_donor_count",
            "descriptor_proxy",
            "count",
            lambda molecule: int(Lipinski.NumHDonors(molecule)),
            implementation_id="Lipinski.NumHDonors",
        ),
        _fact(
            "h_bond_acceptor_count",
            "descriptor_proxy",
            "count",
            lambda molecule: int(Lipinski.NumHAcceptors(molecule)),
            implementation_id="Lipinski.NumHAcceptors",
        ),
        _fact(
            "fraction_csp3",
            "descriptor_proxy",
            "float",
            lambda molecule: float(rdMolDescriptors.CalcFractionCSP3(molecule)),
            implementation_id="rdMolDescriptors.CalcFractionCSP3",
        ),
    ]


def build_structure_fact_registry() -> FactRegistry:
    facts = (
        _composition_facts()
        + _bond_facts()
        + _ring_facts()
        + _smarts_facts()
        + _local_environment_facts()
        + _descriptor_facts()
    )
    if len(facts) != 72:
        raise RuntimeError(f"structure fact registry must contain 72 facts, got {len(facts)}")
    return FactRegistry(facts)
