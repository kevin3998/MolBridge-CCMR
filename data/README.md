# Data supporting MolBridge-CCMR

These processed results accompany the 24 December 2026 manuscript and Supplementary Information (SI). Figures 3–6 use the corresponding source tables for Results 2.3–2.6. The primary ranking follows the frozen `ccmr-round1-v1` method. [SHA256SUMS](SHA256SUMS) covers every other file in this directory.

CSV files use UTF-8. Ranks start at 1. A PubChem CID identifies the same molecule across the commercial-library tables. External evaluation identifiers are local to that benchmark. Blank cells denote unavailable or inapplicable values.

## Fig. 2 · Representation and alignment

[Representation tables](representation/) report the values at the precision used in the SI.

| File | Supplementary Table | Contents |
| --- | --- | --- |
| [structural_tasks.csv](representation/structural_tasks.csv) | 2 | Structural recovery across three seeds |
| [probes.csv](representation/probes.csv) | 3 | R² and mean absolute error for each attribute and representation |
| [paired_outcomes.csv](representation/paired_outcomes.csv) | 6 | Response counts and percentages as shuffled molecular inputs are replaced with the correct inputs |
| [alignment.csv](representation/alignment.csv) | 7 | Task metrics and paired gains in percentage points with 95% confidence intervals |

## Fig. 3 · Open-ended retrieval

[Objective tables](objectives/) accompany Supplementary Tables 8–16. Direct scores and retrieval scores come from the same frozen language model.

- [Fig. 3b](objectives/Figure3b_sample.csv) distinguishes the ranks of 120 sampled molecules from their ranks in the 73,680-molecule library. [Fig. 3c](objectives/Figure3c_budget.csv) counts how many of the direct top 24 were recovered at each retrieval budget.
- [Fig. 3d](objectives/Figure3d_neutral.csv) and [Fig. 3e](objectives/Figure3e_ranks.csv) compare objectives under common cell descriptions. C denotes cathode protection and L denotes reversible lithium plating and stripping. Panel d reports direct midranks. The [40 property directions](objectives/Figure3e_pairs.csv) use the property codes below.
- [Fig. 3f](objectives/Figure3f_summary.csv) compares the primary ranking score with a quadratic fit to five predicted properties. [TDPU](objectives/Figure3f_tdpu.csv) ranked first by the retrieval score and 426th by the fit.

## Fig. 4 · Property constraints

[Property tables](properties/) accompany Supplementary Tables 17–27. In property codes, F and L denote FSI⁻ and Li⁺ affinity, I denotes ionisation energy, A denotes electron affinity and S denotes THF solvation stabilisation. Affinity is the negative of binding energy. Upper-case letters in directional queries request higher values and lower-case letters request lower values. Panel names identify the pair across all four directions.

[Joint hits](properties/joint_hits.csv) count four queries of 80 selections per pair. Unverified selections remain in the denominator.

- [IE and Li⁺ affinity](properties/Figure4b_data.csv) yielded 304 joint hits in 320 selections. [Conditional AUCs](properties/Figure4c_data.csv) use a separate random sample.
- The FL result of 260/320 uses GFN2-xTB reference labels. Of the same selections, 317 had paired calculations. GFN1-xTB confirmed 60 hits with the denominator held at 320 (Supplementary Note 3).
- [External selections](properties/external_selections.csv) give reference values and hit indicators for AI, IS and AS. [Supplementary Table 26](properties/scoring_rules.csv) compares three scoring rules. All three rules yielded 944 hits across 960 selections. [Feature comparisons](properties/Figure4f_retrieval.csv) hold the task fixed and compare two-dimensional inputs with the full feature set.

## Fig. 5 · Electrolyte screening

[Screening tables](screening/) accompany Supplementary Tables 28–37. The positive-electrode objective uses 16 descriptions in fixed set A. The primary screen uses only the dual-coordinate gradient score.

| File | Contents |
| --- | --- |
| [rankings.csv.gz](screening/rankings.csv.gz) | All 73,680 ranks, CIDs and structural community identifiers from Fig. 5c |
| [top100_k16.csv](screening/top100_k16.csv) | First 100 rows of the primary ranking |
| [primary_top10.csv](screening/primary_top10.csv) | Top ten with scores, canonical SMILES, formulae, motif indicators and communities |
| [Figure5a_splits.csv](screening/Figure5a_splits.csv) | Top-100 overlap for one fixed pair and 64 random disjoint pairs per description count K |
| [Figure5b_ranks.csv](screening/Figure5b_ranks.csv) and [Figure5b_fixed.csv](screening/Figure5b_fixed.csv) | TDPU ranks in the 128 random subsets and the two fixed subsets at each K |
| [query16_summary.csv](screening/query16_summary.csv) and [scaling_summary.csv](screening/scaling_summary.csv) | One timed query and separate repeated rankings with precomputed gradients, in seconds |
| [communities.csv](screening/communities.csv) and [Figure5c_data.csv](screening/Figure5c_data.csv) | Community sizes, enrichment and the share of TDPU’s community R0031 at each cut-off |
| [motif_hits.csv](screening/motif_hits.csv), [Figure5d_data.csv](screening/Figure5d_data.csv) and [cutoffs.csv](screening/cutoffs.csv) | Acyclic urea motif occurrences and cumulative recovery against uniform and community-matched expectations |
| [Figure5e_data.csv](screening/Figure5e_data.csv) | Library and within-community ranks for all 3,963 members of R0031 |

At K = 16, fixed sets A and B shared 81 of their top 100 molecules. The median overlap across random pairs was 85. TDPU ranked first for A and second for B.

## Fig. 6 · Quantum chemistry

[Quantum-chemical tables](quantum_chemistry/) accompany Supplementary Tables 38–41. The [XYZ structures](quantum_chemistry/structures/) use ångströms. Atom indices start at 1 and follow the XYZ order. `Me2-TDPU` denotes the dimethylated analogue of TDPU. Underscores separate fragments.

[Conformer energies](quantum_chemistry/additive_conformers.csv) and [complex optimisations](quantum_chemistry/optimisations.csv) identify the selected structures. [Binding energies](quantum_chemistry/binding.csv) subtract the separately optimised fragment energies from the complex energy. [Vertical ionisation energies](quantum_chemistry/ionisation.csv) subtract the neutral energy from the radical-cation energy at the neutral geometry. Energies are labelled in hartree or eV.

The signed contrasts use TDPU minus Me₂-TDPU for [binding](quantum_chemistry/Fig6c_binding_differences.csv) and Me₂-TDPU minus TDPU for [ionisation](quantum_chemistry/Fig6d_IE_differences.csv). [Contacts](quantum_chemistry/contacts.csv) report distances and angles. The spin tables give [atomic](quantum_chemistry/atomic_spin.csv) and [fragment](quantum_chemistry/fragment_spin.csv) populations and [spin checks](quantum_chemistry/spin_checks.csv).
