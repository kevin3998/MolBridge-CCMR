# Data for MolBridge and CCMR

These tables cover screening for suppression of detrimental positive-electrode reactions in a high-voltage NCM811∥Li cell, the sensitivity of that ranking to the cell description, and the molecular calculations for TDPU and its dimethylated analogue. The [scenario files](../scenarios/ncm811_li_high_voltage/definition/) give the objective and exact wording of each description.

| Question | Start here | Manuscript |
| --- | --- | --- |
| Which compounds ranked highest? | [Top 100, primary K = 16](screening/top100_k16.csv) · [Top 100, K = 32](screening/top100_k32.csv) · [All 73,680 compounds](screening/rankings.csv.gz) | Figure 4 |
| Which candidates ranked highest for each wording? | [All 32 descriptions and individual results](reproducibility/description_rankings.csv) | Figure 4c, Supplementary Note 1 and Supplementary Fig. S1 |
| How stable were the rankings across descriptions? | [Random splits](reproducibility/summary.csv) · [Fixed sets](reproducibility/fixed_overlap.csv) | Figure 4 and Supplementary Tables S1–S2 |
| How did methylation affect binding and oxidation? | [Geometries](quantum_chemistry/geometries.csv) · [Binding energies](quantum_chemistry/binding.csv) · [Ionisation energies](quantum_chemistry/ionisation.csv) · [Fragment spin](quantum_chemistry/fragment_spin.csv) | Figure 5 |

CSV files use UTF-8 and a header row. The full ranking is gzip-compressed. From this directory, run `gzip -dc screening/rankings.csv.gz > rankings.csv` to unpack it. Verify the distributed files with `shasum -a 256 -c SHA256SUMS` or `sha256sum -c SHA256SUMS`.

## Candidate library and rankings

The candidate library was curated from Sigma-Aldrich and Aladdin Scientific records in PubChem PC-Substance Chemical Vendors. Each row gives a PubChem CID, canonical SMILES, the internal molecular identifier and scaffold hash, and three score–rank pairs. Scores are objective-specific CCMR outputs. Larger values rank higher. Rank 1 is the highest, with molecule ID as the tie-breaker.

- `k16_a` uses the first 16 registered descriptions and defines the primary ranking and file order.
- `k16_b` uses the remaining 16 descriptions, a fixed disjoint comparison.
- `k32` uses all 32 descriptions once. It provides a shared reference for both sets.

The rows for PubChem CID 564743 (TDPU) and CID 3853648 can be selected directly by `pubchem_cid`. The full ranking includes processed structures and identifiers. Supplier product records, trained weights and molecular tensors are outside this dataset.

## Reproducibility of retrieval

Each [random permutation](reproducibility/groups.csv) of the 32 description IDs produces two halves, A and B. For each K of 1, 2, 4, 8 and 16, take the first K IDs of each half in order. Each query averages gradients over both answer orders for each description and then over the K descriptions. The [protocol](../scenarios/ncm811_li_high_voltage/sensitivity/gradient_wordings_protocol.json) uses NumPy's default random generator with seed 20261208.

**Split 0 is the fixed comparison.** Splits 1–64 are the random permutations. Filter out split 0 when calculating random-split statistics. A and B refer to positions within each split. The random halves vary across splits.

| File in [reproducibility](reproducibility/) | Unit and interpretation |
| --- | --- |
| [description_rankings.csv](reproducibility/description_rankings.csv) | One row per description (K = 1). `Source ID` matches the scenario file. `Fixed set` assigns descriptions 1–16 to A and 17–32 to B. Each row gives the exact cell description and objective, the top three PubChem CIDs and the rank of TDPU (CID 564743). |
| [groups.csv](reproducibility/groups.csv) | One row per half, including the fixed halves. The 16 IDs map to the registered [32 descriptions](../scenarios/ncm811_li_high_voltage/definition/ncm811_wordings_k32.json). |
| [query_results.csv](reproducibility/query_results.csv) | One query per K, split and half. Includes the leading three CIDs, ranks of TDPU and CID 3853648, their signed score difference and estimated serial extraction time in seconds. |
| [split_metrics.csv](reproducibility/split_metrics.csv) | One comparison per K and split. Query cosine, Spearman correlation and Kendall tau-b use paired queries. Rank correlations cover all 73,680 candidates. Each top-N overlap is the intersection size divided by N. |
| [summary.csv](reproducibility/summary.csv) | Medians across 64 random splits, the 5th and 95th percentiles for top-100 overlap, counts of agreement and median estimated time across 128 queries per K. |
| [quantiles.csv](reproducibility/quantiles.csv) | 5th, 50th and 95th percentiles across 64 splits, using linear interpolation. Overlaps are fractions. Multiply by 100 for percentages. |
| [k16_vs_k32.csv](reproducibility/k16_vs_k32.csv) | Each of the 128 random K = 16 queries compared with the same K = 32 reference. |
| [fixed_overlap.csv](reproducibility/fixed_overlap.csv) | Pairwise overlaps between the three fixed rankings, computed directly from the ranked identifiers. |

The binary indicators in `split_metrics.csv` equal 1 when both halves order TDPU and CID 3853648 alike (`pair_agreement`), select the same top candidate (`same_leader`), or both rank TDPU first (`both_tdpu`). Serial time sums the recorded gradient extraction times of the K descriptions with the model loaded, corresponding to 2K evaluations.

For example, 89 of the first 100 candidates in fixed set A also occur in the full K = 32 top 100. The corresponding count for half A of random split 1 is 86. The random-split top-100 median of 0.84 at K = 16 compares the two disjoint halves with each other.

## Quantum chemistry

The [structure files](quantum_chemistry/structures/) give Cartesian coordinates in ångströms. `Me2-TDPU` denotes Me₂-TDPU, the N,N′-dimethylated analogue of TDPU. Underscores join the two fragments in each complex. All atom indices start at 1 and follow the XYZ file order.

The calculations used Gaussian 16 with ωB97X-D/aug-cc-pVDZ and IEFPCM (relative permittivity 7.2). The selected structures are the lowest electronic energy configurations among the sampled conformers. Energies in Hartree (Ha) convert to eV using 27.211386245988 eV/Ha.

- [geometries.csv](quantum_chemistry/geometries.csv) lists the two isolated additives, the DME reference and seven complexes. Frequency checks yielded zero imaginary modes for both additives and the seven complexes. The DME reference has no frequency entry in this table. Blank cells indicate unavailable or inapplicable values.
- [contacts.csv](quantum_chemistry/contacts.csv) gives selected interfragment distances between atoms i and j. Where a donor is specified, the angle is donor–i–j with i the hydrogen.
- [binding.csv](quantum_chemistry/binding.csv) reports the complex energy minus the sum of the separately optimised fragment energies, without thermal or basis-set superposition corrections. For each partner, subtract the Me₂-TDPU binding energy from the TDPU value to obtain the contrast in Figure 5c.
- [ionisation.csv](quantum_chemistry/ionisation.csv) reports vertical ionisation energies as the radical-cation energy minus the neutral energy at the neutral geometry under equilibrium continuum solvation. Each complex's shift is relative to the indicated isolated molecule.
- [atomic_spin.csv](quantum_chemistry/atomic_spin.csv) and [fragment_spin.csv](quantum_chemistry/fragment_spin.csv) give Hirshfeld charges and net spin populations of the radical cations. Fragment sums use inclusive index ranges. Small deviations of the total from unity reflect rounding of atomic populations.

The release contains selected coordinates and numerical results. Raw Gaussian logs, checkpoint files and volumetric spin-density grids are excluded.
