# MolBridge and CCMR

The workflow in Fig. 1 separates molecular representation from the choice of retrieval objective. The two routes operate on the same candidate identities and use different evidence to rank them.

## Molecular representation and alignment

[MolBridge](../src/molbridge/) encodes molecular structure as 16 ordered vectors of dimension 768. An [adapter](../src/molbridge_interns2/) maps them to 16 continuous inputs of dimension 2,048 for Intern-S2-Preview. The molecular encoder and language model remain frozen during adapter training. The [structural and alignment evaluations](../data/representation/) test what can be recovered from these inputs and how responses change when the molecular inputs are shuffled.

## Open-ended objectives

For a given cell description and objective, the frozen language model evaluates suitability at the mean molecular representation. [CCMR](../src/ccmr/dual.py) differentiates the same suitability margin at the input and output of the adapter. It averages gradients over both answer orders and then across descriptions. Each direction scores the library in its own coordinates by a dot product. CCMR standardises the two score vectors over the library, combines them with equal weight and standardises the result. Ties are resolved by ascending PubChem CID.

Two contexts are important when reading the results.

- The primary screen uses [set A](../scenarios/ncm811_li_high_voltage/definition/ncm811_wordings.json), 16 descriptions of the high-voltage NCM811∥Li cell. This gives the library ranking in Fig. 5 and the corresponding sample ranks in Fig. 3b,c.
- The paired objective comparison in Fig. 3d,e uses [common cell descriptions](../configs/ccmr_goals.json) for cathode protection and reversible lithium plating and stripping. Each objective has its own gradients.

The [direct evaluations](../data/objectives/) measure agreement with the same model. The property fit in Fig. 3f assesses how much of the score variation can be explained by five predicted properties. Neither the fit nor the explicit property scores enter the primary ranking.

## Explicit property constraints

The [request parser](../src/ccmr/interpret.py) identifies the properties, directions and thresholds. Where a threshold is omitted, CCMR uses the median predicted value for that property across the candidate library. Five independently trained predictors use two-dimensional and electronic features.

[Property scoring](../src/ccmr/properties.py) combines predictions with paired out-of-fold residuals from 1,278 calibration molecules. Local weights give more influence to calibration molecules with similar predicted properties. The resulting score estimates the probability of satisfying all requested constraints. The [benchmark tables](../data/properties/) compare selections with computational reference values.

The [entry point](../src/ccmr/__main__.py) also accepts mixed requests. This exploratory option was not used for the electrolyte screen or the explicit property benchmarks.

## Code map

| Path | Contents |
| --- | --- |
| [configs](../configs/) | Representation, alignment and retrieval settings |
| [src/molbridge_ungrouped](../src/molbridge_ungrouped/) | Ungrouped representation control |
| [src/ccmr](../src/ccmr/) | Library handling, prompts, gradients, ranking and diagnostics |
| [scenarios](../scenarios/ncm811_li_high_voltage/) | Cell descriptions and wording partitions |
| [tests](../tests/) | Synthetic checks for the public code |

The workflow uses trained models and precomputed arrays held separately from this repository. The [result tables](../data/README.md) contain ranks, measurements and summary statistics for inspection without those resources.
