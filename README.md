# MolBridge-CCMR

**Molecular retrieval using language model gradients and joint probabilities of satisfying property constraints**

MolBridge represents a molecule as a sequence of vectors that a frozen language model can evaluate. Context-Conditioned Molecular Retrieval (CCMR) searches a molecular library in two ways. For an open-ended objective, it uses gradients of the model’s suitability score to rank molecules. For explicit property constraints, it estimates the probability that a molecule satisfies them together.

The high-voltage NCM811∥Li electrolyte screen used the first route. Among 73,680 candidates, the 16-description query ranked TDPU (PubChem CID 564743) first. The property benchmarks evaluate a separate route against computational reference values.

## Explore the results

The [data guide](data/README.md) maps the tables to the manuscript and Supplementary Information. The [architecture guide](docs/ccmr.md) connects the two retrieval routes to the code. The tables can be read without installing MolBridge.

| Figure | Question | Public material |
| --- | --- | --- |
| 1 | How does CCMR translate a request into a ranking? | [Architecture and workflow](docs/ccmr.md) |
| 2 | What information does MolBridge retain? | [Structural probes and language alignment](data/representation/) |
| 3 | How closely does retrieval recover the language model’s own preferences? | [Direct evaluations, objective comparisons and property proxies](data/objectives/) |
| 4 | How often do selected molecules satisfy both constraints? | [Property benchmarks and scoring rules](data/properties/) |
| 5 | Which molecules does the cathode-protection query prioritise? | [Ranking](data/screening/rankings.csv.gz), [top ten with scores](data/screening/primary_top10.csv) and [wording comparisons](data/screening/Figure5a_summary.csv) |
| 6 | How does TDPU compare with its dimethylated analogue? | [Optimised structures and quantum-chemical results](data/quantum_chemistry/) |

## Scope of the repository

This repository provides the architecture, selected research code, configurations, tests and processed results that support the paper. The screening tables use the `ccmr-round1-v1` workflow with dual-coordinate gradients and fixed wording set A. The code for the single-coordinate control remains available.

The repository does not include the complete training and screening environment, model weights or precomputed molecular indices. The checks below verify file integrity and exercise code on synthetic inputs. They do not run a new molecular screen.

## Check the files and code

From the repository root, verify the data files with

```bash
(cd data && shasum -a 256 -c SHA256SUMS)
```

Run the CPU tests in a Python environment with NumPy and SciPy installed.

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```
