# MolBridge-CCMR

**MolBridge: Structure–Language Alignment for Objective-Driven Screening of Electrolyte Additives**

MolBridge encodes each molecule as 16 ordered vectors of dimension 768. A frozen adapter projects the vectors into the input space of Intern-S2 Preview. CCMR builds a query for the specified cell and scientific objective by differentiating a suitability margin at the mean molecular representation. It averages the two answer orders for each wording, then averages across wordings. One query scores the entire candidate library.

The NCM811∥Li example uses 1 M LiFSI in DME/TTE (0.25/0.75 mole fractions) at 298.2 K over 3.0–4.7 V. The objective is to limit detrimental reactions at the positive electrode. The score measures alignment with this objective. Cell performance requires separate validation.

## Screen with CCMR

The [main workflow](docs/ccmr.md) uses two gradients of the same objective, one at the input of the frozen adapter and one at its output. `scripts/ccmr` runs the 16-description NCM811∥Li screen by default. It also accepts open functional goals and explicit electronic constraints. See the guide for the additional frozen indices, model files and replay commands.

## Data availability for the original single-coordinate study

The [data guide](data/README.md) describes the files, column definitions and units. The processed results can be inspected without installing the model.

- [Complete rankings of 73,680 candidates](data/screening/rankings.csv.gz) and [primary top 100](data/screening/top100_k16.csv)
- [All 32 cell descriptions and their individual rankings](data/reproducibility/description_rankings.csv), including the top three candidates and TDPU rank for each description
- [Retrieval statistics for 64 random splits](data/reproducibility/summary.csv) and [individual comparisons](data/reproducibility/split_metrics.csv)
- [Optimised structures and quantum-chemical results](data/quantum_chemistry/) for TDPU, Me₂-TDPU and the reference systems

## Start with the CPU tests

Run all commands from the repository root. The synthetic tests use NumPy and SciPy. They exercise packet validation, centroid construction, answer order, scoring, tie-breaking, gradient reuse, request routing and the registered wording sets.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy
export PYTHONPATH="$PWD/src"
python -m unittest discover -s tests -v
```

## Code and inputs

| Path | Purpose |
| --- | --- |
| [src/molbridge](src/molbridge) | Hierarchical molecular representation, material system and alignment utilities |
| [src/molbridge_interns2](src/molbridge_interns2) | Intern-S2 adapter, five-task training and evaluation |
| [src/molbridge_interns2_legacy](src/molbridge_interns2_legacy) | Local implementations of the dataset, batching and optimization modules imported by training |
| [src/molbridge_ungrouped](src/molbridge_ungrouped) | Ungrouped representation control |
| [src/ccmr](src/ccmr) | Fixed space, prompts, consensus gradients, scoring and wording sensitivity |
| [scenarios/ncm811_li_high_voltage](scenarios/ncm811_li_high_voltage) | Primary 16 wordings, 32-wording comparison and partition protocol |

The research environment used Python 3.10.19 on Linux. Install `requirements.txt` for the query pipeline or `requirements-representation.txt` for the additional graph and chemistry packages. Match PyTorch to the CUDA runtime. The graph environment used torch-scatter 2.1.2 with PyTorch 2.8 and CUDA 12.8.

The repository contains source, configurations, tests, processed data and a model checksum list. Supply the following resources separately for the full workflow.

```text
assets/
  molecular_space/
    candidate-universe.jsonl.gz
    packets/manifest.json
    packets/<shards referenced by manifest.json>
  models/
    Intern-S2-Preview/            # local tokenizer, model configuration and weights
    adapter/epoch_003.safetensors
    model_weights.sha256          # included checksum list
```

The candidate index contains one JSON object per molecule with `molecule_hash`, `pubchem_cid`, `canonical_smiles` and optional `scaffold_hash`. Each manifest shard specifies its relative path, SHA-256 digest and record count. PyTorch shards contain `molecule_hash` as byte vectors and `tokens` as FP32 tensors of shape `[N, 16, 768]`. See [packets.py](src/ccmr/packets.py).

## Replay the original single-coordinate workflow

### 1. Build the fixed space once

```bash
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
space=assets/molecular_space
scene=scenarios/ncm811_li_high_voltage
mkdir -p outputs
python -m ccmr.fixed_space --packet-manifest "$space/packets/manifest.json" \
  --universe "$space/candidate-universe.jsonl.gz" --output outputs/fixed_space.npz
```

### 2. Construct the objective query

The frozen backend uses two visible GPUs and a memory budget of 38 GiB per device for model placement. Verify the local model against the provided checksums before loading it. The backend also checks [the frozen configuration](configs/frozen_backend.json). Use trusted local model files because the loader enables custom model code.

```bash
(cd assets/models/Intern-S2-Preview && sha256sum -c ../model_weights.sha256)
CUDA_VISIBLE_DEVICES=0,1 python -m ccmr.gradient_query \
  --root . --space outputs/fixed_space.npz \
  --scenario "$scene/definition/ncm811_wordings.json" --output outputs/query.npz
```

Use `ncm811_wordings_k32.json` with a separate output path for the 32-wording comparison. New scenarios must preserve the packet position and prompt lengths across paraphrases. The query builder checks the tokenized inputs.

### 3. Rank the library on CPU

```bash
python -m ccmr.rank_gradient --query outputs/query.npz --space outputs/fixed_space.npz \
  --packet-manifest "$space/packets/manifest.json" \
  --universe "$space/candidate-universe.jsonl.gz" --top 100 --output outputs/top100.csv
```

With an existing query and fixed space, this step requires no language model. The score is the mean margin at the centroid plus the dot product of the consensus gradient with the centered packet. Ties are resolved by molecule ID. To score a separate packet archive in the same coordinates, replace the manifest and universe arguments with `--packets samples.npz`. The archive must contain `packets` and unique Unicode `ids`.

### 4. Evaluate sensitivity to wording

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m ccmr.sensitivity extract --root . \
  --scenario "$scene/definition/ncm811_wordings_k32.json" \
  --space outputs/fixed_space.npz --output outputs/orders.npz
python -m ccmr.sensitivity analyze --gradients outputs/orders.npz \
  --space outputs/fixed_space.npz --manifest "$space/packets/manifest.json" \
  --universe "$space/candidate-universe.jsonl.gz" \
  --protocol "$scene/sensitivity/gradient_wordings_protocol.json" --output outputs/summary.json
```

The analysis uses 64 seeded partitions of 32 wordings. Each partition compares disjoint groups of size 1, 2, 4, 8 and 16. The fixed split is reported separately from random-split statistics.

## Reproduction scope of the original release

The source release was checked against the 73,680-candidate library using saved queries and per-order gradients. The K=16 Top 100 CSV matched byte for byte. The K=32 Top 100 matched in identity and order, with a maximum absolute score difference below 1e-15. Median Top 100 overlaps across the five group sizes were 40.5%, 56.5%, 66.0%, 77.0% and 84.0%.

Fresh training and full GPU query extraction were outside these replay checks. Training and ablation modules preserve research-specific data contracts. They require external training splits, caches, selected checkpoints and matching provenance records under the paths specified by their configurations. Historical source bindings for the ungrouped control refer to the original preparation environment. The screening workflow above starts from frozen packets and runs independently of those training records.
