# Main CCMR workflow

Run `scripts/ccmr` from the project root. The default method is `ccmr-round1-v1`. It uses the fixed 73,680-molecule library, the frozen Intern-S2 model and the epoch 003 adapter. All results go into new directories. The original single-coordinate workflow remains available via `ccmr.gradient_query` and `ccmr.rank_gradient`.

## Screen the registered battery objective

Expose exactly two available GPUs for fresh Intern-S2 extraction. The default screen uses the original set A of 16 NCM811∥Li descriptions and the positive-electrode objective. Use a new path for each run.

```bash
scripts/ccmr --output outputs/screen --top 0
scripts/ccmr --bank outputs/screen/gradients.npz --output outputs/replay --top 0
cmp outputs/screen/ranking.csv outputs/replay/ranking.csv
```

Each description is processed sequentially with both answer orders. The same margin yields gradients with respect to the 16 × 768 packet and the 16 × 2048 adapter output. Average the gradients over orders and descriptions. Take the dot product of each gradient with its corresponding library matrix. Apply a population z-score to each score vector, add them with equal weight and standardize again. The two channels derive from the same model and margin. The score excludes explicit property predictions, quadratic projection and shared-direction suppression. Ties use ascending PubChem CID.

The default output contains the first 100 rows. `--top 0` exports the whole library. `run.json` records the effective request, descriptions, model and index fingerprints, query metadata, score columns via the linked CSV, times and output hash. A complete run has both `run.json` and `ranking.csv`. A bank can supply an exact subset of its descriptions only when the objective, IDs, context strings, backend and space agree.

## Change the request

```bash
scripts/ccmr --objective 'Prioritize additives that reduce gas generation during cycling.' \
  --output outputs/gas
scripts/ccmr parse --text '提高锂金属沉积和剥离的可逆性' --output outputs/request.json
scripts/ccmr --request outputs/request.json --output outputs/plating
scripts/ccmr --constraints '{"I":[1,null],"A":[-1,null]}' --output outputs/property
```

Create the parent directory before using `parse`. The local Qwen3-14B parser runs on one GPU. Inspect the saved goal and constraints for unfamiliar requests. `--text` combines parsing and retrieval and releases the parser before gradient extraction. `--objective` bypasses normalization and passes the functional text directly to the frozen model.

The saved positive-electrode goal uses set A for continuity with the registered screen. Other goals default to the common cell descriptions in [ccmr_goals.json](../configs/ccmr_goals.json). **Pass `--neutral` for both goals when comparing functions.** This fixes the same 16 descriptions for both objectives. Save separate gradients for each goal. The two known intents can be normalized to saved wording, so distinguish parser consistency from raw language robustness.

For a custom background, supply a shared `--scenario` file with `paraphrases` entries containing `id` and `context`, and pass each goal via `--objective`. A scenario used alone must also include its own `objective`.

### Explicit electronic properties

A structured request has `goal` (string or null) and `code` (object). Each explicit constraint takes a direction, +1 for higher or −1 for lower, and a threshold in eV. A null threshold uses the candidate median.

| Key | Quantity in the model's sign convention |
| --- | --- |
| F | FSI⁻ affinity, negative of binding energy |
| L | Li⁺ affinity, negative of binding energy |
| I | Vertical gas-phase ionization energy |
| A | Vertical gas-phase electron affinity |
| S | Neutral THF stabilization, negative of transfer energy |

For a pure property request the CPU ranks the joint probability based on local calibration residuals. The product of marginal probabilities is exported alongside it as a baseline. FSI⁻ estimates use the method-sensitive GFN2 proxy. Combining an explicit constraint with a functional goal invokes exploratory scoring, multiplying the joint probability by the ascending average rank of the dual score divided by N + 1. These scores have different interpretations from the functional screen.

## Check sensitivity and property contributions

```bash
scripts/ccmr extract \
  --scenario scenarios/ncm811_li_high_voltage/definition/ncm811_wordings_k32.json \
  --output outputs/bank.npz
scripts/ccmr --bank outputs/bank.npz --top 0 --output outputs/set_a
scripts/ccmr diagnose --bank outputs/bank.npz --run outputs/set_a --output outputs/check
```

The main ranking still uses set A. Diagnostics evaluate one fixed and 64 seeded random disjoint pairs for K = 1 and 16. They also fit the full ranking scores to five predicted properties, their squares and pairwise products with an intercept. The residual measures variation outside this fitted basis. It cannot establish a molecular mechanism. Diagnostics write separate files and leave the ranking unchanged.

## Frozen resources and replay

The entry point prefers the project runtime under `assets/runtime/python`. Otherwise it uses `PYTHON` or `python3`. The reference extraction uses the local `assets/runtime/interns2-extra` packages (causal-conv1d 1.7.0 and FLA 0.5.2). Changing kernels can shift rankings. Archive the original gradient bank for CPU replay and inspect the recorded backend before comparing fresh runs.

The model files and large arrays are stored separately from Git. Use the original fixed space and candidate universe in `assets/molecular_space`, the original frozen backend, and the aligned indices in `assets/models/ccmr_v2`. The latter include `pack.npy`, `embedding.npy`, `library.csv` and `library_field.npz`. Only text parsing needs Qwen3-14B. No experimental branch is needed at runtime.

```bash
sha256sum -c configs/ccmr_v2.sha256
sha256sum -c configs/property_features.sha256
PYTHONPATH=src python -m ccmr.rebuild_field --output outputs/rebuilt.npz
cmp assets/models/ccmr_v2/library_field.npz outputs/rebuilt.npz
```

Use a trusted environment with scikit-learn 1.7.2 and joblib 1.5.3 to rebuild the property index. The five frozen models use the cached descriptors and retain the 1,280 out-of-fold training predictions. Rebuilding leaves the installed index in place. Routine screens check the candidate table and response index, and `--verify-index` also hashes both large matrices.
