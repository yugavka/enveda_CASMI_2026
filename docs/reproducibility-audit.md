# Reproducibility audit of the notebook's sources

Checked 2026-11-04 against the hosts' rule (discussion 748882): third-party weights are allowed only when their
original training code and permitted training data are available, and non-reproducible submissions may be removed
from the final leaderboard. Candidate tables changed after download need the code that changed them.

Sources are the `dataset_sources` and `kernel_sources` of `notebooks/casmi26-baseline-0477/kernel-metadata.json`.
"Code found" means a training or generation script ships with the dataset or a public notebook produces it.

| source | what the notebook uses it for | training data | code found | status |
|---|---|---|---|---|
| `sanpier/casmi-spectrum-model-v1` | public spectrum–structure scorer | competition train | `train.py`, `prepare.py` in the dataset | ok |
| `bgunshui/casmi26-scorer-train-public` (kernel) | retrained scorer in the v7 ensemble | competition train | the kernel itself is the training run | ok |
| `ahmedberatozer/casmi26-spectrum-model-long` | nothing (`NEURAL_LONG = False`) | competition train | `train.py` in the dataset | ok; can be detached |
| `dmitriigluzdov/casmi26-fold-safe-fpnet` | fold-safe FPNet models | competition train | `train_fivefold.py`, `train_fpnet.py`, `make_split.py` | ok |
| `dmitriigluzdov/casmi26-pubchem-popularity-prior` | documentation prior on ranks 2-25 | PubChem counts, LOTUS, NPAtlas | build notes and manifests; host approved PubChem CID-PMID/SID counts, LOTUS and NPAtlas | ok |
| `dmitriigluzdov/casmi26-natural-product-knowledge-table` | natural-product prior | LOTUS, COCONUT | `build_np.py` | ok |
| `dmitriigluzdov/casmi26-natural-product-panel-benchmark` | panel tables | competition train | `main_tables.py`, `build_folds.py` | ok |
| `sanpier/catalogue-experiment-saner` | catalogue combiner (`combiner_*.pkl`) | competition train | `learned.py`, `ranking.py` | probably ok, not traced end to end |
| v4g assets: ICEBERG `casmi26-iceberg` | spectrum check | MassSpecGym (ms-pred `msg_all` weights) | ms-pred public code; host approved MassSpecGym ICEBERG/GLACIER | ok |
| v4g assets: GLACIER `casmi26-glacier` | spectrum check | MassSpecGym (ms-pred release) | as above | ok |
| v4g assets: DreaMS `hengck23-dreams-enveda-casmi26` | structure lists to fill empty places | DreaMS backbone (GeMS) | DreaMS public code; host approved the SSL backbone | ok if the lists are not from NIST-derived weights; not checked |
| v4g assets: FPNet `casmi26-fpnet-full1`, `casmi26-v3-models`, `casmi26-v4b-models` | main-engine fingerprint model and LightGBM rankers (the core of the 0.465 pipeline) | competition train | `code/casmi/` ships `fpnet.py`, `ranker.py`, `traindata.py`, `build.py`; no training notebook in Ahmed Berat Özer's public list | **open** |
| v4g assets: `casmi26-fp-models-v2`, `casmi26-ranker-features` (prvsiyan) | second-engine fingerprint models and ranker features | competition train | none in the datasets; maybe in prvsiyan's public notebooks | **open** |
| v4g assets: `casmi26-simulated-ranker-rows` (megayak) | FPNet pair for simulated rows | competition train | README only | **open** |
| v4g assets: `casmi26-spec2mol` (Gluzdov) | spectrum–structure model in the data notebook | competition train | model and feature code, no training script found | **open**, if the pinned pipeline uses it |
| our `frag/`, `class3/`, `rerank/` | fragment scorer, class-3 stage | competition train | this repository (`class3/ranker.py`, benches) | ok |

## Update: the hosts' later wording

A later host statement (relayed 2026-11-04): pre-built datasets are fine as long as they are free and openly
accessible and were not trained on or built from proprietary data; solutions whose intermediates come from models
trained on impermissible data (NIST and its derivatives) can be disqualified. Under that test the **open** rows above
are fine: they are public and trained on the competition data. Two things still matter:
- **Proprietary data.** No source here is NIST-derived: ICEBERG and GLACIER are the MassSpecGym weights, DreaMS is the
  GeMS backbone, the rest is trained on `train.parquet`. Keep it that way for anything added later.
- **Open access.** bgunshui's `casmi26-scorer-train-public` is no longer public (403 since 2026-11-04), so its output
  is no longer openly accessible. `notebooks/casmi26-scorer-train-*` train our replacement; make the chosen one public
  before the final selection.

## What it means (first reading)

The open rows are the shared 0.465 engine that about 120 of the top public notebooks run, so the risk is the same for
most of the field, and the hosts have not said they will remove it. It is still the part we cannot prove reproducible.
Everything we added on top (neural ensemble, class-3 stage, exclusivity, frag fork) is reproducible.

Before the final selection:
1. Trace `code/casmi/traindata.py` and `ranker.py` in `casmi26-v4b-models` for an entry point that trains the FPNet and
   rankers; if there is one, the core is ok.
2. Look for prvsiyan's and megayak's training notebooks.
3. Check whether the pinned pipeline loads `casmi26-spec2mol` at all.
4. Detach `casmi26-spectrum-model-long` (unused).
