# Verified Alarm Sharing for Byzantine-Robust Federated Intrusion Detection

Code and results for a federated intrusion detector that learns new attack families quickly without giving up Byzantine robustness.

Byzantine-robust aggregation rules (Median, Trimmed Mean, Multi-Krum, Bulyan, FLTrust, Centered Clipping) discard or shrink updates that disagree with the majority. A new attack family is usually seen first by a few clients, so these rules also suppress the updates that would teach the model that family. The proposed method keeps the robust aggregator and adds a second, verified alarm channel:

1. Each client clusters the attack flows its model misses and proposes small balls in feature space (prototypes), each shrunk until none of the client's own benign flows lies inside.
2. Every client reports how often each prototype fires on a fresh sample of its own benign traffic.
3. The server drops the `b` highest reports, averages the rest, and accepts a prototype only if it fits a per-owner false-alarm budget `eps_tot / P`. Accepted prototypes are re-verified every round and expire when not renewed.
4. The final score is `max(base model score, 1[x inside an accepted prototype])`, so recall is never below that of the base aggregator.

In the code the method is called `mona`; in the tables and figures it is called "Proposed".

## Main results

20 clients, 4 of them Byzantine, leave-one-family-out drift, 8 attacks, 3 seeds, 2,853 federated runs.

| | CIC-IDS2017 | UNSW-NB15 | Edge-IIoTset |
|---|---|---|---|
| Zero-day recall, Centered Clipping (%) | 88.0 | 76.8 | 93.8 |
| Zero-day recall, Proposed (%) | **92.8** | **78.0** | 93.9 |
| Gain, Holm-corrected Wilcoxon *p* | +4.7, *p* < 1e-8 | +1.2, *p* < 1e-9 | +0.1, n.s. |
| New family at one client: Centered Clipping / Proposed (%) | 8.1 / **89.2** | 27.2 / 30.3 | 77.8 / 84.3 |

Under every attack, the alarm channel adds 0.47 percentage points of false-positive rate on average (2.5 at most in any run). Without verification, an allergy attack adds 66 to 71 points. Plain FedAvg detects more of the new family on UNSW-NB15 (88.8%), but it collapses under Gaussian-noise poisoning when there is no drift. Full results and ablations are in `results/`.

## Repository layout

```
src/mona_fl_ids.py                  complete pipeline: data loading, model, 7 baseline aggregators,
                                    attacks, the proposed method, experiments E1-E11, analysis
notebooks/MONA_kaggle.ipynb         the same pipeline as a Kaggle notebook (no test scaffolding)
notebooks/kernel-metadata.json      Kaggle kernel settings (GPU, attached datasets)
scripts/run_unit_tests.py           runs the built-in unit tests only (no data needed)
scripts/regenerate_tables_figures.py  rebuilds every table and figure from results/results.jsonl
scripts/make_architecture_figure.py   draws the method overview figure (results/figures/architecture.png)
results/results.jsonl               one JSON line per federated run (all 2,853 runs)
results/tables/                     tables T0-T14 as CSV and LaTeX
results/figures/                    figures F1-F4 (300 dpi)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

A CUDA GPU is recommended for the full experiments. The unit tests and table regeneration run on CPU.

## Usage

Run the unit tests (aggregators, attacks, trainer and the proposed method):

```bash
python scripts/run_unit_tests.py src/mona_fl_ids.py
```

Run the whole pipeline end to end on small synthetic data, as a smoke test:

```bash
MONA_SMOKE=1 MONA_OUT=mona_out python src/mona_fl_ids.py
```

Rebuild all tables and figures from the stored results, without data or training:

```bash
MONA_OUT=results python scripts/regenerate_tables_figures.py src/mona_fl_ids.py
```

### Full experiments on Kaggle

The full run took about 8 GPU hours on a Tesla T4, split over two Kaggle sessions.

1. Set `id` in `notebooks/kernel-metadata.json` to `<your-kaggle-username>/mona-fl-ids`.
2. Push and run: `kaggle kernels push -p notebooks --accelerator NvidiaTeslaT4`.
3. The notebook stops starting new runs after 11 hours (`MONA_TIME_BUDGET_H`). To continue, attach the finished session's output as an input and run again. Completed runs are read from `results.jsonl` and skipped.

### Running locally

The loaders look for each dataset under `/kaggle/input/` or in a folder given by an environment variable: `CICIDS_DIR`, `UNSW_DIR` and `EDGE_DIR`. Results go to `MONA_OUT` (default `mona_out/`).

## Datasets

None of the data is included in this repository.

| Dataset | Source used | Reference |
|---|---|---|
| CIC-IDS2017 | Kaggle `dhoogla/cicids2017` | Sharafaldin et al., ICISSP 2018 |
| UNSW-NB15 | Kaggle `dhoogla/unswnb15` | Moustafa and Slay, MilCIS 2015 |
| Edge-IIoTset | Kaggle `mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot` | Ferrag et al., IEEE Access 2022 |
| IoT-23 (leakage control only) | Hugging Face `19kmunz/iot-23-preprocessed` | Garcia et al., Zenodo 2020 |

Exact duplicate rows and identifier columns (IP addresses, ports, timestamps, flow and sequence identifiers) are removed before splitting.

## Experiments

| ID | Question |
|---|---|
| E1 | Robustness without drift, under 8 attacks |
| E2 | Attacker share from 10% to 40% |
| E3 | Main result: zero-day recall, leave-one-family-out, 8 attacks |
| E4 | Non-IID clients (Dirichlet alpha = 0.1 and 0.5) |
| E5 | IoT-23 leakage control (ports and duplicates) |
| E6 | Computation and communication cost |
| E7 | Sensitivity to the method's settings |
| E8 | Ablations (13 variants) |
| E9 | New family held by a single client |
| E10 | Targeted suppression of one family |
| E11 | False-alarm budget sweep |
