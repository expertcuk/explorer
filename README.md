# Drug Explorer

Code and results for the study *Penalty structure can determine whether gene expression appears to add predictive information beyond tissue lineage in cancer cell line drug response*, plus the Drug Explorer web app that serves its per-compound results.

- **Explorer** (this section and the next two): serves the precomputed `results/bundle/` over HTTP. It **does not fit models**.
- **Reproducing the paper**: see [Reproducing the analysis](#reproducing-the-analysis) below.
- **Run reports**: the JSON summary written by each analysis run is in [`reports/`](reports/).
- **Pre-registration**: [`PREREGISTRATION_ctrp_frozen.md`](PREREGISTRATION_ctrp_frozen.md), committed at `1b4aa1b`.
- **Frozen artifacts**: cell-line partitions, compound inclusion lists, identifier maps and SHA-256 manifests are in [`frozen_artifacts/`](frozen_artifacts/).

## What you need

| Item | Required to run the app? |
|---|---|
| This repository (source + `results/bundle/` + `config/config.yaml`) | Yes |
| Python 3.11 or newer | Yes |
| `fastapi`, `uvicorn`, `pyyaml` | Yes |
| `data/`, run directories, scikit-learn, lightgbm | No |

The bundle is 534 JSON files, about 23.5 MB. Visitors’ browsers also load [Observable Plot](https://cdn.jsdelivr.net/npm/@observablehq/plot@0.6/+esm) and Google Fonts; charts need outbound HTTPS from the client.

## Local run

```bash
git clone https://github.com/expertcuk/explorer.git
cd explorer
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-web.txt
export PYTHONPATH=src              # Windows PowerShell: $env:PYTHONPATH='src'
python -m drugresp serve --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/

Use `python -m drugresp serve`, not the `drugresp` console script (that boots the modelling pipeline).

Check:

```bash
curl -s http://127.0.0.1:8000/api/health
```

`ok` should be true, `modelling` false, `n_files` 534.

Working directory must be the clone root so `config/config.yaml` and `results/bundle/` resolve.

## VPS with nginx

Copy the clone to e.g. `/opt/cellpanel`. Create the venv there as above. Install the systemd unit and nginx site from `deploy/`:

```bash
sudo cp deploy/drug-explorer.service /etc/systemd/system/
# edit WorkingDirectory / PYTHONPATH / ExecStart if the clone is not /opt/cellpanel
sudo systemctl daemon-reload
sudo systemctl enable --now drug-explorer

sudo cp deploy/nginx.conf.example /etc/nginx/sites-available/drug-explorer
# set server_name and TLS paths
sudo ln -s /etc/nginx/sites-available/drug-explorer /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
sudo certbot --nginx -d explorer.example.org
```

Bind uvicorn to `127.0.0.1` only. Open ports 80/443; do not open 8000.

There is no application login. For a private host, add nginx basic auth or put the machine on a VPN.

After `git pull`:

```bash
sudo systemctl restart drug-explorer
```

The process caches `drugs.json` and `summary.json` on first request.

## Layout the app reads

```
config/config.yaml          # paths.results → results/
results/bundle/
  drugs.json
  summary.json
  drug_<id>_scatter.json    # 266
  drug_<id>_features.json   # 266
src/drugresp/app.py
src/drugresp/web/static/    # index.html, app.js, styles.css
```

## Optional modelling install

Not required to serve the Explorer. The full package extras (`pandas`, `scikit-learn`, …) are only for reproducing the analysis runs. Those artifacts are not in git (`data/`, `results/runs/`).

## Reproducing the analysis

The source data are not redistributed here. The pipeline downloads them from the public URLs in `config/config.yaml` (GDSC release 8.5, DepMap via figshare, Cellosaurus, and the CTRPv2 PharmacoGx PSet) and records a SHA-256 checksum for each file on first download.

### Install

Python 3.11 or newer. The results in the paper were produced with Python 3.14 and the exact package versions in `requirements-analysis.txt`.

```bash
git clone https://github.com/expertcuk/explorer.git
cd explorer
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-analysis.txt
pip install -e .
```

### Run

Run every command from the repository root. Each analysis writes only to `results/runs/<run-id>/`. Use the run IDs exactly as shown: later steps read earlier runs by name.

```bash
# Data acquisition, harmonisation, cleaning, partition, features, baselines
python -m drugresp run
python scripts/acquire_remaining.py

# GDSC2 development analyses
python -m drugresp block0c --run-id v1_grid_narrow
python -m drugresp block0c --run-id v2_sample_diag
python -m drugresp full --run-id v2_full
python -m drugresp ridge_compare --run-id v2_ridge_compare
python -m drugresp metric_fix --run-id v2_metric_fix
python -m drugresp lineage_baseline --run-id v3_lineage_baseline
python -m drugresp lineage_unpenalized --run-id v3_lineage_unpenalized_sample
python -m drugresp two_stage_full --run-id v4_two_stage_full
python -m drugresp negative_controls --run-id v4_shuffle
python -m drugresp negative_controls --run-id v4_random_features
python -m drugresp reproducibility --run-id v5_reproducibility
python -m drugresp sanity --run-id v5_sanity
python -m drugresp lift_diagnostics --run-id v6_lift_diagnostics
python -m drugresp chemosensitivity --run-id v7_chemosensitivity

# GDSC2 frozen holdout (reads the frozen cell lines; run once)
python -m drugresp frozen_final --run-id v8_frozen_final

# CTRPv2 replication and penalty structure
python -m drugresp ctrp_replication --run-id v9_ctrp_replication
python -m drugresp joint_penalty --run-id v10_joint_penalty
python -m drugresp robustness --run-id v11_robustness
python -m drugresp resampling_audit --run-id v12_resampling_audit
python -m drugresp verification --run-id v13_verification
python -m drugresp ctrp_penalty    # writes v14_ctrp_penalty, then the pre-registered v15_ctrp_frozen
python -m drugresp closing_checks --run-id v16_closing_checks

# Explorer bundle
python -m drugresp bundle --run-id v17_bundle_refresh
```

Every run records its resolved configuration, package versions and the git commit, and refuses to write on a dirty working tree.

### Where the paper's main results come from

| Result in the paper | Run report |
|---|---|
| GDSC2 penalty-structure arms and paired lifts | `reports/v10_joint_penalty/` |
| Centring and leave-one-drug-out checks | `reports/v11_robustness/` |
| Bootstrap design audit | `reports/v12_resampling_audit/` |
| GDSC2 frozen holdout | `reports/v8_frozen_final/` |
| Removal of general chemosensitivity | `reports/v7_chemosensitivity/` |
| Negative controls: label permutation and random features | `reports/v4_shuffle/`, `reports/v4_random_features/` |
| CTRPv2 replication, shared compounds, response sign check | `reports/v9_ctrp_replication/`, `reports/sign_check.json` |
| CTRPv2 penalty structure (development) | `reports/v14_ctrp_penalty/` |
| CTRPv2 pre-registered frozen test | `reports/v15_ctrp_frozen/` |
| Scale-matched baselines | `reports/v16_closing_checks/` |

### Checking the pre-registration

The pre-registration was committed before any CTRPv2 penalty-structure run, and the frozen-test report records that commit:

```bash
git log --format="%h %ad %s" --date=iso      # 1b4aa1b precedes the analysis code commit
git show --stat 1b4aa1b                      # adds only PREREGISTRATION_ctrp_frozen.md
grep preregistration_commit reports/v15_ctrp_frozen/ctrp_frozen_report.json
```

### Frozen artifacts

`frozen_artifacts/` holds byte-identical copies of the small files that fix the study design, at the paths the pipeline uses:

| File | Content |
|---|---|
| `data/processed/partition.parquet` | GDSC2 cell lines: patient group, development or frozen split, fold, lineage |
| `data/processed/ctrp/partition.parquet` | The same for CTRPv2 |
| `results/inclusion.json`, `data/processed/ctrp/inclusion.json` | Compounds included and excluded, with the rule applied |
| `data/processed/cell_crosswalk.parquet` | DepMap to Sanger cell-line identifiers |
| `data/processed/compound_map.parquet`, `data/processed/ctrp/compound_map.parquet` | Compound identifiers and InChIKeys |
| `data/processed/collapse_map.json`, `data/processed/ctrp/collapse_map.json` | Raw to collapsed lineage labels |
| `data/interim/pubchem_inchikey_cache.json` | The PubChem InChIKey resolutions used for cross-screen matching |
| `results/immutable_checksums.json`, `results/ctrp_immutable_checksums.json` | SHA-256 of every frozen file, recorded when it was created |
| `results/raw_checksums.json` | SHA-256 of every downloaded source file |

Processed response and expression matrices are not redistributed. The pipeline regenerates them from the source files, and the manifests record their checksums.

Check the committed copies, or a reproduction, against the manifests:

```bash
python scripts/verify_frozen_artifacts.py            # committed copies
python scripts/verify_frozen_artifacts.py --tree .   # files regenerated in data/ and results/
```

### Tests

```bash
pytest
```

Tests that need the downloaded data skip themselves on a fresh clone and run once `python -m drugresp run` has completed.

## Licence

MIT. See [`LICENSE`](LICENSE).

## Citation

See [`CITATION.cff`](CITATION.cff). A preprint describing the study is in preparation; this section will link to it once posted.

