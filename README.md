# Drug Explorer

Cached-results companion for the GDSC2 / CTRPv2 drug-response analysis. It **does not fit models**. After clone it serves `results/bundle/` over HTTP.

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
