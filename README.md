# The Hidden Districts of Almaty

Machine Learning II, final research project (RK2), **variant 1: urban mobility**.
Thesis to defend: *clusters of urban behaviour reflect infrastructure, not people.*

Real zone-level mobility data for Almaty is not public, so the project runs on a **synthetic Almaty**
(`src/almaty/synth.py`): 154 zones, 126 days, hourly demand, with the true mobility type of every zone
known and the strength of any *direct* income effect adjustable. This is what makes the thesis testable
and the test calibratable. It is also the main limitation: nothing here is a claim about the real city.

| Document | Where |
|---|---|
| Dataset overview notebook (in Russian): what is in `data/` and how the synthetic city is built | `notebooks/dataset_overview.ipynb` |
| Walkthrough notebook: runs Stages 1-4 live and checks every number against the saved results | `notebooks/walkthrough.ipynb` |
| **Full report** (all stages in detail, viva answers, screenshots of the work) | `reports/full_report.pdf` (built by `make full-report`) |
| Model Card (1 page) | `reports/model_card.pdf` / `reports/model_card.md` |
| Viva notes (one answer per typical question, with numbers) | `reports/viva_notes.md` |
| Every number in the documents | `reports/results/stage{1..4}.json` |
| Figures | `reports/figures/` |
| Dataset snapshot (CSV): zones, days, hourly demand | `data/` (see `data/README.md`) |

## Quick start

```bash
git clone https://github.com/Erbarak/project_ml2.git && cd project_ml2
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make all            # export data/, stages 1-4, then the PDFs  (~6 min on 2 CPU cores)
make test           # pytest
make lint           # ruff
make notebook       # execute notebooks/walkthrough.ipynb in place (~6 min; reports/ and models/ are not touched)
uvicorn api.main:app --reload
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' -d @examples/predict.json
```

`make all` needs only numpy, pandas, scipy, scikit-learn, matplotlib and reportlab. PyTorch is **not** used:
the VAE and the conditional GAN are written in numpy with hand-derived gradients that are verified against
finite differences in `tests/test_nn.py`.

## What is where (requirements checklist)

| Stage | Requirement | Implementation |
|---|---|---|
| 1 | EDA, >= 2 clustering and >= 2 reduction methods | PCA + t-SNE; K-means, GMM, Ward: `src/almaty/clustering.py`, `scripts/run_stage1.py` |
| 1 | k by >= 3 criteria; stability over 20 bootstraps (ARI) | silhouette, Davies-Bouldin, GMM BIC; `bootstrap_ari`; rule in `choose_k` |
| 1 | plain-language profiles; the trap | `features.name_clusters`; null-model experiment `null_experiment` |
| 2 | VAE + GAN, latent plot, interpolation, beta sweep | `generative.py` (`BetaVAE`, `ConditionalGAN`), `scripts/run_stage2.py` |
| 2 | mode-collapse test, quality metric, TSTR, NN privacy | `gen_metrics.py` (precision/recall/diversity, MMD, Frechet, `nn_privacy`) |
| 3 | 2 fairness metrics with 95% bootstrap CIs, intersectional group, proxy, mitigation + trade-off, Model Card | `fairness.py`, `scripts/run_stage3.py`, `reports/model_card.*` |
| 4 | FastAPI `/predict` `/health`, Pydantic | `api/main.py`, `src/almaty/serving.py` |
| 4 | Dockerfile, >= 5 pytest tests, GitHub Actions, MLflow, drift (PSI + KS), rollback | `Dockerfile`, `tests/` (33 tests), `.github/workflows/ci.yml`, `tracking.py`, `drift.py` + `scripts/run_stage4.py`, section below |
| 5 | case study (Boston Street Bump) and essay *My project in 2030* | report, section 6 |

Randomness: all seeds derive from `src/almaty/config.py` (`BASE_SEED = 42`); results that depend on randomness are
mean ± sd over 5 seeds (`N_SEEDS`) and bootstrap CIs use 2,000 draws (`N_BOOT_CI`).

## API

`POST /predict` takes the zone's share of weekday and weekend demand per hour (each list has 24 values in [0, 1] summing to 1)
and returns the mobility type, probabilities, an `unusual_profile` flag and a disclaimer. Invalid input returns HTTP 422.
`POST /drift/check` takes >= 30 recent profiles and returns PSI and KS per monitored feature against the training reference.
The service is a **group-level planning tool; it must not be used for decisions about individuals.**

## Monitoring and runbook

Lesson from the drift simulation (report, section 5): the textbook rule *PSI > 0.2* is nearly blind to a localised
change (a bus lane on 20% of zones) because 154 zones and 5 bins give PSI a large noise floor. Alert thresholds are therefore
**calibrated on a no-change null** (per-feature 99th percentile of PSI, `models/drift_thresholds.joblib`) and combined with a
Bonferroni-corrected KS test.

When an alert fires:
1. **Pipeline first.** Missing hours, duplicated zones, time-zone shifts and unit changes look exactly like drift. Fix these before touching the model.
2. **Which features moved?** Evening and morning shares moving together points to a real behaviour change (e.g. a new bus lane).
3. **Do zone types change?** Compare `predict_matrix` on the reference and current profiles. A large share of re-typed zones means the
   classifier's *outputs* have changed for planners, not just its inputs.
4. **If the change is real:** refit on a recent window (`scripts/run_stage1.py`), shadow-run for a week, compare type assignments with
   the live model, and only then promote it as a new version (below).

## Rollback plan

Every release is three things with the same name: a git tag, the model file `models/mobility_clusters.joblib`, and a Docker image.

```bash
# release
git tag model-v1.0.0 && docker build -t hidden-districts:model-v1.0.0 .

# roll back to a known-good release
make rollback TAG=model-v1.0.0       # restores the model file from the tag and rebuilds the image
docker run --rm -p 8000:8000 hidden-districts:model-v1.0.0
curl -sf localhost:8000/health        # must return {"status":"ok", ...}
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' -d @examples/predict.json
```

Roll back when any of these holds after a deployment: `/health` returns non-200 or `/predict` 5xx rate above 2% for 5 minutes;
more than 30% of reference zones change type versus the previous model without a known cause; the share of `unusual_profile`
responses exceeds 15%; or the fairness check (`scripts/run_stage3.py`) shows a larger WAPE gap whose 95% CI no longer overlaps the previous one.
Keep the failed model and the input window for analysis; do not delete them.

## Verification status (be honest in the viva)

| Item | Status when this repository was written |
|---|---|
| `make all` (stages 1-4, report) | run end to end; all numbers in the PDFs come from the produced JSON files |
| `pytest` | **33 passed** (including the 3 FastAPI tests), Python 3.10 on Windows and Python 3.12 on Ubuntu in GitHub Actions |
| `docker build` and the container smoke test | **passed in GitHub Actions** (the first run found a start-up bug in the container, fixed in `c3c4f28`); not run locally (no Docker daemon) |
| `ruff check .` | run locally; all checks passed (code, tests, scripts and notebooks) |
| GitHub Actions (`ruff`, `pytest`, build) | **all three jobs pass** on `main` |
| MLflow | `requirements.txt` lists it; `tracking.py` uses it when installed and otherwise appends to `mlruns_local/runs.jsonl` (the fallback is what ran) |
| UMAP | not installed; PCA + t-SNE meet the "two methods" requirement; adding `umap-learn` is a small extension |

## Use of AI tools and your own contribution

The code, figures and first draft of the text were produced with an AI assistant (Claude, Anthropic). The course rules require that
you state this (it is stated in the report) **and that you can explain and reproduce everything in the viva**; a missing individual
contribution in the Git history is penalised. Read `reports/viva_notes.md`, run each stage yourself, change something small
(a seed, `penetration_gap`, `income_effect`) and watch the numbers move, and commit your own work stage by stage.

## Layout

```
notebooks/    dataset_overview.ipynb (tour of data/), walkthrough.ipynb (Stages 1-4 live, Model Card at the end)
src/almaty/   synth, features, clustering, nn, generative, gen_metrics, fairness, drift, serving, tracking
scripts/      run_stage1..4.py, run_all.py, make_report.py
api/main.py   FastAPI service
tests/        pytest suite (gradient checks, determinism, validation, drift, fairness, collapse, privacy, API)
reports/      full_report.pdf, model_card.*, viva_notes.md, figures/, results/*.json, screenshots/
models/       mobility_clusters.joblib (served model), drift_thresholds.joblib
```
