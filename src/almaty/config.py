"""Global constants. Every stochastic step takes its seed from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "reports" / "results"
FIGURES = ROOT / "reports" / "figures"
MODELS = ROOT / "models"
DATA = ROOT / "data"

BASE_SEED = 42
N_SEEDS = 5          # repeats for every result that depends on randomness
N_BOOT_ARI = 20      # bootstrap samples for cluster stability (Stage 1)
N_BOOT_CI = 2000     # bootstrap draws for 95% intervals (Stage 3)

SEEDS = [BASE_SEED + i for i in range(N_SEEDS)]

for _d in (RESULTS, FIGURES, MODELS, DATA):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:
        # read-only deployment (the API container runs as a non-root user and only reads models/);
        # the output folders are needed by the training scripts only
        pass
