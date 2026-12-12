"""Run every stage in order and log headline metrics (MLflow or JSONL)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from almaty.tracking import log_run  # noqa: E402
from almaty.utils import load_json  # noqa: E402

STAGES = ["run_stage1.py", "run_stage2.py", "run_stage3.py", "run_stage4.py"]


def headline(i):
    j = load_json(f"stage{i}.json")
    if i == 1:
        return {"k": j["k_selection"]["chosen"], "silhouette": j["silhouette_kmeans"],
                "stability_ari": j["stability_ari_20boot"]["kmeans"]["mean"]}
    if i == 2:
        return {"beta_star": j["beta_star"], "cgan_mmd2": j["generation_quality"]["cgan_mmd2"]["mean"],
                "tstr_macro_f1_real": j["tstr"]["real"]["macro_f1"]["mean"]}
    if i == 3:
        return {"wape_gap": j["aggregate"]["base"]["wape_gap"]["mean"],
                "overall_wape": j["aggregate"]["base"]["overall_wape"]["mean"]}
    return {"detect_calibrated": j["headline"]["detect_rate_calibrated"],
            "null_false_alarm": j["null_8w"]["false_alarm_rate_calibrated"]}


for i, s in enumerate(STAGES, 1):
    subprocess.run([sys.executable, str(ROOT / "scripts" / s)], check=True)
    print("tracking backend:", log_run(f"stage{i}", {"script": s}, headline(i)))
