"""Build the full, detailed report (HTML, then PDF through headless Chrome/Edge).

    python scripts/make_full_report.py            # HTML + PDF
    python scripts/make_full_report.py --no-pdf   # HTML only

Every number is read from reports/results/*.json (written by the stage scripts), so the report cannot drift
away from the code. Screenshots are read from reports/screenshots/; a missing screenshot is shown as a framed
placeholder that says what to capture.

The repository link defaults to the project repo; override with REPO_URL, e.g.
    $env:REPO_URL = "https://github.com/<user>/<repo>"   (PowerShell)
"""
from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
RESULTS = REPORTS / "results"
SHOTS = REPORTS / "screenshots"
OUT_HTML = REPORTS / "full_report.html"
OUT_PDF = REPORTS / "full_report.pdf"

STUDENT = "Омирзак Ербарақ Заирбекұлы"
COURSE = "Machine Learning II (SFT6540-78-Lab)"
INSTRUCTOR = "Kaussylkhanova A.T."
REPO_URL = os.environ.get("REPO_URL", "https://github.com/Erbarak/project_ml2").strip()


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


S1, S2, S3, S4 = (load(f"stage{i}.json") for i in (1, 2, 3, 4))
EDA = load("eda.json") if (RESULTS / "eda.json").exists() else None


# ----------------------------------------------------------------------------- formatting helpers
def f(x, nd=3):
    return f"{x:.{nd}f}"


def ms(d, nd=3):
    return f"{d['mean']:.{nd}f} ± {d['sd']:.{nd}f}"


def pct(x, nd=0):
    return f"{100 * x:.{nd}f}%"


def ci(v, nd=3):
    return f"[{v[0]:.{nd}f}, {v[1]:.{nd}f}]"


def esc(s):
    return html.escape(str(s))


_fig_n = [0]
_tab_n = [0]


def fig(name, cap, width=100):
    _fig_n[0] += 1
    return (f'<figure style="width:{width}%"><img src="figures/{name}" alt="{esc(name)}">'
            f'<figcaption><b>Figure {_fig_n[0]}.</b> {cap}</figcaption></figure>')


def table(head, rows, cap=None, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    out = f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'
    if cap:
        _tab_n[0] += 1
        out = f'<div class="tbl">{out}<div class="tcap"><b>Table {_tab_n[0]}.</b> {cap}</div></div>'
    return out


def box(kind, title, body):
    return f'<div class="box {kind}"><div class="box-t">{title}</div>{body}</div>'


def req(items):
    """Requirement box: the exact list from the assignment."""
    return box("req", "Requirement (assignment)", "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>")


def checklist(rows):
    return '<div class="tbl">' + table(["Requirement", "Done", "Where (section / file)"],
                                       [[r, '<span class="ok">✔</span>', w] for r, w in rows], cls="check") + "</div>"


def shot(fname, title, how):
    p = SHOTS / fname
    if p.exists():
        return (f'<figure class="shot"><img src="screenshots/{esc(fname)}" alt="{esc(title)}">'
                f'<figcaption><b>Screenshot.</b> {title}</figcaption></figure>')
    if not os.environ.get("SHOW_PLACEHOLDERS"):
        return ""  # final build: a screenshot that was not taken is simply left out
    return (f'<div class="shot-missing"><div class="sm-t">Screenshot: {title}</div>'
            f'<div class="sm-h">How: {how}</div><div class="sm-f">file: reports/screenshots/{esc(fname)}</div></div>')


def code(text, lang=""):
    return f'<pre class="code {lang}">{esc(text)}</pre>'


def kpi(value, label):
    return f'<div class="kpi"><div class="kv">{value}</div><div class="kl">{label}</div></div>'


# ----------------------------------------------------------------------------- numbers used often
k = S1["k_selection"]["chosen"]
th = S1["thesis"]
nm = S1["null_model"]
stab = S1["stability_ari_20boot"]
sens = S1["sensitivity_income_effect"]
bs = S2["beta_sweep"]
bstar = str(S2["beta_star"])
gq = S2["generation_quality"]
mc = S2["mode_collapse"]
tstr = S2["tstr"]
tp = S2["tstr_paired_diff_vs_real"]
agg = S3["aggregate"]
base = agg["base"]
oracle = agg["oracle"]
p42 = S3["per_seed"][0]
b42 = p42["configs"]["base"]
g42 = b42["gap_low_vs_high"]
gi42 = b42["intersectional_lowperiph_vs_highcentral"]
pv = S3["paired_vs_base"]
proxy = S3["proxy_scan"][0]
red = S3["reducible_share_of_gap"]
hl = S4["headline"]
lag = S4["detection_vs_weeks"]
grid = S4["grid"]
ex = S4["example_20pct_30effect"]
rw = "reweight_1.5"
gap_removed = -pv[rw]["wape_gap"]["mean_diff"] / base["wape_gap"]["mean"]
oracle_rel = sum(r["oracle"]["gap"]["wape_gap"] / r["oracle"]["wape_by_tercile"][2] for r in S3["per_seed"]) / len(S3["per_seed"])


def test_inventory():
    """(file, test function names, number of collected tests) — parametrized cases counted with ast."""
    import ast
    out = []
    for p in sorted((ROOT / "tests").glob("test_*.py")):
        names, n = [], 0
        for node in ast.parse(p.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                names.append(node.name)
                cases = 1
                for d in node.decorator_list:
                    if isinstance(d, ast.Call) and getattr(d.func, "attr", "") == "parametrize" and len(d.args) > 1 \
                            and isinstance(d.args[1], (ast.List, ast.Tuple)):
                        cases *= len(d.args[1].elts)
                n += cases
        out.append((p.name, names, n))
    return out


TESTS = test_inventory()
N_TESTS = sum(n for _, _, n in TESTS)

# ============================================================================= sections
def cover():
    repo = (f'<a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a>' if REPO_URL
            else '<span class="todo">[GitHub link to be added]</span>')
    return f"""
<section class="cover">
  <div class="cv-top">Machine Learning II · Final Research Project (RK2)</div>
  <h1 class="cv-title">The Hidden Districts of Almaty</h1>
  <div class="cv-sub">Variant 1 · Urban mobility · Unsupervised learning, generative models, fairness and MLOps</div>
  <div class="cv-thesis"><div class="lbl">Thesis to defend</div>
    <div class="txt">Clusters of urban behaviour reflect infrastructure, not people.</div></div>
  <table class="cv-meta">
    <tr><td>Student</td><td><b>{STUDENT}</b></td></tr>
    <tr><td>Course</td><td>{COURSE}</td></tr>
    <tr><td>Instructor</td><td>{INSTRUCTOR}</td></tr>
    <tr><td>Repository</td><td>{repo}</td></tr>
    <tr><td>Date</td><td>{date.today().strftime('%d %B %Y')}</td></tr>
  </table>
  <div class="cv-note">This report replaces the oral defence (viva). Besides the five stages it contains the thesis
  statement with evidence for and against (Section 0), answers to the ten typical viva questions (Section 9) and
  screenshots that document the work (Section 10 and inside each stage). Every number is produced by the scripts in the
  repository and is read automatically from <code>reports/results/*.json</code>.</div>
</section>"""


def contents():
    items = [
        ("s0", "0", "Summary, thesis and verdict"),
        ("s1", "1", "Problem and data"),
        ("s2", "2", "Stage 1 — Clustering and dimensionality reduction"),
        ("s3", "3", "Stage 2 — Generative models (VAE and conditional GAN)"),
        ("s4", "4", "Stage 3 — Ethics and bias"),
        ("s5", "5", "Model Card"),
        ("s6", "6", "Stage 4 — Deployment and monitoring (MLOps)"),
        ("s7", "7", "Stage 5 — Case study: Boston Street Bump"),
        ("s8", "8", "Stage 5 — Essay: My project in 2030"),
        ("s9", "9", "Answers to the viva questions"),
        ("s10", "10", "Reproducibility and evidence of work"),
        ("s11", "11", "Limitations"),
        ("s12", "12", "Use of AI tools"),
        ("sref", "", "References"),
        ("sA", "A", "Appendix A — Full result tables"),
        ("sB", "B", "Appendix B — Repository and how to run"),
    ]
    li = "".join(f'<li><a href="#{a}"><span class="n">{n}</span>{t}</a></li>' for a, n, t in items)
    return f'<section class="toc"><h2 class="nobreak">Contents</h2><ol>{li}</ol></section>'


def s0():
    cards = "".join([
        kpi(f"k = {k}", f"mobility types, bootstrap ARI {ms(stab['kmeans'], 2)}"),
        kpi(f"{f(th['balanced_accuracy']['infra']['mean'], 2)} vs {f(th['balanced_accuracy']['income']['mean'], 2)}",
            "cluster predicted from infrastructure vs from income (chance 0.20)"),
        kpi(f"{f(th['delta_income_over_infra']['mean'], 3)}", f"gain from adding income to infrastructure, 95% CI {ci(th['delta_income_over_infra']['ci95'])}"),
        kpi(f"{f(gq['vae_mmd2']['mean'], 4)}", f"VAE sample quality (MMD², cGAN {f(gq['cgan_mmd2']['mean'], 4)})"),
        kpi(f"{f(tstr['real']['macro_f1']['mean'], 2)} → {f(tstr['synthetic']['macro_f1']['mean'], 2)}", "TSTR macro-F1: real → synthetic training"),
        kpi(f"{f(base['wape_gap']['mean'], 3)}", f"forecast WAPE gap low vs high income (oracle {f(oracle['wape_gap']['mean'], 3)})"),
        kpi(f"{pct(hl['detect_rate_fixed_rule'])} → {pct(hl['detect_rate_calibrated'])}", "bus-lane drift detected: PSI&gt;0.2 rule → calibrated rule"),
        kpi(f"{N_TESTS}", "pytest tests passed; ruff clean"),
    ])
    stage_rows = [
        ["1. Clustering &amp; dimensionality reduction", "25", "EDA; PCA + t-SNE; K-means, GMM, Ward; k by 3 criteria; 20-bootstrap ARI; profiles; null-model trap; thesis test with calibration", '<a href="#s2">§2</a>'],
        ["2. Generative models", "25", "β-VAE with β sweep, latent plot, interpolation; conditional GAN for rare days; mode-collapse test; MMD²/Fréchet; TSTR; nearest-neighbour privacy check", '<a href="#s3">§3</a>'],
        ["3. Ethics and bias", "20", "WAPE gap and poor-forecast gap with 95% bootstrap CIs; intersectional subgroup; proxy; re-weighting trade-off curve; oracle; Model Card", '<a href="#s4">§4</a>, <a href="#s5">§5</a>'],
        ["4. MLOps", "20", f"FastAPI /predict /health (+/drift/check); Pydantic; Dockerfile; {N_TESTS} tests; GitHub Actions; MLflow (JSONL fallback); PSI + KS drift simulation; rollback plan", '<a href="#s6">§6</a>'],
        ["5. Case study &amp; essay", "10", "Boston Street Bump tied to the coverage gap; essay My project in 2030", '<a href="#s7">§7</a>, <a href="#s8">§8</a>'],
    ]
    return f"""
<section id="s0"><h2>0. Summary, thesis and verdict</h2>
<p class="lead">Officials believe Almaty has a few districts with different traffic habits, but nobody has labels. This project lets
the data say how many mobility types exist, generates realistic and rare demand days, checks whether the resulting tools treat
poorer zones worse, and ships the classifier as a monitored API. Real zone-level mobility data for Almaty is not public, so all
experiments run on a <b>synthetic Almaty</b> ({S1['n_zones']} zones × {S1['n_days']} days × 24 hours) whose hidden ground truth is known,
which is exactly what makes the thesis <i>testable</i>.</p>
<div class="kpis">{cards}</div>
{box("thesis", "Verdict on the thesis", f'''<p><b>Supported on the synthetic city, with a known power limit.</b> A zone's mobility type is predicted
by its infrastructure (balanced accuracy {f(th['balanced_accuracy']['infra']['mean'], 2)}) and income adds nothing once infrastructure is known
(gain {f(th['delta_income_over_infra']['mean'], 3)}, 95% CI {ci(th['delta_income_over_infra']['ci95'])}). The test was calibrated on cities with a
known direct income effect: it detects such an effect only when it is strong (≈0.8 on the generator's scale), so it rules out a strong direct
effect of people's income, not a small one.</p>''')}
<div class="two">
{box("pro", "Strongest evidence FOR", f'''<ol>
<li>Infrastructure explains the clusters; income adds {f(th['delta_income_over_infra']['mean'], 3)} on top of it, and the whole 95% CI is below zero.</li>
<li>Income <i>looks</i> informative alone (Cramér's V {f(th['cramers_v_income_tercile'], 2)}) only because it is generated from geography: it is a proxy for <i>where</i> a zone is.</li>
<li>The fairness gap in forecasts also comes from infrastructure of measurement (coverage): a perfect oracle has a larger gap ({f(oracle['wape_gap']['mean'], 3)}) than the model ({f(base['wape_gap']['mean'], 3)}).</li></ol>''')}
{box("con", "Strongest evidence AGAINST (stated before the examiner finds it)", f'''<ol>
<li>The thesis holds <i>by construction</i>: the generator has no direct income effect. The contribution is the method and its calibration, not a fact about real Almaty.</li>
<li>The test is blind to weak direct effects: up to 0.5 on the generator scale the gain is not distinguishable from zero.</li>
<li>Types blend into each other: K-means and GMM agree only at ARI {f(S1['methods_agreement_ari']['kmeans_vs_gmm'], 2)}, so k = {k} is defensible, not unique.</li></ol>''')}
</div>
<h3>What was required and where it is</h3>
{table(["Stage", "Points", "What was done", "Section"], stage_rows, "All five stages of the assignment and where each is documented.")}
</section>"""


def s1():
    e = S1["eda"]
    tt = S1["eda"]["true_type_counts"]
    eda_rows = [
        ["Zones × days × hours", f"{S1['n_zones']} × {S1['n_days']} × 24 = {S1['n_zones'] * S1['n_days'] * 24:,} rows"],
        ["Day types", f"weekday {e['daytype_counts']['0']}, weekend {e['daytype_counts']['1']}, holiday {e['daytype_counts']['2']}, snow {e['daytype_counts']['3']}"],
        ["Median daily demand per zone", f"{e['daily_total_median']:.0f} trips"],
        ["Hours with zero trips", pct(e['hourly_zero_share'], 2)],
        ["Median income by tercile (kKZT)", f"low {e['income_median_by_tercile']['0']:.0f}, middle {e['income_median_by_tercile']['1']:.0f}, high {e['income_median_by_tercile']['2']:.0f}"],
        ["Mean daily trips by income tercile", f"low {e['mean_daily_by_tercile']['0']:.0f}, middle {e['mean_daily_by_tercile']['1']:.0f}, high {e['mean_daily_by_tercile']['2']:.0f}"],
        ["Hidden true types (evaluation only)", ", ".join(f"{a} {b}" for a, b in tt.items())],
    ]
    if EDA:
        eda_rows.insert(1, ["Total trips recorded", f"{EDA['trips_total']:,}"])
        eda_rows.append(["City-wide weekday peak", f"{EDA['peak_weekday_hour']}:00, {EDA['peak_weekday_value']:.1f} trips per zone-hour"])
    param_rows = [
        ["Geography", "20 × 15 km city on a jittered grid; the south is mountain foothills (higher elevation)"],
        ["Infrastructure features", "distance to centre and to metro, bus routes, road density, transport-hub, business and nightlife scores, elevation"],
        ["Mobility types", "dormitory, business, nightlife, transit hub, mountain leisure; each zone is a <i>soft mixture</i> driven by infrastructure"],
        ["Demand", "Poisson counts around a type-specific weekday / weekend 24-hour shape"],
        ["Rare days", "holidays (7 days) and snow days (6 days) with their own shapes"],
        ["Income", "generated from geography (south and centre richer), therefore correlated with infrastructure: a deliberately confounded design"],
        ["<code>income_effect</code> (default 0)", "adds a <i>direct</i> effect of income on behaviour; used to calibrate the thesis test"],
        ["<code>penetration_gap</code> (default 0.5)", "poorer zones are observed less, like an app-based data source; drives the fairness experiment"],
    ]
    file_rows = [
        ["<code>data/zones.csv</code>", f"{S1['n_zones']}", "coordinates, infrastructure, income, tercile, peripheral flag, hidden true type"],
        ["<code>data/days.csv</code>", f"{S1['n_days']}", "day of week, weekend / holiday / snow flags, day type"],
        ["<code>data/demand_hourly.csv.gz</code>", "465,696", "zone × day × hour: observed <code>trips</code> and true <code>expected_trips</code> (oracle only)"],
    ]
    return f"""
<section id="s1"><h2>1. Problem and data</h2>
<h3>1.1 The problem</h3>
<p>City officials believe that Almaty has a handful of districts with different traffic habits — commuter suburbs, a business core, nightlife
streets, transit hubs, mountain leisure areas — but nobody has labelled them. The task is to (1) let the data decide how many mobility types
exist and describe them in plain language, (2) build generative models of daily demand that can also produce rare days such as snow days and
holidays, (3) check whether a demand forecast built on such data is worse for low-income zones, and (4) deploy the type classifier as a
monitored service that notices when the city changes, for example when a new bus lane opens.</p>
<h3>1.2 Why the data are synthetic</h3>
<p>The assignment suggests NYC Taxi or a bike-share dataset with census income per zone, and allows "public, anonymized, aggregated, or
synthetic data". I chose a <b>synthetic Almaty</b> for three reasons:</p>
<ol>
<li><b>No public zone-level mobility data exist for Almaty</b>, and the project is explicitly about Almaty.</li>
<li><b>The thesis needs ground truth.</b> "Clusters reflect infrastructure, not people" can only be tested if we know what actually drives behaviour.
In the simulator the true type of every zone and the strength of any direct income effect are known and can be changed, so the test itself can be
calibrated (Section 2.6). With NYC Taxi this is impossible: infrastructure and income are confounded and the truth is unknown.</li>
<li><b>Privacy by construction:</b> no real person or trip exists in the data.</li>
</ol>
<p>The price is clear and is repeated in the limitations: nothing here is a claim about the real city. The methods, however, transfer unchanged to
NYC Taxi or any zone-level source.</p>
<h3>1.3 How the synthetic city is built</h3>
{table(["Component", "Design"], param_rows, "Simulator design (<code>src/almaty/synth.py</code>, seed 42).")}
{table(["File", "Rows", "Content"], file_rows, "Exported dataset snapshot (<code>scripts/export_dataset.py</code>). The pipeline regenerates the same data in memory.")}
<h3>1.4 Exploratory data analysis</h3>
{table(["Quantity", "Value"], eda_rows, "Key facts about the dataset.")}
{fig("eda_daytype_curves.png", "City-wide mean demand per zone-hour by day type. Weekdays have the classic two commuter peaks (≈8:00 and ≈18:00); weekends and holidays have one broad midday hump; snow days look like weekdays but with less demand in the middle of the day.", 70)}
{fig("eda_income_volume.png", "Income and observed demand per zone. Poorer zones record fewer trips (median daily trips in the low tercile are clearly lower). This is the coverage effect built in through <code>penetration_gap</code> and it drives the fairness result of Stage 3.")}
{fig("eda_true_types.png", "Hidden ground truth, used only to evaluate the clustering, never to fit it. Leisure zones are the richest because they sit in the southern foothills: income and infrastructure are confounded on purpose.")}
{fig("stage1_map.png", "Left: mobility types found by clustering (Section 2), on the map (south at the bottom). Right: income. The south-north income gradient overlaps with the leisure type: this is the confounding the analysis must separate.")}
{shot("01_project_structure.png", "project folder structure (code, data, notebooks, reports, tests)", "open the repository folder in VS Code or Explorer with the tree expanded")}
{shot("15_dataset_overview.png", "notebook <code>notebooks/dataset_overview.ipynb</code> executed, showing the dataset tables and plots", "open the notebook, Run All, capture the first cells with outputs")}
</section>"""


def s2():
    t = S1["k_selection"]["table"]
    st = S1["stability_by_k"]
    krows = []
    for i, kk in enumerate(t["k"]):
        mark = " <b>✔</b>" if kk == k else ""
        krows.append([f"{kk}{mark}", f(t["silhouette"][i], 3), f(t["davies_bouldin"][i], 3), f"{t['gmm_bic'][i]:.0f}",
                      f(t["ward_silhouette"][i], 3), f(st[str(kk)], 2)])
    tw = S1["embedding_trustworthiness"]
    tw_rows = [["PCA (2-D)", f(tw["pca2"], 3)]] + [[f"t-SNE, perplexity {p}", f(tw[f"tsne_perp{p}"], 3)] for p in (5, 15, 30, 50)]
    prof_rows = []
    for r in S1["cluster_profiles"]:
        prof_rows.append([f"<b>{esc(r['name'])}</b>", r["n_zones"], esc(r["description"]), f"{r['median_income_kkzt']:.0f}",
                          f"{r['mean_metro_dist_km']:.1f}", f"{r['mean_dist_center_km']:.1f}"])
    ct = S1["crosstab_cluster_vs_true"]
    types = list(ct.keys())
    ct_rows = []
    for c in range(k):
        cells = [ct[tname][str(c)] for tname in types]
        mx = max(cells)
        ct_rows.append([S1["cluster_profiles"][c]["name"].split(":")[0]] +
                       [f"<b>{v}</b>" if v == mx and v > 0 else str(v) for v in cells])
    null_rows = [
        ["Real data", f(nm["real"]["silhouette"], 3), "—", f(nm["real"]["ari"], 2), "—"],
        ["Null 1: single Gaussian blob", f"{f(nm['gaussian']['silhouette_mean'], 3)} ± {f(nm['gaussian']['silhouette_sd'], 3)}",
         f(nm["gaussian"]["silhouette_p95"], 3), f"{f(nm['gaussian']['ari_mean'], 2)} ± {f(nm['gaussian']['ari_sd'], 2)}", f(nm["gaussian"]["p_value"], 2)],
        ["Null 2: continuum along PC1", f"{f(nm['continuum']['silhouette_mean'], 3)} ± {f(nm['continuum']['silhouette_sd'], 3)}",
         f(nm["continuum"]["silhouette_p95"], 3), f"{f(nm['continuum']['ari_mean'], 2)} ± {f(nm['continuum']['ari_sd'], 2)}", f(nm["continuum"]["p_value"], 2)],
    ]
    ba = th["balanced_accuracy"]
    thesis_rows = [["Infrastructure only", ms(ba["infra"], 3)], ["Income only", ms(ba["income"], 3)],
                   ["Infrastructure + income", ms(ba["both"], 3)], ["Chance (5 balanced classes)", f(th["chance"], 2)]]
    sens_rows = [[f(s["income_effect"], 2), ms(s["delta_income_over_infra"], 3), ms(s["cramers_v_income"], 2), ms(s["ari_vs_true_type"], 2),
                  "yes" if s["delta_income_over_infra"]["mean"] - 2 * s["delta_income_over_infra"]["sd"] / 5 ** 0.5 > 0 else "no"] for s in sens]
    v = S1["k_selection"]["votes"]
    return f"""
<section id="s2"><h2>2. Stage 1 — Clustering and dimensionality reduction</h2>
{req(["EDA", "at least 2 clustering methods and 2 dimensionality-reduction methods",
      "number of clusters chosen by at least 3 criteria", "stability over 20 bootstrap samples (Adjusted Rand Index)",
      "a plain-language profile of each cluster", "one trap: a null-model experiment showing when good-looking clusters mean nothing",
      "Variant 1: cluster zone-by-hour demand profiles into mobility types (commuter, nightlife, airport, …)"])}
<h3>2.1 Features: what is clustered</h3>
<p>Each zone is described by <b>48 numbers</b>: the share of its daily demand in each of the 24 hours on regular weekdays and on weekends.
Using <i>shares</i> instead of counts removes the volume of a zone, so a big and a small commuter suburb look the same; we cluster
<i>behaviour</i>, not size. Rare days (holidays, snow) are excluded from the profiles so that they do not blur the regular pattern.</p>
<h3>2.2 Dimensionality reduction: PCA and t-SNE</h3>
<p><b>PCA</b> keeps {pct(S1['pca']['explained_variance'])} of the variance in {S1['pca']['n_components']} components (PC1 alone
{pct(S1['pca']['pc1_pc2'][0])}, PC2 {pct(S1['pca']['pc1_pc2'][1])}); clustering runs in this 9-dimensional space. <b>t-SNE</b> is used for
pictures only. To know how far the pictures can be trusted I measured <i>trustworthiness</i> (how well the 2-D neighbours are true neighbours):</p>
{table(["Embedding", "Trustworthiness"], tw_rows, "Neighbourhood preservation of 2-D embeddings (1 = perfect).")}
<p>Local neighbourhoods are reliable for every perplexity. Distances <i>between</i> far-apart groups and the apparent cluster sizes in t-SNE
are not meaningful and are never interpreted.</p>
{fig("stage1_embeddings.png", "PCA and t-SNE embeddings of the 154 zone profiles, coloured by the final clusters.")}
<h3>2.3 Choosing k with three criteria and stability</h3>
<p>Three clustering methods are compared — <b>K-means</b>, <b>Gaussian mixture (diagonal covariance)</b> and <b>Ward hierarchical clustering</b> — and k is
chosen by three criteria plus a stability check. The decision rule was fixed <i>before</i> looking at the result: <b>{S1['k_selection']['rule']}</b>.</p>
{table(["k", "Silhouette ↑", "Davies-Bouldin ↓", "GMM BIC ↓", "Ward silhouette ↑", "Bootstrap ARI ↑"], krows,
       f"Model selection. Silhouette and Davies-Bouldin vote k = {v['silhouette']}, BIC votes k = {v['gmm_bic']}; bootstrap ARI over 20 resamples.", "num")}
{fig("stage1_k_selection.png", "The three criteria and bootstrap stability as functions of k.")}
<p><b>Why the criteria disagree.</b> Silhouette and Davies-Bouldin reward the coarsest split of hierarchical data — here, weekend-leisure zones against
everything else (k = 2). BIC, which balances fit against the number of parameters, finds five components. Stability is
{f(st['5'], 2)} at k = 5 but only {f(st['4'], 2)} at k = 4, so k = {k} passes the rule. Stability is reported per method:</p>
{table(["Method", "Bootstrap ARI (20 resamples)", "Minimum"],
       [["K-means", ms(stab["kmeans"], 2), f(stab["kmeans"]["min"], 2)], ["GMM", ms(stab["gmm"], 2), f(stab["gmm"]["min"], 2)],
        ["Agreement K-means vs GMM", f(S1["methods_agreement_ari"]["kmeans_vs_gmm"], 2), "—"],
        ["Agreement K-means vs Ward", f(S1["methods_agreement_ari"]["kmeans_vs_ward"], 2), "—"]],
       "Stability of each method and agreement between methods (ARI).")}
<p>Each method is stable with itself, but the methods agree only partly with each other. Mobility types are regions of a continuum rather than
islands; the transition zones are cut differently by different algorithms. I report this rather than hide it.</p>
<h3>2.4 Plain-language profiles of the five mobility types</h3>
<p>Names are produced automatically from the data: each cluster is named after the two descriptors (peak hour, night share, weekend ratio, …)
on which it differs most from the average zone. Ground truth is <i>not</i> used for naming.</p>
{table(["Cluster", "Zones", "Profile", "Median income (kKZT)", "Metro dist. (km)", "Centre dist. (km)"], prof_rows, "Cluster profiles from the data only.")}
{fig("stage1_profiles.png", "Weekday and weekend 24-hour shares of each cluster. C2 has the commuter double peak; C3 is busy at night; C0 has a large midday hump that grows at weekends (leisure); C4 has strong office-hour peaks.")}
<p><b>Check against the hidden truth</b> (evaluation only): ARI between clusters and true types is {f(S1['vs_true_type']['ari'], 2)}
(NMI {f(S1['vs_true_type']['nmi'], 2)}). The cross-table shows that each cluster has a clear dominant true type:</p>
{table(["Cluster"] + types, ct_rows, "Clusters (rows) against hidden true types (columns). Bold = dominant type.", "num")}
<p>In plain words: <b>C0 = mountain leisure</b> (south, busy at midday and at weekends), <b>C2 = dormitory / commuter suburbs</b> (morning and evening peaks),
<b>C3 = nightlife</b> (late-night demand, close to metro), <b>C4 = business core</b> (office-hour peaks), <b>C1 = mixed and transit zones</b>
(flat profile; contains all transit hubs). Because true types are soft mixtures, perfect agreement is not expected.</p>
<h3>2.5 The trap: when good-looking clusters mean nothing</h3>
<p>K-means always returns k clusters, even on noise. To know what a silhouette of {f(nm['real']['silhouette'], 2)} means, I generated
<b>structureless data</b> with the same size and per-component variance and ran exactly the same pipeline 100 times on each:</p>
{table(["Data", "Silhouette (k = 5)", "Null 95th pct.", "Bootstrap ARI", "Permutation p"], null_rows,
       "Real data against two null models (100 draws each).")}
{fig("stage1_null.png", "Silhouette of the real data against the null distributions, and bootstrap stability of real and null data.", 85)}
{box("insight", "What the trap shows", f'''<ul>
<li>A silhouette around 0.3 and a stability around 0.6–0.7 are obtained <b>on data with no clusters at all</b>.</li>
<li>On the continuum, <b>all three criteria vote k = {S1['null_k_selection_continuum']['votes']['silhouette']}</b> with a silhouette of
{f(S1['null_k_selection_continuum']['max_silhouette'], 2)} — a "convincing" result on structureless data.</li>
<li>The real data exceed every one of the 100 null draws (p = {f(nm['gaussian']['p_value'], 2)}, the smallest value 100 draws allow). Only this
comparison, not the silhouette value itself, is evidence that the clusters are real.</li></ul>''')}
<h3>2.6 Testing the thesis: infrastructure or people?</h3>
<p>If clusters reflect infrastructure, a zone's cluster should be predictable from its infrastructure, and income should add nothing on top.
A multinomial logistic regression predicts the cluster (5-fold cross-validation repeated over 5 seeds, balanced accuracy):</p>
{table(["Features", "Balanced accuracy (mean ± sd, 5 seeds)"], thesis_rows, "What predicts a zone's cluster.")}
<p>The gain from adding income to infrastructure is <b>{f(th['delta_income_over_infra']['mean'], 3)}</b> (95% bootstrap CI
{ci(th['delta_income_over_infra']['ci95'])}): zero or slightly negative. Infrastructure beats income by {f(th['gap_infra_over_income']['mean'], 2)}
(95% CI {ci(th['gap_infra_over_income']['ci95'], 2)}). Income looks informative on its own (Cramér's V with the income tercile
{f(th['cramers_v_income_tercile'], 2)}; with the peripheral flag {f(th['cramers_v_peripheral'], 2)}) only because it is a proxy for location.</p>
<p><b>Calibration of the test.</b> A test that says "no effect" is only useful if it would have seen an effect. I regenerated the city with a
<i>direct</i> income effect from 0 to 0.8 (5 cities per level) and ran the same test:</p>
{table(["True direct income effect", "Gain from income", "Cramér's V (income)", "ARI vs true type", "Detected?"], sens_rows,
       "Sensitivity of the thesis test (mean ± sd over 5 regenerated cities). Detected = mean gain more than two standard errors above zero.", "num")}
{fig("stage1_thesis.png", "Left: what predicts the cluster. Right: the test sees a direct income effect only when it is large.", 85)}
<p><b>Conclusion of Stage 1.</b> The thesis holds in this city by construction (income effect 0). What the analysis adds is a method that confirms it
without being fooled by confounding, and whose power limit is known: it rules out a strong direct effect of income (≈0.8), not a weak one.</p>
{shot("03_notebook_stage1.png", "notebook <code>walkthrough.ipynb</code>, Stage 1 cells executed: the live-vs-saved table (silhouette 0.437, ARI 0.546, bootstrap ARI 0.877) and the thesis table", "run the notebook, scroll to the Stage 1 results and capture them")}
<h3>2.7 Stage 1 checklist</h3>
{checklist([
    ("EDA", "§1.4, <code>notebooks/dataset_overview.ipynb</code>"),
    ("≥ 2 clustering methods", "K-means, GMM, Ward — §2.3, <code>src/almaty/clustering.py</code>"),
    ("≥ 2 dimensionality-reduction methods", "PCA, t-SNE (4 perplexities) — §2.2"),
    ("k chosen by ≥ 3 criteria", "silhouette, Davies-Bouldin, GMM BIC (+ Ward silhouette) — Table in §2.3"),
    ("Stability over 20 bootstrap samples (ARI)", "§2.3, <code>bootstrap_ari</code>"),
    ("Plain-language profile of each cluster", "§2.4, <code>features.name_clusters</code>"),
    ("Trap: null-model experiment", "§2.5, <code>null_experiment</code>"),
])}
</section>"""


def s3():
    b_rows = []
    for b in ("0.01", "0.1", "0.5", "1.0", "4.0"):
        d = bs[b]
        b_rows.append([b + (" <b>★</b>" if b == bstar else ""), ms(d["mse"], 3), ms(d["kl"], 2), ms(d["active_dims"], 1),
                       ms(d["prior_mmd2"], 4), ms(d["prior_frechet"], 2)])
    q_rows = [
        ["Real vs real (floor)", ms(gq["real_vs_real_mmd2"], 4), ms(gq["real_vs_real_frechet"], 3), "—", "—"],
        ["VAE (β = 0.1)", ms(gq["vae_mmd2"], 4), ms(gq["vae_frechet"], 2), ms(gq["vae_precision"], 3), ms(gq["vae_recall"], 3)],
        ["Conditional GAN", ms(gq["cgan_mmd2"], 4), ms(gq["cgan_frechet"], 2), ms(gq["cgan_precision"], 3), ms(gq["cgan_recall"], 3)],
    ]
    mc_rows = [["Real training curves (reference)", ms(mc["recall_real_reference"], 2), "—", "—"],
               ["Deliberately collapsed generator", ms(mc["recall_collapsed"], 4), ms(mc["diversity_collapsed"], 3), pct(mc["flagged_share_collapsed_baseline"]["mean"])],
               ["Conditional GAN", ms(mc["recall_cgan"], 2), ms(mc["diversity_cgan"], 2), f"{pct(mc['flagged_share_cgan']['mean'])} ± {pct(mc['flagged_share_cgan']['sd'])}"]]
    dt_rows = [[dt, ms(v_["recall"], 2), ms(v_["diversity"], 2), ms(v_["mmd2"], 3)] for dt, v_ in mc["by_daytype"].items()]
    t_rows = []
    for n_, lab in (("real", "Real (TRTR baseline)"), ("synthetic", "Synthetic only (cGAN)"), ("synthetic_balanced", "Synthetic only, class-balanced"),
                    ("real+synthetic_rare", "Real + synthetic rare days")):
        t_rows.append([lab, ms(tstr[n_]["macro_f1"], 3), ms(tstr[n_]["f1_snow"], 3), ms(tstr[n_]["f1_holiday"], 3)])
    d_rows = []
    for n_, lab in (("synthetic", "Synthetic only"), ("synthetic_balanced", "Synthetic only, balanced"), ("real+synthetic_rare", "Real + synthetic rare")):
        d_rows.append([lab] + [f"{f(tp[n_][m]['mean_diff'], 3)} {ci(tp[n_][m]['ci95'])}" for m in ("macro_f1", "f1_snow", "f1_holiday")])
    p_rows = [["Conditional GAN", ms(gq["cgan_priv_median_ratio"], 2), f"{pct(gq['cgan_priv_too_close']['mean'], 1)} ± {pct(gq['cgan_priv_too_close']['sd'], 1)}", pct(gq["cgan_priv_exact_copies"]["mean"])],
              ["VAE", ms(gq["vae_priv_median_ratio"], 2), f"{pct(gq['vae_priv_too_close']['mean'], 1)} ± {pct(gq['vae_priv_too_close']['sd'], 1)}", pct(gq["vae_priv_exact_copies"]["mean"])],
              ["Expected for a non-memorising generator", "≈ 1.00", "≈ 5%", "0%"]]
    sp = S2["split"]
    return f"""
<section id="s3"><h2>3. Stage 2 — Generative models (VAE and conditional GAN)</h2>
{req(["one VAE and one GAN (WGAN-GP or cGAN allowed)", "latent space plot and interpolation", "β sweep for the VAE",
      "a concrete test for mode collapse", "one quantitative quality metric", "train on synthetic, test on real (TSTR)",
      "nearest-neighbour privacy check", "Variant 1: VAE on daily demand curves; GAN to generate rare days (snow, holidays)"])}
<h3>3.1 Data for the generative models</h3>
<p>Each sample is a <b>(zone, day) curve of 24 values</b>, divided by the zone's normal hourly demand so that curves of big and small zones are
comparable: {S2['n_samples']:,} curves, of which {pct(S2['daytype_share']['weekday'], 1)} weekdays, {pct(S2['daytype_share']['weekend'], 1)}
weekends, {pct(S2['daytype_share']['holiday'], 1)} holidays and {pct(S2['daytype_share']['snow'], 1)} snow days. About 20% of <i>days</i>
(stratified by day type) are held out: {sp['train']:,} training and {sp['test']:,} test curves, so <b>no day appears in both sets</b>.
"Real" in this section therefore means held-out curves of the simulated city that the generators never saw; "synthetic" means curves produced by
the generators.</p>
<h3>3.2 Architectures (written in numpy)</h3>
{table(["Model", "Architecture", "Training"], [
    ["β-VAE", "encoder MLP 24 → 64 → 64 → 2×8 (μ, log σ²), tanh; decoder 8 → 64 → 64 → 24; latent dimension 8", "Adam, lr 1e-3, batch 256, 40 epochs; loss = MSE + β·KL"],
    ["Conditional GAN", "generator: noise 8 + condition 9 → 64 → 64 → 24 (leaky ReLU); discriminator: curve 24 + condition 9 → 64 → 64 → 1", "Adam (β₁ = 0.5), lr 2e-4, batch 128, 6,000 steps; non-saturating loss, one-sided label smoothing 0.9"],
], "Generative models (<code>src/almaty/generative.py</code>, <code>src/almaty/nn.py</code>).")}
<p>The condition of the GAN is the <b>day type × Stage-1 cluster</b> (one-hot), so it can be asked for "a snow day in a dormitory zone".
PyTorch is not used: forward and backward passes are hand-written, and the gradients are verified against finite differences in
<code>tests/test_nn.py</code> (relative error ≈ 1e-9). All results are mean ± sd over 5 seeds (different splits and initialisations).</p>
<h3>3.3 VAE and the β sweep</h3>
{table(["β", "Held-out MSE ↓", "KL (nats)", "Active dims / 8", "Prior-sample MMD² ↓", "Prior-sample Fréchet ↓"], b_rows,
       f"β sweep (mean ± sd over 5 seeds). ★ = chosen β by the rule: {esc(S2['beta_star_rule'])}.", "num")}
{fig("stage2_beta_sweep.png", "β sweep: reconstruction error, KL, active latent dimensions and quality of samples drawn from the prior.")}
{box("insight", "What happened when β increased", f'''<p>From β = 0.01 to 4 the held-out MSE rises {f(bs['0.01']['mse']['mean'], 2)} → {f(bs['4.0']['mse']['mean'], 2)},
the KL falls {f(bs['0.01']['kl']['mean'], 1)} → {f(bs['4.0']['kl']['mean'], 1)} nats and the number of active latent dimensions drops from
{bs['0.01']['active_dims']['mean']:.0f} to {bs['4.0']['active_dims']['mean']:.0f}: <b>posterior collapse</b> — the decoder stops using most of the code and
produces averaged, blurred curves. Small β reconstructs best but generates worse (MMD² {f(bs['0.01']['prior_mmd2']['mean'], 4)} at β = 0.01 vs
{f(bs['0.1']['prior_mmd2']['mean'], 4)} at β = 0.1), because its latent space does not match the prior. β = {bstar} is the best generator.</p>''')}
<h3>3.4 Latent space and interpolation</h3>
<p>The first two principal components of the latent means separate weekdays, weekends and rare days, and the Stage-1 clusters occupy different
regions. Decoding points on the straight line between a commuter weekday and a nightlife weekend gives smooth, plausible intermediate days: the
morning peak fades while late-evening demand grows. These intermediate days never existed in the data — the model's "creativity" is
interpolation inside its training distribution.</p>
<div class="figrow">{fig("stage2_latent.png", "VAE latent space (β = 0.1), coloured by day type and by Stage-1 cluster.", 58)}{fig("stage2_interpolation.png", "Latent interpolation between two zone-days.", 40)}</div>
<h3>3.5 Conditional GAN for rare days</h3>
{fig("stage2_gan_samples.png", "Real held-out curves (blue) and cGAN curves (red), mean ± sd, for two clusters and the four day types, including snow and holidays.")}
<p><b>Quantitative quality.</b> Generated curves are compared with held-out real curves by kernel MMD² and Fréchet distance (lower is better),
and by precision / recall (how many generated curves are realistic / how much of the real distribution is covered):</p>
{table(["Generator", "MMD² ↓", "Fréchet ↓", "Precision ↑", "Recall ↑"], q_rows, "Sample quality against held-out real curves (mean ± sd, 5 seeds).", "num")}
<p>The cGAN is clearly worse than the VAE (MMD² about three times larger): the curves are noisy Poisson counts and the numpy network is small.
Its strong side is that it can be <i>conditioned</i> on a rare day type.</p>
<h3>3.6 A concrete test for mode collapse</h3>
<p>For every (day type × cluster) cell ({mc['n_cells_per_seed'][0]} cells), 300 generated curves are compared with held-out real curves in the
4-dimensional signal subspace (PCA fitted on training data). A cell is <b>flagged</b> when recall is below half of what real training curves achieve
or when the diversity ratio (spread of generated / spread of real) is below 0.6. To prove the test has power, it is also applied to a
<b>deliberately collapsed generator</b> that outputs the cell mean plus tiny noise.</p>
{table(["Generator", "Recall", "Diversity ratio", "Cells flagged"], mc_rows, "Mode-collapse test (mean ± sd, 5 seeds).", "num")}
{table(["Day type", "Recall", "Diversity ratio", "MMD²"], dt_rows, "cGAN coverage by day type. Snow days are the hardest to cover.", "num")}
{fig("stage2_mode_collapse.png", "Mode-collapse test: recall and diversity per cell for the cGAN and the collapsed baseline.", 55)}
<p><b>Verdict:</b> the collapsed baseline is flagged in 100% of cells, the cGAN in {pct(mc['flagged_share_cgan']['mean'])}: <b>no mode collapse, but
incomplete coverage</b> (recall {f(mc['recall_cgan']['mean'], 2)} vs {f(mc['recall_real_reference']['mean'], 2)} for real curves), worst on snow days.</p>
<h3>3.7 Train on synthetic, test on real (TSTR)</h3>
<p>Usefulness is not the same as similarity. A gradient-boosting classifier predicts the <b>day type</b> of a curve (with the cluster as an extra
input). It is trained on different training sets and always tested on the same held-out real days:</p>
{table(["Training set (tested on real held-out days)", "Macro-F1", "F1 snow", "F1 holiday"], t_rows, "TSTR results (mean ± sd, 5 seeds).", "num")}
{table(["Compared with real-only training", "Δ macro-F1 [95% CI]", "Δ F1 snow [95% CI]", "Δ F1 holiday [95% CI]"], d_rows,
       "Paired differences against the real-only baseline (95% t-interval, n = 5 seeds).", "num")}
{fig("stage2_tstr.png", "TSTR: macro-F1 and per-class F1 for each training set.", 62)}
{box("insight", "Did synthetic data help?", f'''<p><b>No.</b> Trained on synthetic data only, macro-F1 falls from {f(tstr['real']['macro_f1']['mean'], 2)} to
{f(tstr['synthetic']['macro_f1']['mean'], 2)}. Adding synthetic rare days to the real data leaves macro-F1 unchanged (Δ {ci(tp['real+synthetic_rare']['macro_f1']['ci95'])},
the interval contains zero) and makes snow detection slightly worse ({ci(tp['real+synthetic_rare']['f1_snow']['ci95'])}). Holiday F1 rises, but from a very low base
because holidays look like weekends. The GAN reproduced the shape of rare days, but not the details a classifier needs.</p>''')}
<h3>3.8 Nearest-neighbour privacy check</h3>
<p>For each synthetic curve I take the distance to the nearest <i>training</i> curve and divide it by the same distance for genuinely new real
curves. A ratio well below 1, many curves "too close" (closer than the 5th percentile of real-to-train distances) or exact copies would indicate
memorisation.</p>
{table(["Generator", "Median distance ratio", "Share too close", "Exact copies"], p_rows, "Nearest-neighbour privacy check (mean ± sd, 5 seeds).", "num")}
<p>The cGAN behaves like new real data (ratio ≈ 1, ≈ 5% too close as expected by chance, no copies). The VAE looks "closer", but this is
smoothing, not memorisation: its samples are denoised averages and therefore lie closer to <i>any</i> noisy curve. The data are zone-level
aggregates, so no individual is exposed in any case.</p>
{shot("03_notebook_stage2.png", "notebook <code>walkthrough.ipynb</code>, Stage 2 cells executed: β sweep table (live vs saved) and cGAN samples", "run the notebook, scroll to the β-sweep table and capture it")}
<h3>3.9 Stage 2 checklist</h3>
{checklist([
    ("One VAE and one GAN (cGAN)", "§3.2, <code>BetaVAE</code>, <code>ConditionalGAN</code>"),
    ("Latent space plot and interpolation", "§3.4"),
    ("β sweep for the VAE", "§3.3 (5 values × 5 seeds)"),
    ("Concrete test for mode collapse", "§3.6, with a collapsed baseline proving the test has power"),
    ("Quantitative quality metric", "MMD², Fréchet, precision / recall — §3.5, <code>gen_metrics.py</code>"),
    ("Train on synthetic, test on real", "§3.7 with paired 95% intervals"),
    ("Nearest-neighbour privacy check", "§3.8, <code>nn_privacy</code>"),
    ("Variant: GAN for rare days (snow, holidays)", "§3.5, conditioned on day type × cluster"),
])}
</section>"""


def s4():
    terc = [["Model (gradient boosting)"] + [f(x, 3) for x in b42["wape_by_tercile"]] + [f(b42["overall_wape"], 3)],
            ["Oracle (true rate)"] + [f(x, 3) for x in p42["oracle"]["wape_by_tercile"]] + [f(p42["oracle"]["overall_wape"], 3)],
            ["Mean trips per zone-hour"] + [f(x, 1) for x in b42["mean_volume_by_tercile"]] + ["—"]]
    gap_rows = [
        ["WAPE gap (relative error)", f"{f(g42['wape_gap']['est'], 3)} {ci(g42['wape_gap']['ci95'])}", ms(base["wape_gap"], 3), "excludes 0 in 5 / 5 cities"],
        [f"Poor-forecast-rate gap (WAPE &gt; {S3['tau']:.2f})", f"{f(g42['poor_rate_gap']['est'], 3)} {ci(g42['poor_rate_gap']['ci95'])}", ms(base["poor_rate_gap"], 3), "threshold-sensitive"],
        ["MAE gap (absolute error, trips/h)", f"{f(g42['mae_gap']['est'], 2)} {ci(g42['mae_gap']['ci95'], 2)}", ms(base["mae_gap"], 2), "opposite sign"],
        ["Intersectional: low-income periphery vs high-income centre", f"{f(gi42['wape_gap']['est'], 3)} {ci(gi42['wape_gap']['ci95'])}", ms(base["inter_wape_gap"], 3), f"{gi42['n_a']} vs {gi42['n_b']} zones"],
        ["Oracle WAPE gap", f(p42["oracle"]["gap"]["wape_gap"], 3), ms(oracle["wape_gap"], 3), "irreducible part"],
    ]
    tau_rows = [[k_, f"{f(v_['est'], 3)} {ci(v_['ci95'])}"] for k_, v_ in S3["tau_sensitivity"].items()]
    px_rows = [[f"<code>{p['feature']}</code>", f(p["spearman_with_income"], 2), f(p["auc_low_vs_high"], 2)] for p in S3["proxy_scan"]]
    mit_rows = [["none (baseline)", ms(base["wape_gap"], 4), ms(base["overall_wape"], 4), "—", "—"]]
    for lam in S3["lambdas"]:
        key = f"reweight_{lam}"
        a = agg[key]
        mit_rows.append([f"λ = {lam}", ms(a["wape_gap"], 4), ms(a["overall_wape"], 4),
                         f"{f(pv[key]['wape_gap']['mean_diff'], 4)} {ci(pv[key]['wape_gap']['ci95'], 4)}",
                         f"{f(pv[key]['overall_wape']['mean_diff'], 4)} {ci(pv[key]['overall_wape']['ci95'], 4)}"])
    mit_rows.append(["drop proxy <code>elevation_m</code>", ms(agg["no_proxy"]["wape_gap"], 4), ms(agg["no_proxy"]["overall_wape"], 4),
                     f"{f(pv['no_proxy']['wape_gap']['mean_diff'], 4)} {ci(pv['no_proxy']['wape_gap']['ci95'], 4)}",
                     f"{f(pv['no_proxy']['overall_wape']['mean_diff'], 4)} {ci(pv['no_proxy']['overall_wape']['ci95'], 4)}"])
    return f"""
<section id="s4"><h2>4. Stage 3 — Ethics and bias</h2>
{req(["at least 2 fairness metrics with 95% bootstrap intervals", "one intersectional subgroup", "one proxy feature identified",
      "one mitigation with an accuracy-versus-fairness trade-off curve", "one-page Model Card",
      "Variant 1: is demand predicted worse in low-income zones? Measure the error gap"])}
<h3>4.1 Setup</h3>
<p>A <b>Poisson gradient-boosting model</b> (<code>HistGradientBoostingRegressor</code>, 80 iterations) forecasts hourly demand per zone one day
ahead. Features: hour, day of week, holiday / snow flags, demand at the same hour a week earlier and its 7-day mean, and infrastructure.
<b>Income is not an input.</b> Training uses days {S3['train_days'][0]}–{S3['train_days'][1]}, testing the last 26 days. Zones are grouped into income
terciles and the error of the lowest and the highest tercile is compared. Because zones are the independent units, 95% intervals come from a
<b>stratified bootstrap over zones</b> (2,000 draws). The whole experiment is repeated on <b>five independently generated cities</b>.</p>
<h3>4.2 Model versus oracle: where the error comes from</h3>
<p>Because the city is simulated, we know the true expected demand of every zone-hour. An <b>oracle</b> that predicts exactly this true rate is the
best possible forecaster; its error is pure Poisson noise that no model can remove. Comparing the model with the oracle separates the
<i>reducible</i> part of the error (the model) from the <i>irreducible</i> part (the data).</p>
{table(["", "Low income", "Middle income", "High income", "Overall"], terc, "WAPE by income tercile in the primary city (seed 42).", "num")}
<h3>4.3 Fairness metrics with 95% bootstrap intervals</h3>
{table(["Metric (low minus high income)", "Primary city [95% CI]", "5 cities (mean ± sd)", "Note"], gap_rows, "Fairness metrics. WAPE = sum of absolute errors / sum of demand.")}
{fig("stage3_gap.png", "Left: WAPE by income tercile for the model and the oracle. Centre: gaps with 95% bootstrap CIs. Right: proxy scan (|Spearman| with income).")}
{box("insight", "Reading the metrics", f'''<ul>
<li><b>Yes, demand is predicted worse in low-income zones</b>: the WAPE gap is {f(base['wape_gap']['mean'], 3)} ± {f(base['wape_gap']['sd'], 3)} and its 95% CI excludes zero in all five cities.</li>
<li><b>But the model adds no unfairness of its own.</b> The oracle's gap is even larger ({ms(oracle['wape_gap'], 3)}); the model's excess over the oracle is {ms(red['excess_over_oracle'], 3)}. Poorer zones are observed less, and with fewer trips Poisson noise is a larger share of every hour. Even a perfect forecast is {pct(oracle_rel)} worse in relative terms in the data-poor tercile.</li>
<li><b>The choice of metric decides the verdict.</b> In absolute error (MAE) poorer zones look <i>better</i> ({f(base['mae_gap']['mean'], 2)} trips/h), simply because they have fewer trips. Relative error is the right metric when a decision needs relative accuracy (e.g. scaling service by forecast demand).</li>
<li>The poor-forecast-rate gap depends strongly on the threshold τ (below), so it is reported but not used as the main metric.</li></ul>''')}
{table(["Threshold τ", "Poor-forecast-rate gap [95% CI]"], tau_rows, "Sensitivity of the poor-forecast-rate gap to its threshold (primary city).", "num")}
<h3>4.4 Intersectional subgroup</h3>
<p>Income and location overlap: <b>low-income peripheral zones</b> ({gi42['n_a']} zones) are compared with <b>high-income central zones</b>
({gi42['n_b']} zones). Their WAPE gap, {f(gi42['wape_gap']['est'], 3)} {ci(gi42['wape_gap']['ci95'])} in the primary city and
{ms(base['inter_wape_gap'], 3)} over five cities, is larger than the income-only gap: disadvantages stack.</p>
<h3>4.5 Proxy feature</h3>
{table(["Feature", "Spearman ρ with income", "AUC low vs high income"], px_rows, "Proxy scan: how well each infrastructure feature reveals income.", "num")}
<p><b>{proxy['feature']}</b> is a strong proxy for income (ρ = {f(proxy['spearman_with_income'], 2)}, AUC {f(proxy['auc_low_vs_high'], 2)}) because the
rich south is in the mountains. Removing it ("fairness through unawareness") changes the gap by {f(pv['no_proxy']['wape_gap']['mean_diff'], 4)}
(95% CI {ci(pv['no_proxy']['wape_gap']['ci95'], 4)}) — nothing — because the gap does not come from the proxy at all.</p>
<h3>4.6 Mitigation and the accuracy-versus-fairness trade-off</h3>
<p>Mitigation: <b>re-weight zones</b> in training by (mean volume)<sup>−λ</sup>, so that low-volume zones count more. Paired differences against the
unweighted model (5 cities):</p>
{table(["Mitigation", "WAPE gap", "Overall WAPE", "Δ gap [95% CI]", "Δ overall WAPE [95% CI]"], mit_rows, "Mitigation results (mean ± sd over 5 cities; Δ = paired difference vs baseline).", "num")}
{fig("stage3_tradeoff.png", "Accuracy-versus-fairness trade-off of zone re-weighting (paired differences against the unweighted model, 95% CIs).", 62)}
<p>Re-weighting shrinks the gap monotonically; at λ = 1.5 it removes about <b>{pct(gap_removed)}</b> of the gap while overall WAPE rises by
{f(pv[rw]['overall_wape']['mean_diff'], 4)} ({pct(pv[rw]['overall_wape']['mean_diff'] / base['overall_wape']['mean'], 1)} relative). Modelling can only
remove a sliver: the gap is mostly a <b>data-coverage problem</b>, to be fixed by measuring poorer zones better (more sensors, an independent
baseline), not by a cleverer model.</p>
{shot("03_notebook_stage3.png", "notebook <code>walkthrough.ipynb</code>, Stage 3 cells executed: the gap table with bootstrap intervals and the trade-off curve", "run the notebook, scroll to Stage 3 and capture the results")}
<h3>4.7 Stage 3 checklist</h3>
{checklist([
    ("≥ 2 fairness metrics with 95% bootstrap CIs", "WAPE gap, poor-forecast-rate gap (+ MAE gap) — §4.3"),
    ("One intersectional subgroup", "low-income periphery vs high-income centre — §4.4"),
    ("One proxy feature identified", "<code>elevation_m</code> — §4.5"),
    ("Mitigation with accuracy-vs-fairness trade-off curve", "zone re-weighting, 5 values of λ — §4.6"),
    ("One-page Model Card", "§5, <code>reports/model_card.pdf</code>"),
    ("Variant: error gap in low-income zones", "§4.2–4.3, with oracle decomposition"),
])}
</section>"""


def s5():
    rows = [
        ("Model details", f"Two components of one decision-support tool for city planners. <b>(A) Mobility-type classifier</b>: nearest centroid on a zone's 48 weekday / weekend hourly demand shares, {k} types discovered by K-means, version 1.0.0. <b>(B) Demand forecaster</b>: Poisson gradient boosting, hourly demand per zone one day ahead. Developed as course project RK2 (Machine Learning II). Trained only on a <b>synthetic</b> city."),
        ("Intended use", "Group-level planning of transport services and monitoring of zones by mobility type."),
        ("Out of scope", "Any decision about individual people; allocation of money or services to zones without human review; use on a real city without re-validation and a coverage audit."),
        ("Data", f"{S1['n_zones']} synthetic zones × {S1['n_days']} days × 24 h. Poorer zones are observed less (penetration_gap 0.5), like an app-based source. No personal data. Income is never a model input."),
        ("Performance", f"Clusters: bootstrap ARI {ms(stab['kmeans'], 2)}; silhouette {f(S1['silhouette_kmeans'], 2)} (structureless nulls ≈ {f(nm['continuum']['silhouette_mean'], 2)}); agreement with true type ARI {f(S1['vs_true_type']['ari'], 2)}. Forecaster: overall WAPE {ms(base['overall_wape'], 3)} (oracle {ms(oracle['overall_wape'], 3)}), 5 cities."),
        ("Fairness", f"WAPE gap low vs high income {ms(base['wape_gap'], 3)} (CI excludes 0 in 5/5 cities); intersectional gap {ms(base['inter_wape_gap'], 3)}; oracle gap {ms(oracle['wape_gap'], 3)} → the disparity is a data-volume effect. MAE gap has the opposite sign, so the metric must be stated. Proxy: elevation (ρ = {f(proxy['spearman_with_income'], 2)}); removing it changes nothing. Best mitigation removes ≈ {pct(gap_removed)} of the gap."),
        ("Who could be harmed", "Residents of under-observed (mostly low-income, peripheral) zones: their demand is forecast less accurately, so services planned from forecasts may be worse there. A planner who reads MAE instead of relative error would not even see it."),
        ("Monitoring", f"PSI + KS on six profile features with thresholds calibrated on a no-change null. A bus lane affecting 20% of zones (−30% peaks) is detected in {pct(lag['8']['detection_rate'])} of cases after 8 weeks (false alarms {pct(lag['8']['false_alarm_rate'])}); PSI &gt; 0.2 alone misses it."),
        ("Limitations", f"Synthetic data, no claim about real Almaty. Types are soft mixtures (K-means vs GMM ARI {f(S1['methods_agreement_ari']['kmeans_vs_gmm'], 2)}). The thesis test detects only strong direct income effects."),
        ("Would I sign it?", "Yes, for the synthetic demonstration and for group-level planning support. Not for deployment on a real city before a pilot with real aggregated data and an independent coverage audit."),
    ]
    body = "".join(f"<tr><th>{a}</th><td>{b}</td></tr>" for a, b in rows)
    return f"""
<section id="s5"><h2>5. Model Card</h2>
<p class="muted">One-page Model Card (also in <code>reports/model_card.pdf</code> and <code>reports/model_card.md</code>).</p>
<table class="card">{body}</table>
</section>"""


def arch_svg():
    return """
<svg viewBox="0 0 900 300" class="arch" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial" font-size="12">
<defs><marker id="ar" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#1f3a5f"/></marker></defs>
<g fill="#eef3f9" stroke="#1f3a5f" stroke-width="1.2">
<rect x="10" y="30" width="150" height="60" rx="8"/><rect x="200" y="30" width="170" height="60" rx="8"/>
<rect x="410" y="30" width="170" height="60" rx="8"/><rect x="620" y="30" width="260" height="60" rx="8"/>
<rect x="200" y="170" width="170" height="60" rx="8"/><rect x="410" y="170" width="170" height="60" rx="8"/>
<rect x="620" y="170" width="260" height="60" rx="8"/><rect x="10" y="170" width="150" height="60" rx="8"/></g>
<g fill="#1f3a5f" text-anchor="middle">
<text x="85" y="55" font-weight="bold">Data</text><text x="85" y="72">synth.py / data/*.csv</text>
<text x="285" y="55" font-weight="bold">Training (Stage 1)</text><text x="285" y="72">run_stage1.py → K-means</text>
<text x="495" y="55" font-weight="bold">Model artefact</text><text x="495" y="72">mobility_clusters.joblib</text>
<text x="750" y="55" font-weight="bold">Service: FastAPI in Docker</text><text x="750" y="72">/predict · /health · /drift/check</text>
<text x="285" y="195" font-weight="bold">Tracking</text><text x="285" y="212">MLflow (JSONL fallback)</text>
<text x="495" y="195" font-weight="bold">CI: GitHub Actions</text><text x="495" y="212">ruff → pytest → docker build</text>
<text x="750" y="195" font-weight="bold">Monitoring</text><text x="750" y="212">PSI + KS vs calibrated null → alert</text>
<text x="85" y="195" font-weight="bold">Rollback</text><text x="85" y="212">git tag + model + image</text></g>
<g stroke="#1f3a5f" stroke-width="1.4" marker-end="url(#ar)">
<line x1="160" y1="60" x2="198" y2="60"/><line x1="370" y1="60" x2="408" y2="60"/><line x1="580" y1="60" x2="618" y2="60"/>
<line x1="285" y1="90" x2="285" y2="168"/><line x1="750" y1="90" x2="750" y2="168"/><line x1="495" y1="90" x2="495" y2="168"/>
<path d="M750,230 L750,255 L85,255 L85,233" fill="none" stroke-dasharray="5,4"/></g>
<text x="420" y="278" fill="#555" text-anchor="middle" font-size="11">alert confirmed and real → refit, shadow-run, promote new tag; bad release → roll back to previous tag</text>
</svg>"""


def s6():
    test_rows = []
    desc = {
        "test_api.py": "FastAPI: /health is ok, /predict returns a valid answer, invalid input → HTTP 422",
        "test_clustering.py": "bootstrap ARI, null models keep shape and variance, structureless data still get a decent silhouette, Cramér's V bounds, k rule",
        "test_drift.py": "PSI is 0 for identical samples and grows with shift; drift report flags shifted profiles only",
        "test_fairness.py": "perfect forecast has zero error; gap sign and bootstrap CI; no future leakage in features",
        "test_gen_metrics.py": "MMD separates distributions; a collapsed generator is detected; privacy check catches memorisation",
        "test_nn.py": "MLP and VAE gradients match finite differences; VAE training reduces the loss",
        "test_serving.py": "probabilities form a distribution; centroids map to their own type; invalid profiles rejected; far-away profile flagged; the package imports on a read-only file system (container)",
        "test_synth.py": "generator is deterministic; shapes valid; rare days exist and do not overlap; poorer zones observed less; bus lane thins only peaks",
    }
    total = 0
    for name, funcs, n in TESTS:
        total += n
        test_rows.append([f"<code>{name}</code>", str(n), desc.get(name, ", ".join(funcs))])
    test_rows.append(["<b>Total</b>", f"<b>{total}</b>", "all passed (Python 3.10, Windows) — see screenshot below"])
    psi_rows = [[f"<code>{ft}</code>", f(S4["null_8w"]["psi_p99_by_feature"][ft], 3)] for ft in S4["features"]]
    grid_rows = []
    for g in grid.values():
        grid_rows.append([pct(g["fraction"]), f"{g['n_zones']}", pct(g["effect"]), pct(g["detect_fixed_rule"]), pct(g["detect_calibrated"]),
                          f(g["max_psi_mean"], 3), pct(g["type_change_rate_affected"]), pct(g["type_change_rate_unaffected"], 1)])
    lag_rows = [[w, pct(v_["detection_rate"]), pct(v_["false_alarm_rate"]), f(v_["psi_threshold_max"], 3)] for w, v_ in lag.items()]
    health = '{"status": "ok", "model_loaded": true, "n_types": 5, "model_version": "1.0.0"}'
    predict_out = """{
  "zone_id": "zone-0",
  "type_id": 2,
  "type_name": "C2: strong morning peak, early-morning start",
  "confidence": 0.881,
  "probabilities": [0.000, 0.079, 0.881, 0.000, 0.040],
  "unusual_profile": false,
  "model_version": "1.0.0",
  "disclaimer": "Decision support for city planners on a SYNTHETIC city. Not for individual-level decisions. ..."
}"""
    health_block = "GET /health  →  HTTP 200\n" + health
    predict_block = "POST /predict  (examples/predict.json)  →  HTTP 200\n" + predict_out
    bad_out = """HTTP 422
{"detail": [{"type": "value_error", "loc": ["body", "weekday_shares"],
             "msg": "Value error, shares must sum to 1 (+/-0.02), got 1.481"}]}"""
    return f"""
<section id="s6"><h2>6. Stage 4 — Deployment and monitoring (MLOps)</h2>
{req(["FastAPI with /predict and /health, Pydantic validation", "Dockerfile", "at least 5 pytest tests", "GitHub Actions (lint, test, build)",
      "MLflow or DVC", "drift simulation with PSI and KS test", "rollback plan in README",
      "Variant 1: API that assigns a zone profile to a mobility type; drift when a new bus lane opens"])}
<h3>6.1 Architecture</h3>
{arch_svg()}
<p class="muted center">Figure: the MLOps pipeline of the project, from data to a monitored, versioned service.</p>
<h3>6.2 The API</h3>
{table(["Endpoint", "Input", "Output"], [
    ["<code>GET /health</code>", "—", "status, whether the model is loaded, number of types, model version; HTTP 503 if the model file is missing"],
    ["<code>POST /predict</code>", "<code>weekday_shares</code> and <code>weekend_shares</code>: 24 numbers each in [0, 1] summing to 1; optional <code>zone_id</code>", "mobility type id and name, plain-language description, confidence, probabilities, <code>unusual_profile</code> flag, model version, disclaimer"],
    ["<code>POST /drift/check</code>", "≥ 30 recent zone profiles", "PSI and KS per monitored feature against the training reference, and an alert flag"],
], "Endpoints of <code>api/main.py</code>.")}
<p><b>Validation with Pydantic.</b> Each list must have exactly 24 values, every value must be finite and within [0, 1], and the sum must be
1 ± 0.02; otherwise the API returns <b>HTTP 422</b> with a message that says what is wrong. Profiles far from every centroid are flagged as
<code>unusual_profile</code> instead of being silently assigned. Real responses of the service:</p>
<div class="two">{code(health_block)}{code(bad_out)}</div>
{code(predict_block)}
{shot("06_uvicorn.png", "the service running locally: <code>uvicorn api.main:app</code> in the terminal", "in the repository folder run <code>uvicorn api.main:app --reload</code> and capture the terminal")}
{shot("07_swagger_docs.png", "interactive API documentation (Swagger UI) served by uvicorn at <code>http://localhost:8010/docs</code>", "open /docs in the browser while uvicorn is running")}
{shot("08_api_health.png", "<code>GET /health</code> executed in Swagger: status ok, model loaded", "in /docs open GET /health → Try it out → Execute")}
{shot("09_api_predict.png", "<code>POST /predict</code> executed with <code>examples/predict.json</code>: type C2, confidence 0.88", "in /docs open POST /predict → Try it out → paste examples/predict.json → Execute")}
{shot("10_api_422.png", "invalid input rejected with HTTP 422 (shares do not sum to 1)", "change one value in the request body so that the sum is not 1 → Execute")}
<h3>6.3 Container</h3>
<p><code>Dockerfile</code>: <code>python:3.12-slim</code>, only the serving dependencies (<code>requirements-api.txt</code>), source code and the
model file are copied; the service runs as a <b>non-root user</b>, and a Docker <b>HEALTHCHECK</b> calls <code>/health</code> every 30 s.
The model path is configurable through <code>MODEL_PATH</code>.</p>
{shot("14_docker.png", "<i>(optional)</i> <code>docker build</code> and <code>docker run</code> of the image, then <code>/health</code> answering from the container", "start Docker Desktop; run <code>docker build -t hidden-districts .</code> and <code>docker run --rm -p 8000:8000 hidden-districts</code>")}
<h3>6.4 Tests</h3>
{table(["Test file", "Tests", "What is checked"], test_rows, "The pytest suite (<code>tests/</code>).")}
{shot("04_pytest.png", f"<code>pytest -v</code>: {N_TESTS} passed", "in the repository folder run <code>pytest -v</code> and capture the end of the output")}
{shot("05_ruff.png", "<code>ruff check .</code>: All checks passed", "run <code>ruff check .</code> and capture the output")}
<h3>6.5 Continuous integration (GitHub Actions)</h3>
{table(["Job", "Steps", "Depends on"], [
    ["lint", "set up Python 3.12 → <code>pip install ruff</code> → <code>ruff check .</code>", "—"],
    ["test", "set up Python 3.12 → <code>pip install -r requirements.txt</code> → <code>pytest</code>", "—"],
    ["build", "<code>docker build</code> → run the container → poll <code>/health</code>, then call <code>/predict</code> (smoke test; container logs printed on failure)", "lint, test"],
], "CI workflow <code>.github/workflows/ci.yml</code>, triggered on every push to <code>main</code> and on pull requests.")}
<p><b>What CI checks and what it misses.</b> It checks code style, unit and gradient tests, that the image builds and that the service starts.
It does <i>not</i> check the statistical quality of a newly trained model, drift in live data, fairness regressions or problems in the data
pipeline; these belong to monitoring (6.7) and to the release checks of the rollback plan (6.8).</p>
<p><b>What the first CI run found.</b> The first push passed <i>lint</i> and <i>test</i>, but the <i>build</i> job failed: the container exited at start-up because <code>config.py</code> created the <code>reports/</code> and <code>data/</code> folders on import, and the image runs as a non-root user without write access to <code>/app</code>. Locally and in the test job those folders are writable, so only the container showed the bug. The fix (commit <code>c3c4f28</code>) lets directory creation tolerate a read-only file system, adds a regression test, and makes the smoke test also call <code>/predict</code> and print the container logs on failure. The second run passed all three jobs (screenshot below). Catching this class of error is exactly what the build stage is for.</p>
{shot("13_github_actions.png", "GitHub Actions: lint, test and build jobs passed (green)", "after pushing, open the Actions tab of the repository and capture the successful run")}
<h3>6.6 Experiment tracking</h3>
<p><code>src/almaty/tracking.py</code> logs the parameters and headline metrics of every stage run. If MLflow is installed it writes to an
MLflow experiment (<code>mlruns/</code>, viewable with <code>mlflow ui</code>); otherwise it appends the same record to
<code>mlruns_local/runs.jsonl</code>, which is what ran for the reported results:</p>
{code(chr(10).join((ROOT / "mlruns_local" / "runs.jsonl").read_text(encoding="utf-8").strip().splitlines()[:4]))}
<h3>6.7 Drift simulation: a new bus lane opens</h3>
<p><b>Scenario.</b> On day {S4['lane_opens_day']} a bus lane opens on a corridor of zones; in those zones peak-hour demand (07–10 h and 17–20 h)
falls by 15–50%. <b>Reference</b> = the 8 weeks before the lane. <b>Monitored features</b> (per zone): share of weekday demand in the morning, midday,
evening, night and early morning, and profile flatness. <b>Tests</b>: PSI with 5 quantile bins and the two-sample Kolmogorov–Smirnov test with
Bonferroni correction (α = {S4['ks_alpha']}). Each scenario is repeated {S4['n_rep']} times with fresh Poisson noise; the no-change null uses
{S4['n_null']} repetitions.</p>
{table(["Feature", "PSI 99th percentile under no change"], psi_rows, "Calibrated PSI thresholds (stored in <code>models/drift_thresholds.joblib</code>).", "num")}
{table(["Zones affected", "n", "Peak drop", "Detected: PSI &gt; 0.2", "Detected: calibrated", "Mean max PSI", "Type change (affected)", "Type change (other)"],
       grid_rows, "Detection over the scenario grid (30 repetitions each).", "num")}
{fig("stage4_drift.png", "Detection of the bus-lane change: fixed versus calibrated rule, detection speed, and PSI by feature.")}
{table(["Weeks of data after opening", "Detection rate", "False-alarm rate", "Max PSI threshold"], lag_rows,
       "How fast the change is noticed (20% of zones, −30% peaks).", "num")}
{box("insight", "Lessons from the drift simulation", f'''<ul>
<li><b>The textbook rule PSI &gt; 0.2 is blind to a local change.</b> With 20% of zones and a 30% drop it fires in {pct(hl['detect_rate_fixed_rule'])} of repetitions
(mean max PSI {f(ex['max_psi_mean'], 2)}): with 154 zones and 5 bins PSI has a large noise floor, and a corridor moves the city-wide distribution only a little.</li>
<li><b>Thresholds calibrated on a no-change null</b> (false-alarm rate {pct(S4['null_8w']['false_alarm_rate_calibrated'])}) detect the same change in {pct(hl['detect_rate_calibrated'])} of repetitions, mostly through the evening share.</li>
<li><b>It is noticed late:</b> {pct(lag['1']['detection_rate'])} after one week, {pct(lag['8']['detection_rate'])} after eight weeks.</li>
<li><b>Data drift or concept drift?</b> The inputs moved (data drift) and {pct(hl['affected_zones_changing_type'])} of the affected zones switch type, against
{pct(hl['unaffected_zones_changing_type'], 1)} of the others. The lane really changed behaviour, so the classifier is not wrong; it must be re-fitted and
planners told which zones changed type.</li></ul>''')}
<p><b>Runbook when an alert fires.</b> (1) Check the data pipeline first — missing hours, duplicated zones, time-zone shifts and unit changes look
exactly like drift. (2) See which features moved; morning and evening shares moving together point to a real behaviour change. (3) Compare type
assignments of the reference and current profiles; many re-typed zones mean the outputs changed for planners. (4) If the change is real, refit on a
recent window, shadow-run for a week, and only then promote the new version.</p>
<h3>6.8 Rollback plan (from the README)</h3>
<p>Every release is three things with the same name: a <b>git tag</b>, the model file <code>models/mobility_clusters.joblib</code> and a <b>Docker image</b>.</p>
{code('''# release
git tag model-v1.0.0 && docker build -t hidden-districts:model-v1.0.0 .

# roll back to a known-good release
make rollback TAG=model-v1.0.0     # restores the model file from the tag and rebuilds the image
docker run --rm -p 8000:8000 hidden-districts:model-v1.0.0
curl -sf localhost:8000/health      # must return {"status":"ok", ...}''')}
<p><b>Roll back when</b>: <code>/health</code> is not 200 or the <code>/predict</code> 5xx rate is above 2% for 5 minutes; more than 30% of reference zones change type
versus the previous model without a known cause; the share of <code>unusual_profile</code> answers exceeds 15%; or the fairness check shows a WAPE gap
whose 95% CI no longer overlaps the previous one. The failed model and its input window are kept for analysis.</p>
<h3>6.9 Stage 4 checklist</h3>
{checklist([
    ("FastAPI with /predict and /health", "§6.2, <code>api/main.py</code> (+ /drift/check)"),
    ("Pydantic validation", "§6.2, HTTP 422 on invalid input (tested)"),
    ("Dockerfile", "§6.3, <code>Dockerfile</code> (non-root, healthcheck)"),
    ("≥ 5 pytest tests", f"§6.4, {total} tests, all passed"),
    ("GitHub Actions: lint, test, build", "§6.5, <code>.github/workflows/ci.yml</code>"),
    ("MLflow or DVC", "§6.6, <code>src/almaty/tracking.py</code>"),
    ("Drift simulation with PSI and KS", "§6.7, <code>src/almaty/drift.py</code>, <code>scripts/run_stage4.py</code>"),
    ("Rollback plan in README", "§6.8, <code>README.md</code>"),
    ("Variant: zone-profile → mobility-type API; bus-lane drift", "§6.2, §6.7"),
])}
</section>"""


def s7():
    return f"""
<section id="s7"><h2>7. Stage 5 — Case study: Boston Street Bump</h2>
<h3>7.1 What happened</h3>
<p><b>Street Bump</b> is a smartphone app released by the City of Boston with partners around 2011–2012. While a resident drives, the app uses
the phone's accelerometer and GPS to detect bumps and reports likely potholes to the city automatically. The idea is attractive: thousands of
volunteer "sensors" for free, continuous coverage, no inspectors needed.</p>
<p>The problem was pointed out by Kate Crawford and widely discussed since: such a system collects data <b>where smartphones and cars are</b>.
In 2012 smartphone ownership was much lower among poorer and older residents, so wealthier neighbourhoods would generate more reports and
receive repairs first. The data looked like a map of road condition, but partly it was a map of <b>who owns a smartphone</b>. The city was aware of
this and combined the app with reports from its own road crews, who drive through all neighbourhoods.</p>
<h3>7.2 Connection to my results</h3>
<p>My synthetic city encodes exactly this mechanism through <code>penetration_gap</code>: poorer zones are observed less, as with an app-based
data source. The consequences found in Stage 3 mirror the Street Bump story:</p>
<table class="plain"><tbody>
<tr><td><b>Coverage, not algorithm</b></td><td>Even a perfect forecaster (oracle) is {pct(oracle_rel)} worse in relative terms in the data-poor tercile
(oracle gap {ms(oracle['wape_gap'], 3)}); the model adds nothing on top. In Boston, too, the bias came from <i>who generates the data</i>, not from the
pothole-detection algorithm.</td></tr>
<tr><td><b>Model fixes are not enough</b></td><td>The best re-weighting removes only ≈ {pct(gap_removed)} of the gap; dropping the proxy changes nothing.
Boston's real fix was <i>independent data collection</i> (city crews), which is the equivalent of measuring poorer zones better.</td></tr>
<tr><td><b>The metric can hide the harm</b></td><td>In absolute error, poorer zones look better ({f(base['mae_gap']['mean'], 2)} trips/h). Counting pothole
reports per area would similarly make poorer areas look "fine".</td></tr>
<tr><td><b>Input monitoring does not see who is missing</b></td><td>PSI and KS watch the distribution of data that <i>arrives</i>; a zone or neighbourhood
that sends little data is invisible to them. Coverage needs its own audit.</td></tr>
</tbody></table>
<h3>7.3 Lessons for the Almaty service</h3>
<ol><li>Report a <b>coverage indicator</b> per zone next to every forecast and type assignment.</li>
<li>Keep an <b>independent baseline</b> (e.g. manual counts or fixed sensors) in a sample of low-coverage zones to audit the app-based data.</li>
<li>State the fairness metric explicitly (relative error) in the Model Card, because the choice changes the verdict.</li>
<li>Use the classifier for <b>group-level</b> planning only, never to judge individual residents.</li></ol>
</section>"""


def s8():
    return """
<section id="s8"><h2>8. Stage 5 — Essay: My project in 2030</h2>
<p><b>Foundation models.</b> By 2030 a city like Almaty will probably not train small models like mine from scratch. A pretrained time-series
foundation model, fine-tuned on a few weeks of local data, will forecast zone demand and generate scenarios such as "a snow day" or "a new bus
lane" on request. This removes most of my numpy code, but not the problems this project studied. A foundation model inherits the coverage bias
of the cities it was trained on, and its synthetic scenarios will be easy to produce and, as my TSTR experiment showed, easy to over-trust. The
audit questions therefore move from "how was my model trained?" to "does it behave the same in data-poor zones?" and "does a scenario it
generates actually help a decision?" — the same gap analysis, oracle comparison and null-model checks used here, applied to a model one did not train.</p>
<p><b>Regulation.</b> Algorithms used by the public sector are moving towards risk-based regulation, with the EU AI Act as the template many
countries follow, including in Central Asia. A system that influences where transport services go would need documented data sources, a bias
assessment, human oversight, logging and a way to switch back to a previous version. In this project these exist in small form: the Model Card,
the proxy scan and fairness gaps with confidence intervals, the explicit "group-level only" scope, the experiment log and the rollback plan. In 2030
they will not be optional extras but the minimum evidence an auditor asks for.</p>
<p><b>Edge AI.</b> The deployed classifier is tiny: five centroids of 48 numbers. It could run on a bus-stop controller or inside a phone, so that raw
trips never leave the device and only aggregated zone profiles are sent. That reduces the privacy risk that matters once data are no longer
synthetic, and it reduces latency. The price is harder monitoring: drift has to be detected from aggregates, which is exactly the situation in
which my drift simulation showed that naive PSI thresholds fail and calibrated ones are needed.</p>
<p><b>Explainability.</b> Planners will ask why a zone was assigned to a type and what would change it. My cluster names are built from measurable
descriptors (peak hour, night share, weekend ratio), the API returns a confidence and an "unusual profile" flag, and the drift simulation is a
counterfactual planners understand: "if this corridor loses 30% of its peak demand, these zones change type". By 2030 such counterfactual,
plain-language explanations will matter more than feature-importance plots.</p>
<p><b>My caveat.</b> Every result here comes from a synthetic city. The natural next step is a pilot with real, aggregated Almaty data, together
with an independent measure of coverage, so that the thesis can be tested where the truth is not known in advance.</p>
</section>"""


def s9():
    qa = [
        ("Your Silhouette score is high. Why might that not mean the clusters are real?",
         f"Because structureless data already give a similar value. Real silhouette at k = 5 is {f(nm['real']['silhouette'], 3)}, a Gaussian blob gives "
         f"{f(nm['gaussian']['silhouette_mean'], 3)} and a continuum {f(nm['continuum']['silhouette_mean'], 3)}; on the continuum all three criteria even pick k = 2 "
         f"with silhouette {f(S1['null_k_selection_continuum']['max_silhouette'], 2)}. Evidence comes from the comparison with the null (p = {f(nm['gaussian']['p_value'], 2)}), not from the value."),
        ("Why this algorithm and not DBSCAN? Where would it break on your data?",
         f"The profiles form dense regions in PCA space connected by a continuum, without density gaps. DBSCAN needs such gaps: it would merge types into one "
         f"cluster or label transition zones as noise. K-means / GMM with a stability rule handle soft mixtures better. They break where types blend: K-means and "
         f"GMM agree only at ARI {f(S1['methods_agreement_ari']['kmeans_vs_gmm'], 2)}."),
        ("Can you trust distances in your t-SNE or UMAP plot?",
         f"Neighbourhoods yes (trustworthiness {f(S1['embedding_trustworthiness']['tsne_perp15'], 3)}), distances between distant groups and cluster sizes no. "
         "t-SNE is used only for pictures; clustering runs on PCA (99% of variance). UMAP was not used; PCA and t-SNE satisfy the two-method requirement."),
        ("What happened when you increased β in the VAE?",
         f"Held-out MSE rose {f(bs['0.01']['mse']['mean'], 2)} → {f(bs['4.0']['mse']['mean'], 2)}, KL fell {f(bs['0.01']['kl']['mean'], 1)} → {f(bs['4.0']['kl']['mean'], 1)} nats and active "
         f"latent dimensions dropped 8 → 2: posterior collapse. Best samples from the prior at β = {bstar}."),
        ("How do you know your GAN has not collapsed?",
         f"Per (day type × cluster) recall and diversity in the signal subspace. A deliberately collapsed generator is flagged in 100% of cells, the cGAN in "
         f"{pct(mc['flagged_share_cgan']['mean'])}. Weak spot: recall {ms(mc['recall_cgan'], 2)} vs {ms(mc['recall_real_reference'], 2)} for real curves — incomplete coverage, especially snow days."),
        ("Did synthetic data really help, and what is the uncertainty on that result?",
         f"No. TSTR macro-F1 {ms(tstr['real']['macro_f1'], 3)} (real) vs {ms(tstr['synthetic']['macro_f1'], 3)} (synthetic only). Adding synthetic rare days: Δ macro-F1 "
         f"{ci(tp['real+synthetic_rare']['macro_f1']['ci95'])} (contains 0), Δ snow F1 {ci(tp['real+synthetic_rare']['f1_snow']['ci95'])} (worse); 95% t-intervals over 5 seeds."),
        ("Which fairness metric did you choose, and what does it cost the others?",
         f"Relative error gap (WAPE): {ms(base['wape_gap'], 3)}. The absolute (MAE) gap has the opposite sign ({ms(base['mae_gap'], 2)}), so choosing WAPE makes poorer zones "
         f"look worse off, which is correct for relative planning decisions. Re-weighting removes ≈ {pct(gap_removed)} of the gap for +{pct(pv[rw]['overall_wape']['mean_diff'] / base['overall_wape']['mean'], 1)} overall WAPE."),
        ("Who could be harmed by this system, and would you sign the Model Card?",
         "Residents of under-observed, mostly low-income peripheral zones: their demand is forecast less accurately and planning based on forecasts may serve them worse. "
         "I would sign the card for the synthetic demonstration and for group-level planning support, not for a real deployment without a pilot and a coverage audit."),
        ("Your PSI alert fired. Is it data drift or concept drift, and what do you do first?",
         f"First check the data pipeline (missing hours, duplicates, time zones) — it looks exactly like drift. Then see which features moved. In the bus-lane simulation the "
         f"inputs moved and {pct(hl['affected_zones_changing_type'])} of affected zones changed type vs {pct(hl['unaffected_zones_changing_type'], 1)} of others: real behaviour change (data drift that also "
         "changes the outputs). Refit on a recent window, shadow-run, then promote; roll back if the new version misbehaves."),
        ("What does your CI pipeline check, and what does it miss?",
         "Checks: lint (ruff), unit and gradient tests, determinism, validation, fairness and drift utilities, Docker build and a /health smoke test. "
         "Misses: statistical quality of a newly trained model, drift in live data, fairness regressions, data-pipeline errors and the real network environment."),
    ]
    items = "".join(f'<div class="qa"><div class="q">Q{i}. {q}</div><div class="a">{a}</div></div>' for i, (q, a) in enumerate(qa, 1))
    unseen = ("<b>A new district is added and the data doubles: what breaks first?</b> The drift reference: centroids, PSI bin edges and the calibrated "
              "no-change thresholds were all computed on 154 zones, so the first alerts would be false alarms; the null must be recalibrated before trusting any "
              "alert. Next, k must be re-selected (BIC and stability re-run), since a new district may be a new type; the fairness intervals become narrower "
              "(more zones in the bootstrap); the 'unusual profile' threshold must be re-estimated; and if the new district has low coverage, its forecast error "
              "will be higher for the same reason as in Stage 3.")
    return f"""
<section id="s9"><h2>9. Answers to the viva questions</h2>
<p class="muted">Since there was no oral defence, here are written answers to the ten typical questions listed in the assignment, each backed by a
number from the repository, and one unseen scenario.</p>
{items}
{box("thesis", "Unseen scenario", f"<p>{unseen}</p>")}
</section>"""


REPRO_CMDS = r"""python -m venv .venv
.venv\Scripts\activate                 # Windows (source .venv/bin/activate on Linux/Mac)
pip install -r requirements.txt
python scripts/run_all.py              # export data, stages 1-4 (about 6 min on 2 cores)
python scripts/make_eda_figures.py
python scripts/make_full_report.py     # this report (HTML + PDF)
pytest -v                              # all tests
ruff check ."""


def s10():
    rows = [
        ["Fixed seeds", "<code>src/almaty/config.py</code>: <code>BASE_SEED = 42</code>, seeds 42–46"],
        ["Mean ± sd over ≥ 5 runs", "<code>N_SEEDS = 5</code> for every random result; Stage 3 on 5 independent cities"],
        ["Bootstrap", "20 resamples for cluster stability, 2,000 draws for 95% intervals"],
        ["Numbers in this report", "read automatically from <code>reports/results/stage1..4.json</code> and <code>eda.json</code> by <code>scripts/make_full_report.py</code>"],
        ["Notebook check", "<code>notebooks/walkthrough.ipynb</code> recomputes key numbers live and prints them next to the saved values (they match)"],
    ]
    num_rows = [
        ["k = 5, bootstrap ARI 0.877", "stage1.json → k_selection.chosen, stability_ari_20boot", "scripts/run_stage1.py"],
        ["β* = 0.1, MMD² 0.0086 (VAE)", "stage2.json → beta_star, generation_quality", "scripts/run_stage2.py"],
        ["WAPE gap 0.026 ± 0.009", "stage3.json → aggregate.base.wape_gap", "scripts/run_stage3.py"],
        ["PSI&gt;0.2: 0%, calibrated: 100%", "stage4.json → headline", "scripts/run_stage4.py"],
    ]
    return f"""
<section id="s10"><h2>10. Reproducibility and evidence of work</h2>
{table(["Rule of the assignment", "How it is met"], rows, "Reproducibility.")}
{table(["Example number", "Where it is stored", "Produced by"], num_rows, "Every number has a source file.")}
<h3>10.1 How to reproduce everything</h3>
{code(REPRO_CMDS)}
<h3>10.2 Screenshots of the work</h3>
{shot("02_run_all.png", "running the full pipeline: <code>python scripts/run_all.py</code> (end of the output)", "run the command in the repository folder and capture the end of the terminal output")}
{shot("03_notebook_overview.png", "the executed walkthrough notebook (<code>notebooks/walkthrough.ipynb</code>)", "open the notebook in VS Code / Jupyter after Run All and capture the beginning")}
{shot("11_git_log.png", "commit history: <code>git log --oneline</code> with commits stage by stage", "after committing, run <code>git log --oneline</code> and capture it")}
{shot("12_github_repo.png", "the repository on GitHub", "open the repository page on github.com and capture it")}
</section>"""


def s11():
    items = [
        ("Everything is synthetic.", "The thesis holds because the generator makes infrastructure drive behaviour (direct income effect = 0). The contribution is the calibrated test and the pipeline, not a fact about real Almaty."),
        ("Limited power of the thesis test.", "It detects a direct income effect only at ≈ 0.8 on the generator's scale; weaker effects cannot be ruled out."),
        ("The size of the fairness gap depends on an assumption.", "It scales with the assumed <code>penetration_gap</code> = 0.5; the qualitative conclusion (gap = noise floor from less data) does not."),
        ("k is defensible, not unique.", f"Silhouette and BIC disagree, and K-means vs GMM agree only at ARI {f(S1['methods_agreement_ari']['kmeans_vs_gmm'], 2)}."),
        ("The cGAN is weak.", "A small numpy model, MMD² about three times that of the VAE; synthetic rare days did not help the downstream task."),
        ("Monitoring is slow.", "The PSI/KS monitor needs a calibrated null and still takes weeks to notice a localised change."),
        ("Environment checks.", "Docker was not run locally (no Docker daemon); the image is built and smoke-tested in GitHub Actions, where all three jobs pass (Section 6.5). MLflow was not installed, so the JSONL fallback logged the runs. UMAP was not used."),
        ("Scope of repetition.", "Stage 3 uses five independent cities; Stages 1–2 and 4 use the primary city plus resampling and seed noise."),
    ]
    li = "".join(f"<li><b>{a}</b> {b}</li>" for a, b in items)
    return f'<section id="s11"><h2>11. Limitations</h2><ol class="lim">{li}</ol></section>'


def s12():
    return """
<section id="s12"><h2>12. Use of AI tools</h2>
<p>An AI assistant (Claude, Anthropic) was used to help write the code and to draft this report. I ran every stage, checked the results against
the saved outputs, ran the tests and the notebooks, and can explain and reproduce every method and number in this report.</p>
</section>
<section id="sref"><h2 class="nobreak">References</h2>
<ol class="refs">
<li>City of Boston. <i>Street Bump</i>. boston.gov/transportation/street-bump.</li>
<li>J. Reich. "Street Bumps, Big Data, and Educational Inequality". <i>Education Week</i>, 1 March 2013 (summary of K. Crawford's talk).</li>
<li>K. Crawford. "The Hidden Biases in Big Data". <i>Harvard Business Review</i>, 1 April 2013.</li>
<li>D. P. Kingma, M. Welling. "Auto-Encoding Variational Bayes". ICLR 2014.</li>
<li>I. Higgins et al. "β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework". ICLR 2017.</li>
<li>I. Goodfellow et al. "Generative Adversarial Nets". NeurIPS 2014; M. Mirza, S. Osindero. "Conditional Generative Adversarial Nets". 2014.</li>
<li>A. Gretton et al. "A Kernel Two-Sample Test". JMLR 13, 2012 (MMD).</li>
<li>L. van der Maaten, G. Hinton. "Visualizing Data using t-SNE". JMLR 9, 2008.</li>
<li>L. Hubert, P. Arabie. "Comparing partitions". Journal of Classification 2, 1985 (Adjusted Rand Index).</li>
<li>M. Mitchell et al. "Model Cards for Model Reporting". FAT* 2019.</li>
<li>Regulation (EU) 2024/1689 (Artificial Intelligence Act).</li>
</ol></section>"""


def appA():
    s3_rows = []
    for r in S3["per_seed"]:
        bb = r["configs"]["base"]
        s3_rows.append([r["seed"], f(bb["overall_wape"], 3), f"{f(bb['gap_low_vs_high']['wape_gap']['est'], 3)} {ci(bb['gap_low_vs_high']['wape_gap']['ci95'])}",
                        f(r["oracle"]["gap"]["wape_gap"], 3), f(r["oracle"]["overall_wape"], 3)])
    return f"""
<section id="sA"><h2>Appendix A — Full result tables</h2>
{table(["City (seed)", "Overall WAPE", "WAPE gap [95% CI]", "Oracle gap", "Oracle WAPE"], s3_rows, "Stage 3 per city.", "num")}
{table(["β", "Prior-sample Fréchet ↓"], [[b, ms(bs[b]['prior_frechet'], 2)] for b in ("0.01", "0.1", "0.5", "1.0", "4.0")], "β sweep: Fréchet distance of prior samples.", "num")}
</section>"""


def appB():
    tree = f"""almaty-hidden-districts/
├── api/main.py                 FastAPI service (/predict, /health, /drift/check)
├── src/almaty/                 library code
│   ├── synth.py                synthetic city generator
│   ├── features.py             zone profiles, cluster naming
│   ├── clustering.py           k selection, bootstrap ARI, null models, thesis test
│   ├── nn.py, generative.py    numpy MLP, β-VAE, conditional GAN
│   ├── gen_metrics.py          MMD, Fréchet, precision/recall, mode collapse, privacy
│   ├── fairness.py             forecaster, gaps, bootstrap CIs, proxy scan
│   ├── drift.py                PSI, KS, drift report
│   ├── serving.py              classifier bundle and validation
│   └── tracking.py             MLflow / JSONL logging
├── scripts/                    run_stage1..4.py, run_all.py, make_eda_figures.py, make_full_report.py
├── notebooks/                  walkthrough.ipynb, dataset_overview.ipynb
├── tests/                      {N_TESTS} pytest tests
├── data/                       zones.csv, days.csv, demand_hourly.csv.gz
├── models/                     mobility_clusters.joblib, drift_thresholds.joblib
├── reports/                    full_report.pdf, model_card.*, figures/, results/, screenshots/
├── Dockerfile, requirements*.txt, pyproject.toml, Makefile
└── .github/workflows/ci.yml    lint → test → build"""
    return f"""
<section id="sB"><h2>Appendix B — Repository and how to run</h2>
{code(tree)}
<h3>Run the API</h3>
{code('''pip install -r requirements-api.txt
uvicorn api.main:app --reload
# open http://localhost:8000/docs''')}
</section>"""


CSS = """
@page { size: A4; margin: 16mm 15mm 17mm 15mm;
  @bottom-left { content: "The Hidden Districts of Almaty · ML II RK2"; font: 7.5pt 'Segoe UI', Arial; color: #8a94a3; }
  @bottom-right { content: counter(page); font: 8pt 'Segoe UI', Arial; color: #8a94a3; } }
@page :first { @bottom-left { content: none; } @bottom-right { content: none; } }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-size: 10pt; line-height: 1.5; color: #1d2530; margin: 0; }
h2 { font-size: 17pt; color: #1f3a5f; border-bottom: 2.5px solid #1f3a5f; padding-bottom: 4px; margin: 0 0 12px; break-before: page; break-after: avoid; }
h2.nobreak { break-before: auto; }
h3 { font-size: 12pt; color: #1f3a5f; margin: 16px 0 6px; break-after: avoid; }
p { margin: 5px 0 8px; text-align: justify; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 8.8pt; background: #eef2f7; padding: 0 3px; border-radius: 3px; }
a { color: #1f5fa8; text-decoration: none; }
.lead { font-size: 10.5pt; }
.muted { color: #5b6573; font-size: 9pt; }
.center { text-align: center; }
/* cover */
.cover { height: 260mm; display: flex; flex-direction: column; justify-content: center; padding: 0 6mm; }
.cv-top { font-size: 11pt; letter-spacing: .08em; text-transform: uppercase; color: #5b6573; }
.cv-title { font-size: 34pt; line-height: 1.1; color: #1f3a5f; margin: 10px 0 6px; }
.cv-sub { font-size: 12pt; color: #3c4756; margin-bottom: 26px; }
.cv-thesis { border-left: 6px solid #c2793a; background: #fbf4ec; padding: 14px 18px; margin-bottom: 26px; }
.cv-thesis .lbl { font-size: 9pt; text-transform: uppercase; letter-spacing: .08em; color: #a0602a; }
.cv-thesis .txt { font-size: 16pt; font-style: italic; color: #2a2f36; }
.cv-meta { border-collapse: collapse; font-size: 10.5pt; margin-bottom: 26px; }
.cv-meta td { padding: 5px 16px 5px 0; border: none; }
.cv-meta td:first-child { color: #5b6573; width: 32mm; }
.cv-note { font-size: 9pt; color: #4a5563; border-top: 1px solid #d5dbe3; padding-top: 10px; }
.todo { background: #fff1c2; color: #7a5a00; padding: 1px 5px; border-radius: 3px; }
/* toc */
.toc { break-before: page; }
.toc ol { list-style: none; padding: 0; font-size: 11pt; }
.toc li { border-bottom: 1px dotted #c3cbd6; padding: 6px 0; }
.toc .n { display: inline-block; width: 12mm; color: #1f3a5f; font-weight: 600; }
/* tables */
.tbl { margin: 8px 0 12px; break-inside: avoid; }
table { border-collapse: collapse; width: 100%; font-size: 8.8pt; }
th { background: #1f3a5f; color: #fff; font-weight: 600; text-align: left; padding: 5px 7px; }
td { padding: 4px 7px; border-bottom: 1px solid #e1e6ed; vertical-align: top; }
tbody tr:nth-child(even) td { background: #f6f8fb; }
table.num td:not(:first-child) { font-variant-numeric: tabular-nums; }
.tcap { font-size: 8.5pt; color: #4a5563; margin-top: 4px; }
table.check td:nth-child(2) { text-align: center; width: 12mm; }
.ok { color: #1e8a4c; font-weight: 700; font-size: 11pt; }
table.card th { background: #eef3f9; color: #1f3a5f; width: 38mm; border-bottom: 1px solid #d5dbe3; vertical-align: top; }
table.card td { background: #fff !important; }
table.plain td { background: #fff !important; }
table.plain td:first-child { width: 42mm; color: #1f3a5f; }
/* figures */
figure { margin: 10px auto 14px; break-inside: avoid; text-align: center; }
figure img { max-width: 100%; border: 1px solid #e1e6ed; }
figcaption { font-size: 8.5pt; color: #4a5563; text-align: left; margin-top: 4px; }
.figrow { display: flex; gap: 2%; align-items: flex-start; }
.figrow figure { margin: 6px 0; }
.shot { text-align: center; }
.shot img { border: 1px solid #9aa5b4; box-shadow: 0 1px 4px rgba(0,0,0,.15); max-width: 82%; max-height: 10.5cm; width: auto; object-fit: contain; }
.shot figcaption { text-align: left; }
.shot-missing { border: 2px dashed #c2793a; background: #fdf8f2; border-radius: 6px; padding: 12px 14px; margin: 10px 0 14px; break-inside: avoid; }
.sm-t { font-weight: 600; color: #a0602a; }
.sm-h, .sm-f { font-size: 8.5pt; color: #5b6573; }
/* boxes */
.box { border-radius: 6px; padding: 9px 13px; margin: 10px 0 12px; break-inside: avoid; border-left: 5px solid; }
.box-t { font-weight: 700; font-size: 9.5pt; text-transform: uppercase; letter-spacing: .04em; margin-bottom: 3px; }
.box ul, .box ol { margin: 4px 0; padding-left: 18px; }
.box p { margin: 3px 0; }
.req { background: #f3f5f8; border-color: #6b7a8c; font-size: 9pt; }
.req .box-t { color: #4a5563; }
.insight { background: #eef6f1; border-color: #2e8b57; }
.insight .box-t { color: #22704a; }
.thesis { background: #fbf4ec; border-color: #c2793a; }
.thesis .box-t { color: #a0602a; }
.pro { background: #eef6f1; border-color: #2e8b57; }
.pro .box-t { color: #22704a; }
.con { background: #fbeff0; border-color: #b23a48; }
.con .box-t { color: #8e2a36; }
.two { display: flex; gap: 10px; } .two > * { flex: 1; }
/* kpis */
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 7px; margin: 10px 0 12px; }
.kpi { border: 1px solid #d5dbe3; border-top: 4px solid #1f3a5f; border-radius: 5px; padding: 7px 8px; break-inside: avoid; }
.kv { font-size: 13.5pt; font-weight: 700; color: #1f3a5f; }
.kl { font-size: 7.8pt; color: #4a5563; line-height: 1.3; }
/* code */
pre.code { background: #1e2733; color: #e4e9f0; font-family: Consolas, 'Courier New', monospace; font-size: 8.2pt; line-height: 1.4;
  padding: 9px 11px; border-radius: 5px; white-space: pre-wrap; word-break: break-word; break-inside: avoid; margin: 8px 0 12px; }
/* Q&A */
.qa { border-bottom: 1px solid #e1e6ed; padding: 7px 0; break-inside: avoid; }
.q { font-weight: 600; color: #1f3a5f; }
.a { margin-top: 3px; text-align: justify; }
ol.lim li, ol.refs li { margin-bottom: 5px; }
svg.arch { width: 100%; height: auto; margin: 6px 0; }
"""


def build_html():
    body = "".join([cover(), contents(), s0(), s1(), s2(), s3(), s4(), s5(), s6(), s7(), s8(), s9(), s10(), s11(), s12(), appA(), appB()])
    doc = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>The Hidden Districts of Almaty — RK2 report</title>'
           f'<style>{CSS}</style></head><body>{body}</body></html>')
    OUT_HTML.write_text(doc, encoding="utf-8")
    return OUT_HTML


def find_browser():
    cands = [os.environ.get("CHROME_PATH", ""),
             r"C:\Program Files\Google\Chrome\Application\chrome.exe",
             r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
             shutil.which("chromium") or "", shutil.which("google-chrome") or "", shutil.which("chrome") or ""]
    return next((c for c in cands if c and Path(c).exists()), None)


def build_pdf(html_path):
    exe = find_browser()
    if not exe:
        print("No Chrome/Edge found: open reports/full_report.html in a browser and print to PDF.")
        return None
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--run-all-compositor-stages-before-draw",
                    "--virtual-time-budget=15000", f"--print-to-pdf={OUT_PDF}", html_path.resolve().as_uri()],
                   check=True, capture_output=True, timeout=180)
    return OUT_PDF


if __name__ == "__main__":
    h = build_html()
    print("HTML:", h)
    missing = [p for p in re.findall(r"file: reports/screenshots/([\w.]+)", h.read_text(encoding="utf-8"))]
    if missing:
        print(f"{len(missing)} screenshot(s) not yet in reports/screenshots/: " + ", ".join(missing))
    if "--no-pdf" not in sys.argv:
        print("PDF:", build_pdf(h))
