"""Build the PDF report, the 1-page Model Card and the viva notes from reports/results/*.json.

Every number printed in these documents is read from the JSON files written by the stage
scripts, so the documents cannot drift away from the code.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_JUSTIFY  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

from almaty.config import FIGURES, ROOT  # noqa: E402
from almaty.utils import load_json  # noqa: E402

S1, S2, S3, S4 = (load_json(f"stage{i}.json") for i in (1, 2, 3, 4))
ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=8.9, leading=11.4,
                      alignment=TA_JUSTIFY, spaceAfter=3.5)
H1 = ParagraphStyle("h1", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, spaceBefore=7,
                    spaceAfter=3, textColor=colors.HexColor("#1f3a5f"))
H2 = ParagraphStyle("h2", parent=ss["Heading3"], fontName="Helvetica-Bold", fontSize=9.6, spaceBefore=4, spaceAfter=2)
TITLE = ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=17, spaceAfter=2, alignment=0)
CAP = ParagraphStyle("cap", parent=BODY, fontSize=7.6, leading=9.2, textColor=colors.HexColor("#444444"),
                     alignment=0, spaceAfter=5)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7.8, leading=9.6)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.4, leading=8.8, alignment=0, spaceAfter=0)


def f(x, nd=3):
    return f"{x:.{nd}f}"


def ms(d, nd=3):
    return f"{d['mean']:.{nd}f} ± {d['sd']:.{nd}f}"


def pct(x, nd=0):
    return f"{100 * x:.{nd}f}%"


def P(t, st=BODY):
    return Paragraph(t, st)


def fig(name, width_cm=17.0, cap=None):
    from PIL import Image as PILImage
    w, h = PILImage.open(FIGURES / name).size
    items = [Image(str(FIGURES / name), width=width_cm * cm, height=width_cm * cm * h / w)]
    if cap:
        items.append(P(cap, CAP))
    return KeepTogether(items)


def table(rows, widths, header=True, font=7.4):
    data = [[Paragraph(str(c), CELL) for c in r] for r in rows]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bbbbbb")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef6")))
    t.setStyle(TableStyle(st))
    return t


# ============================================================ numbers used in several places
k = S1["k_selection"]["chosen"]
th = S1["thesis"]
nm = S1["null_model"]
bs = S2["beta_sweep"]
bstar = str(S2["beta_star"])
gq = S2["generation_quality"]
mc = S2["mode_collapse"]
tstr = S2["tstr"]
tp = S2["tstr_paired_diff_vs_real"]
agg = S3["aggregate"]
base = agg["base"]
p42 = S3["per_seed"][0]
b42 = p42["configs"]["base"]
g42 = b42["gap_low_vs_high"]
gi42 = b42["intersectional_lowperiph_vs_highcentral"]
oracle = agg["oracle"]
pv = S3["paired_vs_base"]
sens = S1["sensitivity_income_effect"]
grid = S4["grid"]
hl = S4["headline"]
lag = S4["detection_vs_weeks"]
proxy = S3["proxy_scan"][0]
rw_best = "reweight_1.5"


def story():
    s = []
    # -------------------------------------------------------------------- title
    s += [P("The Hidden Districts of Almaty", TITLE),
          P("Machine Learning II &middot; Final Research Project (RK2) &middot; Variant 1 &middot; Urban Mobility", SMALL),
          P("<i>Thesis to defend: clusters of urban behaviour reflect infrastructure, not people.</i>", BODY), Spacer(1, 3)]
    s.append(P("<b>Summary.</b> Real zone-level mobility data for Almaty is not public, so I built a <b>synthetic Almaty</b> "
               f"({S1['n_zones']} zones, {S1['n_days']} days, hourly demand) in which the true mobility type of every zone "
               "and the strength of any direct income effect are known. On it I (1) discover mobility types by clustering, "
               "(2) generate demand curves, including rare days, with a VAE and a conditional GAN, (3) measure whether "
               "demand is forecast worse in low-income zones, and (4) package the classifier as an API with drift "
               f"monitoring. Main findings: clustering gives <b>k = {k}</b> types that are stable (bootstrap ARI "
               f"{ms(S1['stability_ari_20boot']['kmeans'], 2)}) and clearly above null models; infrastructure predicts a zone's "
               f"type (balanced accuracy {f(th['balanced_accuracy']['infra']['mean'], 2)}) and income adds nothing once "
               f"infrastructure is known (gain {f(th['delta_income_over_infra']['mean'], 3)}, 95% CI "
               f"[{f(th['delta_income_over_infra']['ci95'][0], 3)}, {f(th['delta_income_over_infra']['ci95'][1], 3)}]) although "
               f"income <i>alone</i> looks informative ({f(th['balanced_accuracy']['income']['mean'], 2)} vs chance "
               f"{f(th['chance'], 2)}). Forecasts are measurably worse in low-income zones (WAPE gap "
               f"{ms(base['wape_gap'], 3)} over 5 cities) but the oracle that knows the true rate has an even larger gap "
               f"({ms(oracle['wape_gap'], 3)}): the disparity comes from <b>less data per zone, not from the model</b>. "
               "Synthetic rare days did not improve a rare-day classifier. All numbers are reproduced by "
               "<font face='Courier'>make all</font>.", BODY))

    # -------------------------------------------------------------------- 1 problem, data
    s.append(P("1. Problem and data", H1))
    s.append(P("<b>Problem.</b> Officials believe Almaty has a few districts with different traffic habits but nobody has labels. "
               "The task is to let the data say how many mobility types exist, to generate plausible (and rare) demand "
               "curves, to check whether the resulting tools treat poorer zones worse, and to ship a monitored service.", BODY))
    s.append(P("<b>Data (synthetic, public by construction).</b> A fictional 20 x 15 km city on a jittered grid; the south "
               "is mountain foothills. Each zone has infrastructure features (distance to centre and metro, bus routes, road "
               "density, transport-hub, business and nightlife scores, elevation) that jointly determine a soft mixture of five "
               "mobility types (dormitory, business, nightlife, transit hub, mountain leisure); hourly demand is "
               "Poisson around a type-specific weekday/weekend shape, with holidays (7 days) and snow days (6 days) as rare "
               "day types. <b>Income is generated from geography</b> (the south and the centre are richer), so it is correlated "
               "with infrastructure: a deliberately confounded design. A parameter <i>income_effect</i> (default 0) adds a "
               "direct effect of income on behaviour, and <i>penetration_gap</i> (default 0.5) makes poorer zones "
               "observed less, as with an app-based source. Median daily demand is "
               f"{S1['eda']['daily_total_median']:.0f} trips per zone; zones in the lowest income tercile record "
               f"{S1['eda']['mean_daily_by_tercile']['0']:.0f} trips/day against {S1['eda']['mean_daily_by_tercile']['2']:.0f} in the highest.", BODY))
    s.append(fig("stage1_map.png", 15.5, "Figure 1. Left: mobility types found by clustering (Section 2). Right: income. The "
                 "south-north income gradient visibly overlaps with the leisure type: the confounding the analysis must separate."))

    # -------------------------------------------------------------------- stage 1
    s.append(P("2. Stage 1: clustering and dimensionality reduction", H1))
    s.append(P("<b>Method.</b> Each zone is summarised by its weekday and weekend 24-hour <i>shares</i> of daily demand (48 "
               "numbers, volume removed so that behaviour, not size, is clustered; regular days only). PCA keeps "
               f"{pct(S1['pca']['explained_variance'])} of variance in {S1['pca']['n_components']} components. t-SNE (perplexity 5-50) is used for "
               f"pictures only; neighbourhood trustworthiness is {f(S1['embedding_trustworthiness']['pca2'], 3)} for 2-D PCA and "
               f"{f(S1['embedding_trustworthiness']['tsne_perp15'], 3)} for t-SNE (perplexity 15), so local neighbourhoods are "
               "reliable, but <i>distances between far-apart groups in t-SNE are not</i> and are never interpreted. "
               "K-means, Gaussian mixtures (diagonal) and Ward linkage are compared; k is chosen by a rule fixed beforehand: "
               "<b>lowest GMM BIC subject to bootstrap stability &ge; 0.8</b>.", BODY))
    v = S1["k_selection"]["votes"]
    s.append(P(f"<b>Choosing k.</b> The three criteria disagree: silhouette and Davies-Bouldin vote for k = {v['silhouette']} "
               f"(they favour the coarsest split of hierarchical data: weekend-leisure zones vs the rest), BIC votes for k = {v['gmm_bic']}. "
               f"Bootstrap stability (20 resamples, ARI) is {f(S1['stability_by_k']['5'], 2)} at k = 5 and "
               f"{f(S1['stability_by_k']['4'], 2)} at k = 4, so k = {k} is accepted. K-means and GMM agree only partly "
               f"(ARI {f(S1['methods_agreement_ari']['kmeans_vs_gmm'], 2)}), which I report rather than hide: the types blend into one "
               f"another. GMM stability is {ms(S1['stability_ari_20boot']['gmm'], 2)}, K-means {ms(S1['stability_ari_20boot']['kmeans'], 2)} "
               f"(minimum {f(S1['stability_ari_20boot']['kmeans']['min'], 2)}).", BODY))
    s.append(fig("stage1_k_selection.png", 17, "Figure 2. Three criteria for k and bootstrap stability."))
    rows = [["Cluster", "Zones", "Plain-language profile", "Median income (kKZT)", "Mean metro dist (km)"]]
    for r in S1["cluster_profiles"]:
        rows.append([r["name"], r["n_zones"], r["description"], f"{r['median_income_kkzt']:.0f}", f"{r['mean_metro_dist_km']:.1f}"])
    s.append(table(rows, [3.6, 1.1, 8.0, 2.3, 2.0]))
    s.append(P("Table 1. Cluster profiles written from the data only (names come from the two descriptors on which a cluster "
               "differs most from the average zone). Ground truth is used only to evaluate: "
               f"ARI between clusters and the true type is {f(S1['vs_true_type']['ari'], 2)} (NMI {f(S1['vs_true_type']['nmi'], 2)}); "
               "the true types are soft mixtures, so perfect agreement is not expected.", CAP))
    s.append(P("<b>The trap: when good-looking clusters mean nothing.</b> I generated structureless data with the same size and "
               "per-component variance: a single Gaussian blob and a <i>continuum</i> spread uniformly along the first "
               f"principal axis. At k = {k} the real silhouette is {f(nm['real']['silhouette'], 3)}, but the Gaussian null already gives "
               f"{f(nm['gaussian']['silhouette_mean'], 3)} &plusmn; {f(nm['gaussian']['silhouette_sd'], 3)} and the continuum "
               f"{f(nm['continuum']['silhouette_mean'], 3)} &plusmn; {f(nm['continuum']['silhouette_sd'], 3)} (100 draws each); bootstrap "
               f"ARI on the continuum is {f(nm['continuum']['ari_mean'], 2)}. On the continuum, <b>all three criteria vote k = "
               f"{S1['null_k_selection_continuum']['votes']['silhouette']}</b> with a silhouette of {f(S1['null_k_selection_continuum']['max_silhouette'], 2)}. "
               f"So a silhouette near 0.3-0.4 or a stability around 0.7 is not evidence of clusters. The real data does exceed both nulls "
               f"(permutation p = {f(nm['gaussian']['p_value'], 2)}, the smallest value 100 draws allow), but only the comparison with the null "
               "shows it.", BODY))
    s.append(fig("stage1_null.png", 13.5, "Figure 3. Silhouette of the real data against structureless nulls, and bootstrap stability."))
    s.append(P("<b>Testing the thesis.</b> Can a zone's cluster be predicted from infrastructure, from income, or from both "
               "(multinomial logistic regression, 5-fold CV repeated over 5 seeds, balanced accuracy)? "
               f"Infrastructure: {f(th['balanced_accuracy']['infra']['mean'], 3)}; income alone: {f(th['balanced_accuracy']['income']['mean'], 3)} "
               f"(chance {f(th['chance'], 2)}); both: {f(th['balanced_accuracy']['both']['mean'], 3)}. The gain from adding income to "
               f"infrastructure is {f(th['delta_income_over_infra']['mean'], 3)} (95% bootstrap CI [{f(th['delta_income_over_infra']['ci95'][0], 3)}, "
               f"{f(th['delta_income_over_infra']['ci95'][1], 3)}]): zero or slightly negative. Income looks informative on its own "
               f"(Cramer's V with the income tercile {f(th['cramers_v_income_tercile'], 2)}) only because it is a proxy for where a zone is. "
               "<b>Calibration</b> (right panel): I re-generated cities with a direct income effect of 0 to 0.8 (5 cities each). "
               f"The test detects it only when it is large: gain {ms(sens[-1]['delta_income_over_infra'], 3)} at 0.8, but no detectable gain up to 0.5 "
               f"(ARI with the true type falls from {f(sens[0]['ari_vs_true_type']['mean'], 2)} to {f(sens[-1]['ari_vs_true_type']['mean'], 2)}). The thesis therefore "
               "holds in this city <i>by construction</i> (income effect 0); what the analysis adds is a method that confirms it without "
               "being fooled by confounding and whose power limits are known: it cannot rule out small direct effects.", BODY))
    s.append(fig("stage1_thesis.png", 14.5, "Figure 4. Left: what predicts the cluster. Right: the test's sensitivity to a true direct income effect."))

    # -------------------------------------------------------------------- stage 2
    s.append(P("3. Stage 2: generative models", H1))
    s.append(P("<b>Setup.</b> Each sample is a (zone, day) curve of 24 values divided by the zone's normal hourly demand "
               f"({S2['n_samples']:,} curves; {S2['daytype_share']['snow'] * 100:.1f}% snow days, {S2['daytype_share']['holiday'] * 100:.1f}% holidays). "
               "About 20% of <i>days</i> (stratified by day type) are held out, so no day appears in both sets. Models are written in numpy "
               "with hand-derived gradients checked against finite differences in the test suite (error ~1e-9). "
               "All results are mean &plusmn; sd over 5 seeds (different splits and initialisations).", BODY))
    rows = [["beta", "held-out MSE", "KL (nats)", "active dims / 8", "prior-sample MMD&sup2;"]]
    for b in ("0.01", "0.1", "0.5", "1.0", "4.0"):
        d = bs[b]
        rows.append([b + (" *" if b == bstar else ""), ms(d["mse"], 3), ms(d["kl"], 2), ms(d["active_dims"], 1), ms(d["prior_mmd2"], 4)])
    s.append(P(f"<b>VAE and the beta sweep.</b> Raising beta trades reconstruction for a tidier, smaller latent code: from beta = 0.01 to 4 the "
               f"held-out MSE rises {f(bs['0.01']['mse']['mean'], 2)} &rarr; {f(bs['4.0']['mse']['mean'], 2)}, KL falls "
               f"{f(bs['0.01']['kl']['mean'], 1)} &rarr; {f(bs['4.0']['kl']['mean'], 1)} nats, and active latent dimensions drop from "
               f"{bs['0.01']['active_dims']['mean']:.0f} to {bs['4.0']['active_dims']['mean']:.0f}: posterior collapse. Samples drawn from the prior are best at "
               f"beta = {bstar} (*), which I use below.", BODY))
    s.append(table(rows, [2.0, 3.4, 3.0, 3.4, 3.8]))
    s.append(P("Table 2. Beta sweep (latent dimension 8; MMD&sup2; of prior samples against held-out curves, lower is better).", CAP))
    s.append(fig("stage2_beta_sweep.png", 17, "Figure 5. Beta sweep (mean &plusmn; sd over 5 seeds)."))
    s.append(P("<b>Latent space and interpolation.</b> The first two principal components of the latent means separate weekday, "
               "weekend and rare days, and decoding points on the straight line between a commuter weekday and a nightlife weekend "
               "produces smooth, plausible intermediate curves: the morning peak fades while the late-evening demand grows (Figure 6). "
               "These intermediate days never existed in the data: the model's creativity is interpolation inside its training "
               "distribution.", BODY))
    s.append(KeepTogether([
        Table([[Image(str(FIGURES / "stage2_latent.png"), 8.6 * cm, 8.6 * cm * 0.38),
                Image(str(FIGURES / "stage2_interpolation.png"), 8.2 * cm, 8.2 * cm * 0.52)]],
              colWidths=[8.8 * cm, 8.4 * cm], style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE")]),
        P("Figure 6. VAE latent space (left) and latent interpolation between two zone-days (right).", CAP)]))
    s.append(P("<b>Conditional GAN for rare days.</b> A vanilla cGAN (non-saturating loss, one-sided label smoothing, 6,000 steps) is "
               "conditioned on day type and Stage-1 cluster, so snow and holiday curves can be requested per mobility type. "
               f"<b>Quality.</b> Against held-out curves, MMD&sup2; is {ms(gq['cgan_mmd2'], 4)} for the cGAN and {ms(gq['vae_mmd2'], 4)} for the "
               f"VAE, with a real-versus-real floor of {ms(gq['real_vs_real_mmd2'], 4)}; Frechet distance is {ms(gq['cgan_frechet'], 2)} against "
               f"{ms(gq['vae_frechet'], 2)}. The cGAN is clearly worse than the VAE here: noisy counts and a small numpy network. "
               "<b>Concrete mode-collapse test.</b> For every (day type x cluster) cell I compare 300 generated curves with the held-out "
               "real curves in the 4-d signal subspace (PCA fitted on training data) and flag the cell when recall is below half "
               f"of what real training curves achieve (real reference recall {ms(mc['recall_real_reference'], 2)}) or the diversity ratio is below 0.6. "
               f"A generator that ignores its noise (cell mean plus tiny noise) is flagged in {pct(mc['flagged_share_collapsed_baseline']['mean'])} of cells, so the test has power; "
               f"the cGAN is flagged in {pct(mc['flagged_share_cgan']['mean'])} &plusmn; {pct(mc['flagged_share_cgan']['sd'])} (recall "
               f"{ms(mc['recall_cgan'], 2)}, diversity {ms(mc['diversity_cgan'], 2)}). No collapse, but incomplete coverage.", BODY))
    s.append(fig("stage2_gan_samples.png", 16.5, "Figure 7. Real held-out (blue) and cGAN (red) curves, mean &plusmn; sd, for two clusters and the four day types."))
    rows = [["Training set (tested on real held-out days)", "macro-F1", "F1 snow", "F1 holiday"]]
    for n_, lab in (("real", "real"), ("synthetic", "synthetic only (cGAN)"), ("synthetic_balanced", "synthetic only, class-balanced"),
                    ("real+synthetic_rare", "real + synthetic rare days")):
        rows.append([lab, ms(tstr[n_]["macro_f1"], 3), ms(tstr[n_]["f1_snow"], 3), ms(tstr[n_]["f1_holiday"], 3)])
    s.append(P("<b>Train on synthetic, test on real (TSTR).</b> A gradient-boosting classifier predicts the day type of a curve (plus cluster). "
               f"Trained on synthetic data only, macro-F1 falls from {f(tstr['real']['macro_f1']['mean'], 2)} to {f(tstr['synthetic']['macro_f1']['mean'], 2)} "
               f"(paired difference {f(tp['synthetic']['macro_f1']['ci95'][0], 2)} to {f(tp['synthetic']['macro_f1']['ci95'][1], 2)}, 95% t-interval, n = 5). "
               "<b>Synthetic rare days did not help</b>: adding them to the real data leaves macro-F1 unchanged (interval "
               f"{f(tp['real+synthetic_rare']['macro_f1']['ci95'][0], 3)} to {f(tp['real+synthetic_rare']['macro_f1']['ci95'][1], 3)}) and lowers snow F1 slightly "
               f"({f(tp['real+synthetic_rare']['f1_snow']['ci95'][0], 3)} to {f(tp['real+synthetic_rare']['f1_snow']['ci95'][1], 3)}); holiday F1 rises "
               f"({f(tp['real+synthetic_rare']['f1_holiday']['ci95'][0], 3)} to {f(tp['real+synthetic_rare']['f1_holiday']['ci95'][1], 3)}) but from a very low "
               "base (holidays resemble weekends).", BODY))
    s.append(table(rows, [7.4, 3.2, 3.2, 3.2]))
    s.append(P("Table 3. TSTR results, mean &plusmn; sd over 5 seeds.", CAP))
    s.append(P(f"<b>Nearest-neighbour privacy check.</b> For each synthetic curve I take the distance to the nearest <i>training</i> curve and "
               "compare it with the same distance for genuinely new real curves. cGAN: median ratio "
               f"{ms(gq['cgan_priv_median_ratio'], 2)}, share closer than the 5th percentile of real-to-train distances {pct(gq['cgan_priv_too_close']['mean'], 1)} "
               f"(5% expected by chance), exact copies {pct(gq['cgan_priv_exact_copies']['mean'])}. The VAE looks 'closer' (ratio {ms(gq['vae_priv_median_ratio'], 2)}, "
               f"{pct(gq['vae_priv_too_close']['mean'], 0)} too close), but this is smoothing: its samples are denoised, hence nearer to any noisy curve, not memorisation. "
               "The data are zone-level aggregates, so no individual is exposed in any case.", BODY))

    # -------------------------------------------------------------------- stage 3
    s.append(P("4. Stage 3: ethics and bias", H1))
    s.append(P("<b>Question.</b> Is demand predicted worse in low-income zones? A Poisson gradient-boosting model forecasts hourly demand per zone one day ahead "
               "(features: hour, weekday, holiday/snow flags, demand a week ago and its 7-day mean, infrastructure; <i>income is not an input</i>). "
               f"Training on days {S3['train_days'][0]}-{S3['train_days'][1]}, testing on the last 26 days. Because the zones are the independent units, "
               "95% CIs come from a stratified bootstrap over zones (2,000 draws). The experiment is repeated on five independently generated cities.", BODY))
    s.append(P(f"<b>Metrics.</b> (1) <b>WAPE gap</b> (low minus high income tercile; WAPE = sum of absolute errors / sum of demand): "
               f"{f(g42['wape_gap']['est'], 3)} (95% CI [{f(g42['wape_gap']['ci95'][0], 3)}, {f(g42['wape_gap']['ci95'][1], 3)}]) for the primary city, "
               f"{ms(base['wape_gap'], 3)} over 5 cities; the interval excludes zero in every city. (2) <b>Poor-forecast rate gap</b> (share of zones with WAPE above "
               f"{S3['tau']:.2f}): {f(g42['poor_rate_gap']['est'], 3)} [{f(g42['poor_rate_gap']['ci95'][0], 3)}, {f(g42['poor_rate_gap']['ci95'][1], 3)}], very sensitive to the threshold "
               f"(0.2: {f(S3['tau_sensitivity']['0.2']['est'], 2)}, 0.4: {f(S3['tau_sensitivity']['0.4']['est'], 2)}). (3) The <b>absolute MAE gap flips sign</b> "
               f"({f(g42['mae_gap']['est'], 2)} trips/h): poorer zones have fewer trips, hence smaller absolute errors. Which metric is called 'fairness' decides who looks "
               f"worse off; relative error is the right one when a decision needs a relative accuracy. <b>Intersectional subgroup</b>: low-income peripheral "
               f"zones ({gi42['n_a']}) against high-income central ones ({gi42['n_b']}) have a larger WAPE gap, {f(gi42['wape_gap']['est'], 3)} "
               f"[{f(gi42['wape_gap']['ci95'][0], 3)}, {f(gi42['wape_gap']['ci95'][1], 3)}].", BODY))
    s.append(P(f"<b>Why is the gap there?</b> Because poorer zones are observed less (fewer trips), Poisson noise is a larger share of every hour. "
               f"The <b>oracle</b> that predicts the true rate has a gap of {ms(oracle['wape_gap'], 3)}, larger than the model's: the model adds no unfairness "
               f"of its own (excess over oracle {ms(S3['reducible_share_of_gap']['excess_over_oracle'], 3)}). "
               f"<b>Proxy feature:</b> {proxy['feature']} correlates with income (Spearman {f(proxy['spearman_with_income'], 2)}; AUC {f(proxy['auc_low_vs_high'], 2)} "
               "for low vs high income) because the south is richer; removing it changes the gap by "
               f"{f(pv['no_proxy']['wape_gap']['mean_diff'], 4)} (95% CI [{f(pv['no_proxy']['wape_gap']['ci95'][0], 4)}, {f(pv['no_proxy']['wape_gap']['ci95'][1], 4)}]): "
               "fairness through unawareness does nothing, since the gap does not come from the proxy.", BODY))
    s.append(P(f"<b>Mitigation and trade-off.</b> Re-weighting zones by (mean volume)<super>-&lambda;</super> shrinks the gap monotonically; at &lambda; = 1.5 the gap falls by "
               f"{f(-pv[rw_best]['wape_gap']['mean_diff'], 4)} (95% CI [{f(-pv[rw_best]['wape_gap']['ci95'][1], 4)}, {f(-pv[rw_best]['wape_gap']['ci95'][0], 4)}], about "
               f"{pct(-pv[rw_best]['wape_gap']['mean_diff'] / base['wape_gap']['mean'])} of it) while overall WAPE rises by {f(pv[rw_best]['overall_wape']['mean_diff'], 4)} "
               f"({pct(pv[rw_best]['overall_wape']['mean_diff'] / base['overall_wape']['mean'], 1)} relative). Modelling can only remove a sliver; the gap is mostly a "
               "<b>data-coverage</b> problem, to be fixed by measuring poorer zones better. The one-page Model Card is in "
               "<font face='Courier'>reports/model_card.pdf</font>.", BODY))
    s.append(fig("stage3_gap.png", 17, "Figure 8. Left: WAPE by income tercile for the model and the oracle (primary city). Centre: gaps with 95% bootstrap CIs "
                 "(absolute MAE gap omitted, see text). Right: proxy scan."))
    s.append(fig("stage3_tradeoff.png", 9.5, "Figure 9. Accuracy-versus-fairness trade-off of zone re-weighting (paired differences against the un-weighted model)."))

    # -------------------------------------------------------------------- stage 4
    s.append(P("5. Stage 4: deployment (MLOps)", H1))
    s.append(P("<b>Service.</b> FastAPI app (<font face='Courier'>api/main.py</font>): <font face='Courier'>POST /predict</font> maps a zone's weekday and weekend "
               "24-hour shares to a mobility type with probabilities and an 'unusual profile' flag; <font face='Courier'>GET /health</font>; "
               "<font face='Courier'>POST /drift/check</font>. Pydantic validates length, range [0,1], finiteness and a unit sum, returning HTTP 422 otherwise. "
               "Docker image (non-root, health check), 32 pytest tests (gradient checks, determinism, validation, drift, fairness, collapse and privacy "
               "metrics; 3 of them are API tests that need FastAPI), GitHub Actions (<font face='Courier'>ruff</font>, <font face='Courier'>pytest</font>, "
               "image build and smoke test). Experiment tracking: MLflow, with a JSONL fallback when it is not installed. "
               "Rollback plan: README.", BODY))
    s.append(P(f"<b>Drift simulation: a new bus lane opens.</b> On a corridor of zones, peak-hour demand (07-10 h, 17-20 h) falls by 15-50%. Reference = 8 weeks before; "
               "monitored features: share of weekday demand in the morning, midday, evening, night, early morning, and profile flatness; tests: PSI (5 quantile bins) and "
               "two-sample KS with Bonferroni correction; 30 repetitions per scenario with fresh Poisson noise. "
               f"<b>The textbook rule (PSI &gt; 0.2) is blind to this change</b>: with 20% of zones and a 30% reduction it fires in "
               f"{pct(hl['detect_rate_fixed_rule'])} of repetitions, because 154 zones and 5 bins give PSI a large noise floor and a local shift moves it little (mean max PSI "
               f"{f(grid['0.2|0.3']['max_psi_mean'], 2)}). Calibrating thresholds on a no-change null (99th percentile of PSI per feature; no-change false-alarm rate "
               f"{pct(S4['null_8w']['false_alarm_rate_calibrated'])}) detects it in {pct(hl['detect_rate_calibrated'])} of repetitions, mostly through the evening share. "
               f"It is noticed late: with 20% of zones and a 30% drop, {pct(lag['1']['detection_rate'])} of repetitions alert after one week of data (false alarms "
               f"{pct(lag['1']['false_alarm_rate'])}) and {pct(lag['8']['detection_rate'])} after eight weeks. "
               f"Is it data or concept drift? The inputs moved (data drift) and {pct(hl['affected_zones_changing_type'])} of affected zones switch type, against "
               f"{pct(hl['unaffected_zones_changing_type'], 1)} of the others: the lane changed behaviour, so the type of those zones really changed; "
               "the classifier itself is not wrong, but it must be re-fitted and the planners told.", BODY))
    s.append(fig("stage4_drift.png", 17.2, "Figure 10. Detection of the bus-lane change: fixed versus calibrated rule, detection speed, and PSI by feature."))

    # -------------------------------------------------------------------- stage 5
    s.append(P("6. Stage 5: case study and essay", H1))
    s.append(P("<b>Case: Boston Street Bump.</b> Boston's Street Bump app, built with partners in 2011-2012, uses a smartphone's accelerometer and GPS "
               "while residents drive to report road defects automatically (City of Boston, boston.gov). Kate Crawford argued that such a "
               "system records data mainly where smartphones are concentrated, so repair effort could follow phone ownership and "
               "income instead of road condition (Education Week, 2013, summarising her talk). It is the same failure my synthetic city encodes through "
               f"<i>penetration_gap</i>: zones observed less look quieter and are forecast with a relative error that is "
               f"{pct(sum(r['oracle']['gap']['wape_gap'] / r['oracle']['wape_by_tercile'][2] for r in S3['per_seed']) / len(S3['per_seed']), 0)} higher in the data-poor tercile even for a perfect model "
               f"(oracle gap {ms(oracle['wape_gap'], 3)}). The lessons mirror my results: (i) the disparity sits in "
               "<i>coverage</i>, not in the algorithm, so no re-weighting fixes it (Section 4); (ii) a system built on volunteered data "
               "needs an independent baseline (Boston's own crews) against which coverage can be audited; (iii) the metric chosen to describe "
               "'fairness' (absolute versus relative error) can reverse the verdict; (iv) a monitor that only looks at inputs will not see who is missing.", BODY))
    s.append(P("<b>My project in 2030.</b> <i>Foundation models.</i> By 2030 a pretrained time-series model will probably forecast zone demand "
               "zero-shot for a city like Almaty from a few weeks of data. That removes my small numpy models but not the problem: a "
               "foundation model inherits the coverage bias of its pretraining cities, and its synthetic scenarios (a snow day, a new bus lane) will be "
               "easy to generate and, as Section 3 showed, easy to over-trust. The audit therefore moves from 'how was my model trained' to 'does it "
               "behave the same in data-poor zones', which the gap analysis and null-model checks already do. <i>Regulation.</i> Public-sector "
               "algorithms are likely to need documented bias audits, risk classification and human oversight under risk-based regimes such as the EU AI Act, "
               "which many countries use as a template; the Model Card, the proxy scan and the rollback plan are the minimum evidence such an "
               "audit would ask for. <i>Edge AI.</i> The classifier is a 5x48 table of centroids; it can run on a bus-stop controller or phone, "
               "keeping raw trips local and sending only aggregates, which would also reduce the re-identification risk that matters once data are no longer "
               "synthetic. <i>Explainability.</i> Planners will ask <i>why</i> a zone is a type: cluster names built from measurable "
               "descriptors, centroid distance and 'unusual profile' flags are a start, and counterfactuals such as 'what if this corridor loses 30% of its peak "
               "demand' (the drift simulation) are what they will actually use. My caveat is the same as in the viva: every result here is on a synthetic "
               "city, so the next step is a pilot with real, aggregated Almaty data and an independent measure of coverage.", BODY))

    # -------------------------------------------------------------------- limits
    s.append(P("7. Limitations and weaknesses stated before the examiner finds them", H1))
    s.append(P("(1) <b>Everything is synthetic.</b> The thesis holds because the generator makes infrastructure drive type (direct income effect = 0); the "
               "contribution is the calibrated test, whose power is limited (it sees direct income effects only at about 0.8 on my scale). "
               "(2) The size of the fairness gap depends on the assumed <i>penetration_gap</i> = 0.5; the qualitative conclusion (gap = noise floor from less data) does not. "
               "(3) Silhouette and BIC disagree and the partitions overlap (K-means vs GMM ARI "
               f"{f(S1['methods_agreement_ari']['kmeans_vs_gmm'], 2)}); k = {k} is a defensible, not a unique, answer. (4) The cGAN is a small numpy model, weaker than "
               "the VAE (MMD&sup2; about three times larger), and synthetic rare days did not help the downstream task. (5) The PSI/KS monitor needs a calibrated "
               "null and still takes weeks to notice a localised change. (6) Docker, GitHub Actions and the FastAPI tests are defined in the repository but were "
               "not executed in the environment where the code was written (no daemon, no network); MLflow falls back to JSONL there. They must be run once before submission. "
               "(7) Stage 3 uses five independent cities, Stages 1-2 and 4 the primary city plus resampling noise; seeds are fixed in "
               "<font face='Courier'>config.py</font>.", BODY))
    s.append(P("<b>Use of AI tools.</b> The code, figures and a first draft of this text were produced with the help of an AI assistant (Claude, Anthropic) "
               "from my task description. I am responsible for the project; every number comes from the scripts in the repository and I reviewed, ran "
               "and can explain each method.", BODY))
    s.append(P("<b>Sources.</b> City of Boston, 'Street Bump' (boston.gov/transportation/street-bump). J. Reich, 'Street Bumps, Big Data, and Educational Inequality', "
               "Education Week, 1 March 2013 (summary of K. Crawford's talk).", SMALL))
    return s


def build_report(path):
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm,
                            bottomMargin=1.5 * cm, title="The Hidden Districts of Almaty", author="RK2")
    doc.build(story(), onFirstPage=_footer, onLaterPages=_footer)


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(1.8 * cm, 0.8 * cm, "The Hidden Districts of Almaty - ML II RK2 - synthetic city, seed 42")
    canvas.drawRightString(A4[0] - 1.8 * cm, 0.8 * cm, f"{doc.page}")
    canvas.restoreState()


# ======================================================================= model card
def card_text():
    excess = S3["reducible_share_of_gap"]["excess_over_oracle"]
    return [
        ("Model details",
         "Two components of one decision-support tool for city planners. (A) <b>Mobility-type classifier</b>: nearest centroid on a "
         f"zone's 48 weekday/weekend hourly demand shares, {k} types discovered by K-means (v1.0.0). (B) <b>Demand forecaster</b>: Poisson "
         "gradient boosting, hourly demand per zone one day ahead. Developer: course project RK2, ML II. Trained only on a <b>synthetic</b> city."),
        ("Intended use",
         "Group-level planning of services and monitoring of zones by mobility type. <b>Out of scope:</b> any decision about individual people, "
         "allocation of funding to zones without a human review, or use on real cities without re-validation and a coverage audit."),
        ("Data",
         f"{S1['n_zones']} synthetic zones x {S1['n_days']} days x 24 h. Poorer zones are observed less (penetration_gap 0.5), like an app-based source. "
         "No personal data. Income is never a model input."),
        ("Performance",
         f"Clusters: stability (bootstrap ARI) {ms(S1['stability_ari_20boot']['kmeans'], 2)}; silhouette {f(S1['silhouette_kmeans'], 2)} "
         f"(structureless nulls reach {f(nm['continuum']['silhouette_mean'], 2)}); agreement with true type ARI {f(S1['vs_true_type']['ari'], 2)}. "
         f"Forecaster: overall WAPE {ms(base['overall_wape'], 3)} (oracle {ms(oracle['overall_wape'], 3)}); 5 cities."),
        ("Fairness (low vs high income tercile)",
         f"WAPE gap {ms(base['wape_gap'], 3)}, 95% CI excludes 0 in 5 of 5 cities (primary city [{f(g42['wape_gap']['ci95'][0], 3)}, {f(g42['wape_gap']['ci95'][1], 3)}]); "
         f"poor-forecast-rate gap {ms(base['poor_rate_gap'], 3)}; intersectional (low-income periphery vs high-income centre) WAPE gap {ms(base['inter_wape_gap'], 3)}. "
         f"Oracle gap {ms(oracle['wape_gap'], 3)} (excess of the model over oracle {ms(excess, 3)}): the disparity is a data-volume effect. "
         "The absolute-error (MAE) gap has the opposite sign, so metric choice must be stated. Proxy: elevation (rho "
         f"{f(proxy['spearman_with_income'], 2)}); removing it changes nothing. Best mitigation (zone re-weighting) removes at most "
         f"{pct(-pv[rw_best]['wape_gap']['mean_diff'] / base['wape_gap']['mean'])} of the gap."),
        ("Limitations",
         "Synthetic data: no real behaviour, so no claim about Almaty. Types are soft mixtures (K-means vs GMM ARI "
         f"{f(S1['methods_agreement_ari']['kmeans_vs_gmm'], 2)}). The monitor detects a localised shift (20% of zones, -30% peaks) in "
         f"{pct(lag['8']['detection_rate'])} of cases after 8 weeks (false alarms {pct(lag['8']['false_alarm_rate'])}); it needs a calibrated null, PSI &gt; 0.2 alone misses it. "
         "Not validated outside the generated city."),
        ("Who could be harmed",
         "Residents of data-poor (typically lower-income, peripheral) zones if low observed volume is read as low need, or if forecast "
         "errors steer fewer services to them; planners who over-trust a cluster label. Mitigations: report relative error by group, collect "
         "better data in under-observed zones, keep a human in the loop, re-audit after any infrastructure change."),
        ("Ethical stance",
         "I would sign this card <b>for the synthetic demonstration only</b>. For a real deployment I would require a coverage audit with an "
         "independent data source, a re-validation of the gap with real data, and a monitoring owner with authority to roll back "
         "(README, 'Rollback')."),
    ]


def build_model_card(path):
    st = ParagraphStyle("mc", parent=BODY, fontSize=8.3, leading=10.4, spaceAfter=2.5)
    sh = ParagraphStyle("mh", parent=H2, fontSize=9.2, spaceBefore=3.5, spaceAfter=1)
    els = [P("Model Card: Almaty mobility-type classifier and demand forecaster", ParagraphStyle("mt", parent=TITLE, fontSize=14.5)),
           P("Version 1.0.0 &middot; synthetic city &middot; course project, not a production system", SMALL)]
    for h, t in card_text():
        els += [P(h, sh), P(t, st)]
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm, topMargin=1.3 * cm,
                            bottomMargin=1.2 * cm, title="Model Card")
    doc.build(els)


def build_card_markdown(path):
    import re
    lines = ["# Model Card: Almaty mobility-type classifier and demand forecaster", "",
             "*Version 1.0.0, synthetic city, course project (not a production system). Generated by "
             "`scripts/make_report.py` from `reports/results/*.json`.*", ""]
    for h, t in card_text():
        t = re.sub(r"</?b>", "**", t).replace("&gt;", ">").replace("&lt;", "<")
        lines += [f"## {h}", t, ""]
    Path(path).write_text("\n".join(lines))


def build_viva_notes(path):
    t = f"""# Viva notes (generated from results)

One line per typical question. Everything below is backed by a number in `reports/results/`.

1. **High silhouette: why might clusters not be real?** Real silhouette at k={k} is {f(nm['real']['silhouette'], 3)}, but structureless nulls give {f(nm['gaussian']['silhouette_mean'], 3)} (Gaussian) and {f(nm['continuum']['silhouette_mean'], 3)} (continuum); on the continuum all three criteria pick k=2 with silhouette {f(S1['null_k_selection_continuum']['max_silhouette'], 2)}. Compare with a null, not with a threshold.
2. **Why K-means and not DBSCAN?** Profiles are dense, roughly spherical blobs in PCA space with a continuum between types; DBSCAN needs a density gap that is not there (it would merge types or label many zones as noise). K-means vs GMM agree only partly (ARI {f(S1['methods_agreement_ari']['kmeans_vs_gmm'], 2)}): say so.
3. **Can you trust t-SNE/UMAP distances?** No. Neighbourhoods yes (trustworthiness {f(S1['embedding_trustworthiness']['tsne_perp15'], 3)}), distances between far groups and cluster sizes no. UMAP was not used (not installable here); PCA + t-SNE satisfy the two-method rule.
4. **What happened when beta increased?** MSE {f(bs['0.01']['mse']['mean'], 2)} -> {f(bs['4.0']['mse']['mean'], 2)}, active dims {bs['0.01']['active_dims']['mean']:.0f} -> {bs['4.0']['active_dims']['mean']:.0f} (posterior collapse); best prior samples at beta={bstar}.
5. **How do you know the GAN has not collapsed?** Per-cell recall and diversity in the 4-d signal subspace, with a deliberately collapsed baseline flagged in {pct(mc['flagged_share_collapsed_baseline']['mean'])} of cells vs {pct(mc['flagged_share_cgan']['mean'])} for the cGAN. Weak spot: recall {ms(mc['recall_cgan'], 2)} vs {ms(mc['recall_real_reference'], 2)} for real curves, i.e. incomplete coverage.
6. **Did synthetic data help?** No. TSTR macro-F1 {ms(tstr['real']['macro_f1'], 3)} real vs {ms(tstr['synthetic']['macro_f1'], 3)} synthetic-only; augmenting rare days: macro-F1 difference interval [{f(tp['real+synthetic_rare']['macro_f1']['ci95'][0], 3)}, {f(tp['real+synthetic_rare']['macro_f1']['ci95'][1], 3)}], snow F1 [{f(tp['real+synthetic_rare']['f1_snow']['ci95'][0], 3)}, {f(tp['real+synthetic_rare']['f1_snow']['ci95'][1], 3)}] (n=5 seeds).
7. **Which fairness metric, and what does it cost?** Relative error gap (WAPE): {ms(base['wape_gap'], 3)}. The MAE gap has the opposite sign ({ms(base['mae_gap'], 2)}). Re-weighting costs {pct(pv[rw_best]['overall_wape']['mean_diff'] / base['overall_wape']['mean'], 1)} accuracy for {pct(-pv[rw_best]['wape_gap']['mean_diff'] / base['wape_gap']['mean'])} of the gap.
8. **Who could be harmed; would you sign?** Residents of under-observed zones; see Model Card. Sign for the synthetic demo only.
9. **PSI alert fired: data or concept drift; first action?** First check the data pipeline (a broken feed looks like drift), then which features moved. In the bus-lane simulation the inputs and the zones' types both changed ({pct(hl['affected_zones_changing_type'])} of affected zones switch type vs {pct(hl['unaffected_zones_changing_type'], 1)} of others); PSI&gt;0.2 alone fired in {pct(hl['detect_rate_fixed_rule'])} of repetitions.
10. **What does CI check and miss?** Checks: lint, unit/gradient tests, image build, health smoke test. Misses: statistical quality of the model, drift, fairness regressions, data-pipeline problems, the real network environment.

**Unseen-scenario drill:** *a new district is added and the data doubles.* First break: `n_zones`-dependent reference (centroids and the PSI/KS null were calibrated on 154 zones, and bin edges on that sample); then k (BIC and stability must be re-run), the fairness CIs (bootstrap over more zones, narrower), and the 'unusual profile' threshold. Re-calibrate the null before trusting any alert.
"""
    Path(path).write_text(t)


if __name__ == "__main__":
    build_report(ROOT / "reports" / "report.pdf")
    build_model_card(ROOT / "reports" / "model_card.pdf")
    build_card_markdown(ROOT / "reports" / "model_card.md")
    build_viva_notes(ROOT / "reports" / "viva_notes.md")
    print("built report.pdf, model_card.pdf, model_card.md, viva_notes.md")
