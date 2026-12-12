# Viva notes (generated from results)

One line per typical question. Everything below is backed by a number in `reports/results/`.

1. **High silhouette: why might clusters not be real?** Real silhouette at k=5 is 0.437, but structureless nulls give 0.286 (Gaussian) and 0.301 (continuum); on the continuum all three criteria pick k=2 with silhouette 0.41. Compare with a null, not with a threshold.
2. **Why K-means and not DBSCAN?** Profiles are dense, roughly spherical blobs in PCA space with a continuum between types; DBSCAN needs a density gap that is not there (it would merge types or label many zones as noise). K-means vs GMM agree only partly (ARI 0.55): say so.
3. **Can you trust t-SNE/UMAP distances?** No. Neighbourhoods yes (trustworthiness 0.981), distances between far groups and cluster sizes no. UMAP was not used (not installable here); PCA + t-SNE satisfy the two-method rule.
4. **What happened when beta increased?** MSE 0.20 -> 0.64, active dims 8 -> 2 (posterior collapse); best prior samples at beta=0.1.
5. **How do you know the GAN has not collapsed?** Per-cell recall and diversity in the 4-d signal subspace, with a deliberately collapsed baseline flagged in 100% of cells vs 10% for the cGAN. Weak spot: recall 0.64 ± 0.06 vs 0.93 ± 0.01 for real curves, i.e. incomplete coverage.
6. **Did synthetic data help?** No. TSTR macro-F1 0.548 ± 0.014 real vs 0.400 ± 0.025 synthetic-only; augmenting rare days: macro-F1 difference interval [-0.018, 0.007], snow F1 [-0.065, -0.016] (n=5 seeds).
7. **Which fairness metric, and what does it cost?** Relative error gap (WAPE): 0.026 ± 0.009. The MAE gap has the opposite sign (-0.67 ± 0.25). Re-weighting costs 0.5% accuracy for 14% of the gap.
8. **Who could be harmed; would you sign?** Residents of under-observed zones; see Model Card. Sign for the synthetic demo only.
9. **PSI alert fired: data or concept drift; first action?** First check the data pipeline (a broken feed looks like drift), then which features moved. In the bus-lane simulation the inputs and the zones' types both changed (36% of affected zones switch type vs 0.7% of others); PSI&gt;0.2 alone fired in 0% of repetitions.
10. **What does CI check and miss?** Checks: lint, unit/gradient tests, image build, health smoke test. Misses: statistical quality of the model, drift, fairness regressions, data-pipeline problems, the real network environment.

**Unseen-scenario drill:** *a new district is added and the data doubles.* First break: `n_zones`-dependent reference (centroids and the PSI/KS null were calibrated on 154 zones, and bin edges on that sample); then k (BIC and stability must be re-run), the fairness CIs (bootstrap over more zones, narrower), and the 'unusual profile' threshold. Re-calibrate the null before trusting any alert.
