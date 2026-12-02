# Preregistration (OSF Preregistration template): Geometric predictors of heterogeneous model merging (mean-width expansion Δw and tidal stripping)


> Paper 1 is a protocol paper written prior to data collection. It contains no empirical results (no result tables, no estimated ρ or p-values). The confirmatory script `user_cnn_fusion_v13.py` has not been run on real CIFAR-10: there is no `results_v13/` output.

---

## 1. Study information

**Title.** Probing geometric predictors of heterogeneous model merging: a preregistered test of Gaussian mean-width expansion and tidal stripping.

**Author.** Jan Knochenhauer (independent researcher; Dipl.-Wirt.-Inf.).

**Companion work.** This is paper 1, implemented by `user_cnn_fusion_v13.py`. Paper 2 (“Does merge consensus know what the merged model does not know?”, script `user_cnn_consensus_v14.py`) reuses the same merging pipeline and is preregistered separately.

**Description.** Parameter-free merging of independently trained networks with heterogeneous layer widths, in the style of OTFusion, often loses accuracy even when the pairwise transport cost looks moderate. I test whether two geometric quantities, computed from channel activations on a held-out calibration batch, predict that loss beyond width difference and optimal-transport cost:

- the Gaussian mean-width expansion Δw of the union of the two active channel sets;
- the tidal-stripping rate τ, the expected directional protrusion of the satellite hull beyond the host hull, normalized by the host scale.

Because ReLU activations lie in the positive orthant, I compare uncentered embeddings with per-channel centered embeddings, and I evaluate the merge both raw and after sequential multiplicative REPAIR. A single confirmatory primary test is locked in the script before execution. All other planned tests form one exploratory family.

**Hypotheses:**

| ID | Role | Claim |
|---|---|---|
| H1 | Descriptive contrast (not a formal test of a difference) | In the uncentered orthant, the shared spherical-cap direction compresses Δw^uncent and masks its relationship with merging error. After per-channel centering, a substantially stronger positive partial correlation with accuracy drop is expected than in the uncentered setting. The script reports both ρ values side by side and does not test ρ_cent − ρ_uncent. |
| H2 | Confirmatory primary test (family of size 1) | Even after controlling for `width_diff` and the uncentered conv3 transport cost L_{OT,3}^{uncent}, a positive partial correlation ρ(Δw^{cent}_{conv3}, Drop_Host^{raw} | width_diff, L_{OT,3}^{uncent}) > 0 is expected on the raw merge (no REPAIR). This is the locked `PRIMARY_TEST = ("cent", "conv3", "no_repair", "drop_vs_host")`. H2 is supported if ρ > 0 and the two-sided Mantel p is < α = 0.05. Holm within a one-test family coincides with the unadjusted p (`p_mantel_unadjusted`). |
| H3 | Exploratory mechanism test (inside the exploratory set, not a confirmatory family) | REPAIR is expected to reduce absolute accuracy loss by restoring activation variance, but cannot revive dead channels. `mechanism_newly_dead_cent_mean` and `mechanism_newly_dead_cent_conv3` correlate, respectively, the layer-mean and the conv3 centered Δw with the three-layer mean newly-dead rate. They are Holm-adjusted only within the exploratory set at α = 0.05, are hypothesis-generating, and do not affect H2. A positive partial correlation is expected. |

---

## 2. Design plan

**Study type.** A computational experiment with no human participants.

**Blinding.** Not applicable. The analysis code is fixed in advance: `user_cnn_fusion_v13.py`, with its SHA-256 recorded at registration.

**Design.** An observational pairwise design. All 66 unordered pairs are built from the same 12 base models, so pairwise observations are not independent. The inferential unit in the Mantel test is the set of M = 12 model nodes, not the 66 pairs treated as i.i.d. Even after controlling for `width_diff` and L_OT, a significant partial correlation is evidence of consistency with the proposed geometric mechanism, not a causal proof (as stated in the paper's limitations).

**Pipeline** (exactly as in `user_cnn_fusion_v13.py`):

- **Architecture.** Bias-free 3-block WidthScalableCNN: conv1 → ReLU → 2×2 max-pool, conv2 → ReLU → 2×2 max-pool, conv3 → ReLU → global average pooling, then a bias-free linear classifier. Base widths at multiplier 1.0 are (32, 64, 128); at w ∈ {0.50, 0.75, 1.00, 1.50} the channel counts are (16, 32, 64), (24, 48, 96), (32, 64, 128) and (48, 96, 192).
- **Models.** 12 networks: the four width multipliers above, with three initialization seeds each: (0.50; 11, 12, 13), (0.75; 21, 22, 23), (1.00; 31, 32, 33), (1.50; 41, 42, 43). Training: 18 epochs, AdamW (lr = 2×10^{-3}, weight decay = 10^{-4}), CosineAnnealingLR with T_max = 18, batch size 128, RandomCrop(32, padding=4) and RandomHorizontalFlip, CIFAR-10 normalization (mean 0.4914, 0.4822, 0.4465; std 0.2470, 0.2435, 0.2616). On CUDA, training uses `torch.autocast` with bfloat16; evaluation is in fp32.
- **Pairs.** All \(\binom{12}{2} = 66\) unordered pairs. The host A is the wider model (w_A ≥ w_B). On equal width, the host is the model with the lower index in the zoo list.
- **Splits.** Training on CIFAR-10 training indices 0…44999 (augmented). Activation extraction, OT, geometry and REPAIR calibration on indices 45000…45511 (N = 512, unaugmented). Evaluation on the standard CIFAR-10 test set (10 000 images).
- **Embeddings.** For each layer, the channel vector is the GAP activation over the 512 calibration images. Uncentered: v = a / ‖a‖_2. Centered: subtract the per-channel mean, then L2-normalize. Channels with norm ≤ ε = 10^{-8} are dead or constant and are excluded from geometry and transport via an activity mask. Mean width of an empty set is 0; tidal stripping is 0 if the satellite set is empty and NaN if the host set is empty.
- **Gaussian mean width.** w(K) = E_{u ∼ N(0, I_N)}[sup_{v ∈ K} ⟨u, v⟩], estimated with D = 2000 fixed Gaussian directions (NumPy Generator seed 12345). Expansion: Δw(V_A, V_B) = w(V_A ∪ V_B) − ½(w(V_A) + w(V_B)). Layer-mean Δw and τ are the nan-means of the three layers.
- **Tidal-stripping rate.** τ = E[max(0, h_{sat}(u) − h_{host}(u))] / (E[|h_{host}(u)|] + ε), with ε = 10^{-12}, using the same 2000 directions.
- **OT plan used for merging and for L_OT.** Computed on uncentered, L2-normalized GAP activations of active channels. Cost C_{ij} = max(0, 2 − 2⟨v_{A,i}, v_{B,j}⟩). Log-domain Sinkhorn with regularization λ = 0.05 (a Sinkhorn setting from the OTFusion ablations; their main experiments use exact EMD), uniform marginals, max_iter = 1000, tol = 10^{-7}. The coupling T is row-normalized to P_act = n_A · T and embedded into the full C_A × C_B matrix; dead host rows stay 0. If the satellite layer is completely dead while the host has active rows, those rows receive uniform weight 1/C_B and the OT cost is NaN.
- **Merge.** 50/50 soft OT merge (α = 0.5): W_merged^{(l)} = (1−α) W_A^{(l)} + α (P^{(l)} W_B^{(l)} (P^{(l−1)})^⊤) for l ∈ {1, 2, 3}, and W_merged^{fc} = (1−α) W_A^{fc} + α (W_B^{fc} (P^{(3)})^⊤).
- **REPAIR and newly-dead rate.** Before rescaling, pre-GAP channel standard deviations (std over batch, height and width) are compared on the raw merge and the host, with ε_std = 10^{-6}. The newly-dead rate of a layer is the fraction of host channels that are alive in the host (σ > ε_std) and dead in the raw merge (σ ≤ ε_std). The pair-level rate is the nan-mean of the three layers. Then, sequentially from conv1 to conv3, currently alive channels are multiplicatively rescaled so that their pre-GAP std matches σ_target = (1−α) σ_A + α (P σ_B), with the scale clipped to [0.1, 10.0].
- **Outcomes.** Drop_Host = Acc_host − Acc_merged, in percentage points (accuracy is reported in percent). Drop_Mean uses the mean of host and satellite accuracies instead of the host. Both are recorded for the raw merge and the REPAIR merge.
- **Subsampling control (metrics only, not a separate merge).** On conv3, over R = 20 repeats, k = min(32, |I_A|, |I_B|) channels are drawn without replacement from the intersection of the uncentered and centered activity masks, so that Δw_3^{cent} and L_{OT,3}^{uncent} are evaluated on the same channel subsets. The pair-level values are the nan-means over repeats. The per-pair RNG seed is 2026 + i·100 + j.

---

## 3. Sampling plan

**Existing data.** No confirmatory data for this design have been collected. The protocol paper contains no results. `user_cnn_fusion_v13.py` has not written a `results_v13/` directory.

**Data collection procedures.** The confirmatory run is `python user_cnn_fusion_v13.py` (defaults), on an NVIDIA RTX 5080 (CUDA). If CUDA is available, the script sets `torch.backends.cudnn.benchmark = True` and has no `--deterministic` flag, so GPU training is not bit-exact. A later rerun on an AMD R9700 via ROCm would use the same `cuda` device path if exposed as such. Training seeds, direction seed, Mantel seed and subsample seeds are fixed in the script and will not be changed after registration.

**Sample size.** M = 12 independently trained models and 66 pairs, as specified above. This sample size is fixed by the design, not by a power analysis. The paper notes that the Mantel test's effective sample unit is the 12 nodes, which limits power under Holm–Bonferroni.

---

## 4. Variables

**Predictors (pair-level).**

- Δw^{cent} and Δw^{uncent}, as a three-layer nan-mean and per layer (conv1, conv2, conv3).
- Δw_3^{cent} after the k = 32 subsampling control.
- Tidal-stripping rate τ, centered and uncentered, as a three-layer nan-mean and per layer.

**Covariates in the partial correlations.**

- `width_diff` = |w_A − w_B|.
- L_OT: either the three-layer nan-mean (`ot_cost`) or the layer-matched cost (`ot_conv1` / `ot_conv2` / `ot_conv3`), or the subsampled conv3 cost for the subsampling control.

**Outcomes.**

- `drop_vs_host_raw` and `drop_vs_host_repair`.
- `drop_vs_mean_raw` and `drop_vs_mean_repair` (alternative target; one exploratory test).
- `newly_dead_rate` (layer-wise and mean), measured on the raw merge before REPAIR rescaling.

**Orientation.** H2 and H3 predict ρ > 0 (larger geometric incompatibility, larger host drop or larger newly-dead rate). The script's Mantel p-value is two-sided in |ρ|; the decision rule for H2 additionally requires the observed sign to be positive (Section 6).

**Baselines recorded for orientation, not placed in the confirmatory or exploratory families** (script comment: raw correlations for context; no BH/Holm adjustment):

- Mantel test of mean L_OT vs. `drop_vs_host_raw` (no covariates).
- Mantel test of L_OT on conv3 vs. `drop_vs_host_raw` (no covariates).
- Mantel test of the collinearity between layer-mean Δw^{cent} and layer-mean τ^{cent} (no covariates).

---

## 5. Analysis plan

**Test statistic.** Partial Spearman rank correlation ρ(X, Y | Z), computed as the Pearson correlation of OLS rank residuals of X and Y after regressing out an intercept and the rank-transformed covariates Z.

**Null distribution.** A Monte Carlo network/Mantel permutation test (Mantel, 1967). Only the M = 12 nodes of the target Y are permuted; X and Z stay fixed. Default: n_perm = 10 000, generator seed 999 (a Monte Carlo approximation to the 12! node permutations). Pairs with a non-finite X, Y or covariate are dropped by a joint validity mask before the test. A permutation is skipped if it maps a NaN Y entry onto an evaluated pair. If fewer than max(4, number of covariates + 3) valid pairs remain, or if the observed ρ is non-finite, the test returns (NaN, NaN). If no valid permutation remains, ρ is returned and p is NaN. The p-value is (exceed_count + 1) / (valid_perms + 1), where a permutation counts as an exceedance when |ρ_perm| ≥ |ρ_obs|. This is a two-sided p-value.

**Confirmatory primary test (H2), locked in code as `PRIMARY_TEST = ("cent", "conv3", "no_repair", "drop_vs_host")` and asserted at runtime.**

- X = Δw^{cent} on conv3 (`mw_cent_conv3`)
- Y = `drop_vs_host_raw`
- Z = [`width_diff`, L_OT on conv3]
- The p-value is reported unadjusted (`p_mantel_unadjusted`). This is the sole confirmatory test (a Holm family of size 1), so the Holm-adjusted p coincides with this unadjusted p. H2 is supported if ρ > 0 and this two-sided p is strictly less than α = 0.05.

Paper 1 and v13 now state the same locked primary specification (centered Δw on conv3, raw merge, covariates `width_diff` and uncentered L_OT on conv3).

**Exploratory family (15 tests).** The registered decision correction is Holm–Bonferroni within this set only, at α = 0.05 (FWER, step-down, clipped to [0, 1]). The script already computes this and writes it as `p_holm` (there is no field named `p_holm_within_exploratory` in v13; that name is from v14). It also computes Benjamini–Hochberg FDR (`p_bh_fdr`, step-up, clipped to [0, 1]) for orientation; BH is not part of the decision rule. NaN p-values are ignored; the family size m used in the adjustment is the number of finite p-values, which is 15 if all tests return a p-value. These tests are labelled hypothesis-generating and do not affect the confirmatory decision for H2. The 15 pre-specified tests are:

1. `2x2_uncent_no_repair_mean` — Δw^{uncent} (layer mean) vs. host drop, raw merge; covariates width_diff, mean L_OT
2. `2x2_uncent_with_repair_mean` — same predictors vs. host drop after REPAIR
3. `2x2_cent_no_repair_mean` — Δw^{cent} (layer mean) vs. host drop, raw merge
4. `2x2_cent_with_repair_mean` — Δw^{cent} (layer mean) vs. host drop after REPAIR
5. `2x2_uncent_no_repair_conv3` — Δw^{uncent} on conv3 vs. host drop, raw merge; covariates width_diff, L_OT on conv3
6. `2x2_uncent_with_repair_conv3` — same vs. host drop after REPAIR
7. `2x2_cent_with_repair_conv3` — Δw^{cent} on conv3 vs. host drop after REPAIR
8. `layer_cent_no_repair_conv1` — Δw^{cent} on conv1 vs. host drop, raw merge; covariates width_diff, L_OT on conv1
9. `layer_cent_no_repair_conv2` — Δw^{cent} on conv2 vs. host drop, raw merge; covariates width_diff, L_OT on conv2
10. `control_conv3_subsampled_k32` — subsampled Δw_3^{cent} vs. host drop, raw merge; covariates width_diff, subsampled L_{OT,3}
11. `mechanism_newly_dead_cent_mean` — layer-mean Δw^{cent} vs. mean newly-dead rate; covariates width_diff, mean L_OT
12. `mechanism_newly_dead_cent_conv3` — Δw^{cent} on conv3 vs. mean newly-dead rate; covariates width_diff, L_OT on conv3
13. `tidal_cent_no_repair_mean` — layer-mean τ^{cent} vs. host drop, raw merge; covariates width_diff, mean L_OT
14. `tidal_cent_no_repair_conv3` — τ^{cent} on conv3 vs. host drop, raw merge; covariates width_diff, L_OT on conv3
15. `alt_target_parent_mean_cent_conv3` — Δw^{cent} on conv3 vs. drop against the parent-mean accuracy, raw merge; covariates width_diff, L_OT on conv3

The cell `2x2_cent_no_repair_conv3` is the primary test and is therefore not in this family. H1 is the descriptive comparison of the relevant centered vs. uncentered ρ values from this 2 × 2 layout (in particular primary vs. `2x2_uncent_no_repair_conv3`, and the layer-mean counterparts). H3 refers to the two `mechanism_newly_dead_*` tests inside this family.

I will not add, drop or redefine tests after seeing the results. Any additional analysis will be labelled as unregistered and exploratory.

---

## 6. Inference criteria

**Significance level.** α = 0.05, as family-wise error rate (FWER).

**Mantel p-value (two-sided, as implemented in v13).**
\(p = (1 + \sum_{b=1}^{B} \mathbb{I}(|r^{(b)}| \ge |r_{\mathrm{obs}}|)) / (1 + B)\),
where an exceedance uses the absolute correlations and the +1 correction is applied. B is `valid_perms` in `mantel_permutation_test`: the number of Monte Carlo node permutations that remain after skipped non-finite draws, out of at most `n_perm = 10 000` (seed 999). B equals 10 000 only if no permutation is skipped. The script is not changed to a one-sided p; the directional claim is enforced by the sign condition in the decision rule below.

**Mapping onto the actual hypothesis structure of paper 1 / v13** (this is not the same as v14, which has confirmatory families H1, H2 and H3 of sizes 2, 4 and 4). I do not invent confirmatory families that the script and paper 1 do not define:

- **H2** is the only confirmatory test: the locked `PRIMARY_TEST`, a family of size 1. v13 reports `p_mantel_unadjusted` and does not apply Holm to it; Holm within a one-test family is identical to that unadjusted p. H2 is supported only if ρ > 0 and this two-sided p is strictly less than 0.05. Exploratory results do not enter this decision.
- **H1** is a descriptive contrast. The script does not test ρ_cent − ρ_uncent and defines no confirmatory Holm family for H1. I will report the relevant ρ values (and their Mantel p-values where already computed as separate tests, including exploratory ones) as a descriptive comparison and will not convert H1 into a confirmatory claim.
- **H3** consists of the two `mechanism_newly_dead_*` tests, which v13 already places *inside* the 15-test exploratory family. They are not a separate confirmatory family. I will not pull them out and re-adjust Holm on those two tests alone, because that would disagree with the frozen script's `p_holm` (computed over the 15). H3 is evaluated with the exploratory Holm p-values, is labelled hypothesis-generating, and does not affect H2.

**Exploratory set.** An exploratory result (including H3) may be described as supported, in the hypothesis-generating sense, if the observed ρ has the hypothesized sign (ρ > 0 where a positive association is expected) and the script's Holm p-value within the exploratory set (`p_holm`, α = 0.05) is strictly less than 0.05. I will also report raw and BH p-values (`p_bh_fdr`) for orientation; BH is not the decision correction. There is no `p_holm_within_exploratory` field in v13; `p_holm` is the corresponding quantity.

**Baselines and collinearity.** Reported as context only. They are not used to accept or reject H2 and are not Holm-adjusted.

---

## 7. Data exclusion

- Dead or constant channels (norm ≤ 10^{-8} in the relevant embedding) are excluded from geometric and transport computations.
- Newly-dead status uses ε_std = 10^{-6} on pre-GAP standard deviations.
- Pair-level metrics that are undefined (empty host set for τ; completely dead active sets for L_OT; k = 0 in the subsampling control; a layer-mean of only NaNs) are stored as NaN / JSON `null`.
- The Mantel test drops any pair in which X, Y or a covariate is non-finite, and skips permutations that land on a NaN Y. If too few valid pairs remain, ρ and p are reported as undefined and that test does not enter the finite family size m of the BH/Holm adjustment.
- No pair is otherwise dropped for being an outlier, for low parent accuracy, or after seeing its residual.

---

## 8. Handling of a null result

A non-significant or wrong-signed primary test is an acceptable and reportable outcome. I will report H2 as not supported, together with the exploratory family, the OT baselines and the Δw–τ collinearity, without post-hoc redefinition of `PRIMARY_TEST`, the embeddings, the covariates, the layer, the merge (raw vs. REPAIR), or the test statistic in order to obtain significance. The paper is written as a protocol whose contribution is the geometric definitions and the 2 × 2 evaluation plan, not a guaranteed positive finding. The known limitation of modest power with M = 12 nodes will be stated if the primary test is null.

---

## 9. Confirmatory vs. exploratory

| Confirmatory | Exploratory | Descriptive / orientation only |
|---|---|---|
| The single locked primary test H2: centered Δw on conv3, raw merge, Drop_Host, covariates `width_diff` and L_OT on conv3; two-sided Mantel p (unadjusted, equivalent to Holm with m = 1) plus the sign condition, at α = 0.05 | The 15 tests listed in Section 5, Holm-adjusted only among themselves at α = 0.05 (`p_holm` in v13), including the 2 × 2 cells other than the primary, the conv1/conv2 layer gradient, the k = 32 subsampling control, both `mechanism_newly_dead_*` tests (H3), both centered tidal-stripping tests, and the parent-mean alternative target. Hypothesis-generating; they do not affect H2. BH is reported for orientation only | H1 (centered vs. uncentered ρ, no test of the difference, no confirmatory Holm family); OT-cost baselines vs. host drop; collinearity of Δw^{cent} and τ^{cent}; mean host-drop with and without REPAIR, and mean newly-dead rate, as summary descriptors |

---

## 10. Other

- **Software.** `user_cnn_fusion_v13.py` is self-contained. Python 3, PyTorch, torchvision, NumPy and SciPy (`logsumexp`, `rankdata`).
- **Hardware.** Primary run on an NVIDIA RTX 5080 (CUDA). `cudnn.benchmark` is on when the device is CUDA. A possible rerun on an AMD R9700 via ROCm would use the same device path if exposed as `cuda`.
- **Outputs.** `results_v13/benchmark_2x2_v13_results.json` and `results_v13/benchmark_2x2_v13_results.csv`. JSON is written with `allow_nan=False`; undefined values are `null`. The payload includes a UTC timestamp, the script's SHA-256, the device, per-model summaries, the primary result, the exploratory table, the three baselines, and all 66 pairwise records (43 variables per pair).
- **Command for the confirmatory run:** `python user_cnn_fusion_v13.py`
- **Script SHA-256 at registration:** `8bd55d464bbbb18c9b3b9e1a85c241a15ebfc84b6390f6f7d26ad5671d1c912f`
- **Repository:** https://github.com/JanKnochenhauer/ot-mean-width-merging/tree/v13-prereg
- **Status before registration:** no confirmatory CIFAR-10 run exists.
