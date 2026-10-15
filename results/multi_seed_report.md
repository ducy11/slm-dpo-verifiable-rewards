# Multi-Seed Statistical Evaluation

- **Generated:** 2026-10-14T22:38:26+00:00
- **Input:** `evaluation/results/multiseed/ablation_per_seed.json` (sha256 `40085419b73a`)
- **Treatment:** `margin_only`  (Margin-Weighted DPO)
- **Baseline:** `vanilla_dpo`  (Vanilla DPO)
- **Seeds (n=3):** 42, 1337, 2024
- **Significance level:** α = 0.05  (CI method: t)
- **Multiple-testing correction:** `fdr_bh` over m = 4 metrics (backend: statsmodels:fdr_bh)

## 1. Aggregate metrics (Mean ± Std, 95 % CI)

| Metric | vanilla_dpo | margin_only | Δ (treatment − baseline) |
|---|---|---|---|
| EM | 0.211 ± 0.006 | 0.217 ± 0.006 | +0.0057 |
| Acc | 0.369 ± 0.003 | 0.392 ± 0.007* | +0.0229 |
| F1 | 0.362 ± 0.004 | 0.379 ± 0.006* | +0.0172 |
| Refusal_F1 | 0.264 ± 0.022 | 0.203 ± 0.013 | -0.0608 |

_Markers on the treatment cell: `*` p < 0.05, `**` p < 0.01 (one-tailed paired test, H₁: treatment > baseline)._

## 2. Hypothesis tests — dual reporting (paired)

| Metric | N | Δ | t | p_t (2t) | p_t (1t) | W | p_W (2t) | p_W (1t) | primary | secondary |
|---|---|---|---|---|---|---|---|---|---|---|
| EM | 3 | +0.0057 | 1.7270 | 0.2263 | 0.1132 | 0.0000 | 0.5000 | 0.2500 | **paired_t** | wilcoxon |
| Acc | 3 | +0.0229 | 6.9586 | 0.0200 | 0.0100 | 0.0000 | 0.2500 | 0.1250 | **paired_t** | wilcoxon |
| F1 | 3 | +0.0172 | 4.7512 | 0.0416 | 0.0208 | 0.0000 | 0.2500 | 0.1250 | **paired_t** | wilcoxon |
| Refusal_F1 | 3 | -0.0608 | -6.2362 | 0.0248 | 0.9876 | 0.0000 | 0.2500 | 1.0000 | **paired_t** | wilcoxon |

> **Low statistical power.** N=3 seeds: Shapiro-Wilk has low power at this sample size; both the paired t-test and the Wilcoxon signed-rank test are reported side by side so the conclusion does not hinge on the normality screen.

_The primary test is the paired Student's *t*-test when the Shapiro-Wilk test on the paired differences does not reject normality, otherwise the Wilcoxon signed-rank test. Both tests' statistics and p-values are reported side by side (and in the JSON artefact) so a boundary case is not decided by the low-power normality screen alone._

## 3. Multiple-testing correction (`fdr_bh`, m = 4 metrics)

| Metric | p (2t) | p_adj (2t) | q (1t) | q_adj (1t) | Cohen's d_z | Cohen's d | Sig. diff (raw) | Sig. diff (adj) |
|---|---|---|---|---|---|---|---|---|
| EM | 0.2263 | 0.2263 | 0.1132 | 0.1509 | 0.997 | 1.001 | n.s. | n.s. |
| Acc | 0.0200 | 0.0495 | 0.0100 | 0.0401 | 4.018 | 4.401 | * | * |
| F1 | 0.0416 | 0.0554 | 0.0208 | 0.0416 | 2.743 | 3.636 | * | n.s. |
| Refusal_F1 | 0.0248 | 0.0495 | 0.9876 | 0.9876 | -3.600 | -3.385 | * | * |

_`p`/`q` are the raw p-values; `*_adj` are adjusted for the 4 metrics tested together (`fdr_bh`). `Sig. diff (adj)` flags a significant difference in **either** direction using the adjusted two-tailed p; the marker in table 1 flags a significant **improvement** only, using the adjusted one-tailed q._

## 4. Verdict

**Claim:** Margin Weighting outperforms Vanilla DPO

**Verdict:** `trade-off`

- **EM**: Δ = +0.0057, q₁ = 0.1509 (raw p₁ = 0.1132), |Δ| < σ_seed (0.0057), d_z = 0.997 → not substantiated (not significant after fdr_bh correction (q_1=0.1509))
- **Acc**: Δ = +0.0229, q₁ = 0.0401 (raw p₁ = 0.0100), |Δ| ≥ σ_seed (0.0066), d_z = 4.018 → substantiated
- **F1**: Δ = +0.0172, q₁ = 0.0416 (raw p₁ = 0.0208), |Δ| ≥ σ_seed (0.0055), d_z = 2.743 → substantiated
- **Refusal_F1**: Δ = -0.0608, q₁ = 0.9876 (raw p₁ = 0.9876), |Δ| ≥ σ_seed (0.0219), d_z = -3.600 → not substantiated (treatment not better)

Significant regressions (treatment worse, adjusted): Refusal_F1

