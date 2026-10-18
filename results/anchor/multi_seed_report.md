# Multi-Seed Statistical Evaluation

- **Generated:** 2026-10-14T22:48:58+00:00
- **Input:** `evaluation/results/multiseed/ablation_per_seed.json` (sha256 `40085419b73a`)
- **Treatment:** `margin_nll`  (margin-weighted DPO + NLL anchor)
- **Baseline:** `margin_only`  (margin-weighted DPO (no anchor))
- **Seeds (n=3):** 42, 1337, 2024
- **Significance level:** α = 0.05  (CI method: t)
- **Multiple-testing correction:** `fdr_bh` over m = 4 metrics (backend: statsmodels:fdr_bh)

## 1. Aggregate metrics (Mean ± Std, 95 % CI)

| Metric | margin_only | margin_nll | Δ (treatment − baseline) |
|---|---|---|---|
| EM | 0.217 ± 0.006 | 0.175 ± 0.003 | -0.0419 |
| Acc | 0.392 ± 0.007 | 0.364 ± 0.003 | -0.0286 |
| F1 | 0.379 ± 0.006 | 0.326 ± 0.003 | -0.0532 |
| Refusal_F1 | 0.203 ± 0.013 | 0.414 ± 0.003** | +0.2112 |

_Markers on the treatment cell: `*` p < 0.05, `**` p < 0.01 (one-tailed paired test, H₁: treatment > baseline)._

## 2. Hypothesis tests — dual reporting (paired)

| Metric | N | Δ | t | p_t (2t) | p_t (1t) | W | p_W (2t) | p_W (1t) | primary | secondary |
|---|---|---|---|---|---|---|---|---|---|---|
| EM | 3 | -0.0419 | -10.9866 | 0.0082 | 0.9959 | 0.0000 | 0.2500 | 1.0000 | **wilcoxon** | paired_t |
| Acc | 3 | -0.0286 | -8.6906 | 0.0130 | 0.9935 | 0.0000 | 0.2500 | 1.0000 | **paired_t** | wilcoxon |
| F1 | 3 | -0.0532 | -15.2797 | 0.0043 | 0.9979 | 0.0000 | 0.2500 | 1.0000 | **paired_t** | wilcoxon |
| Refusal_F1 | 3 | +0.2112 | 23.0791 | 0.0019 | <0.001 | 0.0000 | 0.2500 | 0.1250 | **paired_t** | wilcoxon |

> **Low statistical power.** N=3 seeds: Shapiro-Wilk has low power at this sample size; both the paired t-test and the Wilcoxon signed-rank test are reported side by side so the conclusion does not hinge on the normality screen.

_The primary test is the paired Student's *t*-test when the Shapiro-Wilk test on the paired differences does not reject normality, otherwise the Wilcoxon signed-rank test. Both tests' statistics and p-values are reported side by side (and in the JSON artefact) so a boundary case is not decided by the low-power normality screen alone._

## 3. Multiple-testing correction (`fdr_bh`, m = 4 metrics)

| Metric | p (2t) | p_adj (2t) | q (1t) | q_adj (1t) | Cohen's d_z | Cohen's d | Sig. diff (raw) | Sig. diff (adj) |
|---|---|---|---|---|---|---|---|---|
| EM | 0.2500 | 0.2500 | 1.0000 | 1.0000 | -6.343 | -8.951 | n.s. | n.s. |
| Acc | 0.0130 | 0.0173 | 0.9935 | 1.0000 | -5.018 | -5.496 | * | * |
| F1 | 0.0043 | 0.0085 | 0.9979 | 1.0000 | -8.822 | -12.266 | ** | ** |
| Refusal_F1 | 0.0019 | 0.0075 | <0.001 | 0.0037 | 13.325 | 22.496 | ** | ** |

_`p`/`q` are the raw p-values; `*_adj` are adjusted for the 4 metrics tested together (`fdr_bh`). `Sig. diff (adj)` flags a significant difference in **either** direction using the adjusted two-tailed p; the marker in table 1 flags a significant **improvement** only, using the adjusted one-tailed q._

## 4. Verdict

**Claim:** NLL anchoring buys refusal F1 at an extraction cost

**Verdict:** `trade-off`

- **EM**: Δ = -0.0419, q₁ = 1.0000 (raw p₁ = 1.0000), |Δ| ≥ σ_seed (0.0057), d_z = -6.343 → not substantiated (treatment not better)
- **Acc**: Δ = -0.0286, q₁ = 1.0000 (raw p₁ = 0.9935), |Δ| ≥ σ_seed (0.0066), d_z = -5.018 → not substantiated (treatment not better)
- **F1**: Δ = -0.0532, q₁ = 1.0000 (raw p₁ = 0.9979), |Δ| ≥ σ_seed (0.0055), d_z = -8.822 → not substantiated (treatment not better)
- **Refusal_F1**: Δ = +0.2112, q₁ = 0.0037 (raw p₁ = <0.001), |Δ| ≥ σ_seed (0.0130), d_z = 13.325 → substantiated

Significant regressions (treatment worse, adjusted): Acc, F1

