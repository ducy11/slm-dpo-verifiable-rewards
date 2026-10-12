# Multi-Seed Statistical Evaluation

> **NOTE:** this report was generated from a *synthetic* example fixture used to validate the pipeline. It is **not** an experimental result. Re-run on real per-seed results before citing any number.

- **Generated:** 2026-10-12T05:36:57+00:00
- **Input:** `tests/fixtures/multiseed_synthetic.json` (sha256 `b10299b5f9ca`)
- **Treatment:** `proposed`  (Margin-Weighted DPO)
- **Baseline:** `vanilla_dpo`  (Vanilla DPO)
- **Seeds (n=5):** 7, 42, 99, 1337, 2024
- **Significance level:** α = 0.05  (CI method: t)
- **Multiple-testing correction:** `fdr_bh` over m = 4 metrics (backend: statsmodels:fdr_bh)

## 1. Aggregate metrics (Mean ± Std, 95 % CI)

| Metric | vanilla_dpo | proposed | Δ (treatment − baseline) |
|---|---|---|---|
| EM | 0.211 ± 0.004 | 0.217 ± 0.004 | +0.0060 |
| F1 | 0.360 ± 0.006 | 0.372 ± 0.007** | +0.0120 |
| Refusal_F1 | 0.264 ± 0.004 | 0.191 ± 0.007 | -0.0730 |
| AUROC | 0.644 ± 0.004 | 0.658 ± 0.006** | +0.0142 |

_Markers on the treatment cell: `*` p < 0.05, `**` p < 0.01 (one-tailed paired test, H₁: treatment > baseline)._

## 2. Hypothesis tests — dual reporting (paired)

| Metric | N | Δ | t | p_t (2t) | p_t (1t) | W | p_W (2t) | p_W (1t) | primary | secondary |
|---|---|---|---|---|---|---|---|---|---|---|
| EM | 5 | +0.0060 | 1.6836 | 0.1675 | 0.0838 | 1.0000 | 0.2500 | 0.1250 | **paired_t** | wilcoxon |
| F1 | 5 | +0.0120 | 6.4143 | 0.0030 | 0.0015 | 0.0000 | 0.0625 | 0.0312 | **paired_t** | wilcoxon |
| Refusal_F1 | 5 | -0.0730 | -55.9884 | <0.001 | 1.0000 | 0.0000 | 0.0625 | 1.0000 | **paired_t** | wilcoxon |
| AUROC | 5 | +0.0142 | 11.8333 | <0.001 | <0.001 | 0.0000 | 0.0625 | 0.0312 | **paired_t** | wilcoxon |

> **Low statistical power.** N=5 seeds: Shapiro-Wilk has low power at this sample size; both the paired t-test and the Wilcoxon signed-rank test are reported side by side so the conclusion does not hinge on the normality screen.

_The primary test is the paired Student's *t*-test when the Shapiro-Wilk test on the paired differences does not reject normality, otherwise the Wilcoxon signed-rank test. Both tests' statistics and p-values are reported side by side (and in the JSON artefact) so a boundary case is not decided by the low-power normality screen alone._

## 3. Multiple-testing correction (`fdr_bh`, m = 4 metrics)

| Metric | p (2t) | p_adj (2t) | q (1t) | q_adj (1t) | Cohen's d_z | Cohen's d | Sig. diff (raw) | Sig. diff (adj) |
|---|---|---|---|---|---|---|---|---|
| EM | 0.1675 | 0.1675 | 0.0838 | 0.1117 | 0.753 | 1.488 | n.s. | n.s. |
| F1 | 0.0030 | 0.0040 | 0.0015 | 0.0030 | 2.869 | 1.852 | ** | ** |
| Refusal_F1 | <0.001 | <0.001 | 1.0000 | 1.0000 | -25.039 | -12.566 | ** | ** |
| AUROC | <0.001 | <0.001 | <0.001 | <0.001 | 5.292 | 2.849 | ** | ** |

_`p`/`q` are the raw p-values; `*_adj` are adjusted for the 4 metrics tested together (`fdr_bh`). `Sig. diff (adj)` flags a significant difference in **either** direction using the adjusted two-tailed p; the marker in table 1 flags a significant **improvement** only, using the adjusted one-tailed q._

## 4. Verdict

**Claim:** Margin Weighting outperforms Vanilla DPO

**Verdict:** `trade-off`

- **EM**: Δ = +0.0060, q₁ = 0.1117 (raw p₁ = 0.0838), |Δ| ≥ σ_seed (0.0045), d_z = 0.753 → not substantiated (not significant after fdr_bh correction (q_1=0.1117))
- **F1**: Δ = +0.0120, q₁ = 0.0030 (raw p₁ = 0.0015), |Δ| ≥ σ_seed (0.0070), d_z = 2.869 → substantiated
- **Refusal_F1**: Δ = -0.0730, q₁ = 1.0000 (raw p₁ = 1.0000), |Δ| ≥ σ_seed (0.0069), d_z = -25.039 → not substantiated (treatment not better)
- **AUROC**: Δ = +0.0142, q₁ = <0.001 (raw p₁ = <0.001), |Δ| ≥ σ_seed (0.0056), d_z = 5.292 → substantiated

Significant regressions (treatment worse, adjusted): Refusal_F1

