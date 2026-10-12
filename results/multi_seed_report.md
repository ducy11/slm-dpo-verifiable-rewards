# Multi-Seed Statistical Evaluation

> **NOTE:** this report was generated from a *synthetic* example fixture used to validate the pipeline. It is **not** an experimental result. Re-run on real per-seed results before citing any number.

- **Generated:** 2026-10-12T03:51:36+00:00
- **Input:** `tests/fixtures/multiseed_synthetic.json` (sha256 `b10299b5f9ca`)
- **Treatment:** `proposed`  (Margin-Weighted DPO)
- **Baseline:** `vanilla_dpo`  (Vanilla DPO)
- **Seeds (n=5):** 7, 42, 99, 1337, 2024
- **Significance level:** α = 0.05  (CI method: t)

## 1. Aggregate metrics (Mean ± Std, 95 % CI)

| Metric | vanilla_dpo | proposed | Δ (treatment − baseline) |
|---|---|---|---|
| EM | 0.211 ± 0.004 | 0.217 ± 0.004 | +0.0060 |
| F1 | 0.360 ± 0.006 | 0.372 ± 0.007** | +0.0120 |
| Refusal_F1 | 0.264 ± 0.004 | 0.191 ± 0.007 | -0.0730 |
| AUROC | 0.644 ± 0.004 | 0.658 ± 0.006** | +0.0142 |

_Markers on the treatment cell: `*` p < 0.05, `**` p < 0.01 (one-tailed paired test, H₁: treatment > baseline)._

## 2. Hypothesis tests (paired, H₁: treatment > baseline)

| Metric | Δ | primary test | stat | p (2-tailed) | p (1-tailed) | Cohen's d_z | Cohen's d | Sig. |
|---|---|---|---|---|---|---|---|---|
| EM | +0.0060 | paired_t | 1.683641 | 0.1675 | 0.0838 | 0.753 | 1.488 | n.s. |
| F1 | +0.0120 | paired_t | 6.41427 | 0.0030 | 0.0015 | 2.869 | 1.852 | ** |
| Refusal_F1 | -0.0730 | paired_t | -55.988444 | <0.001 | 1.0000 | -25.039 | -12.566 | ** |
| AUROC | +0.0142 | paired_t | 11.833333 | <0.001 | <0.001 | 5.292 | 2.849 | ** |

_The primary test is the paired Student's *t*-test when the Shapiro-Wilk test on the paired differences does not reject normality, otherwise the Wilcoxon signed-rank test. Both tests are recorded in the JSON artefact. The `Sig.` column flags a significant difference in **either** direction (two-tailed p); the marker in table 1 flags a significant improvement only._

## 3. Verdict

**Claim:** Margin Weighting outperforms Vanilla DPO

**Verdict:** `trade-off`

- **EM**: Δ = +0.0060, p₁ = 0.0838, |Δ| ≥ σ_seed (0.0045), d_z = 0.753 → not substantiated (not significant (p_1=0.08377))
- **F1**: Δ = +0.0120, p₁ = 0.0015, |Δ| ≥ σ_seed (0.0070), d_z = 2.869 → substantiated
- **Refusal_F1**: Δ = -0.0730, p₁ = 1.0000, |Δ| ≥ σ_seed (0.0069), d_z = -25.039 → not substantiated (treatment not better)
- **AUROC**: Δ = +0.0142, p₁ = <0.001, |Δ| ≥ σ_seed (0.0056), d_z = 5.292 → substantiated

Significant regressions (treatment worse): Refusal_F1

