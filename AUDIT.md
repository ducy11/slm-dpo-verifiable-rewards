# Audit: Five Statistical & Design Flaws — `fix/multilingual-dpo-robustness`

Scope: *Grounded Preference Optimization for Reliable Small Language Models in
Multilingual QA* (Qwen2.5-0.5B-Instruct, margin-weighted DPO + NLL anchor +
abstention-routing LoRA-MoE). Every claim below is tied to a file and a line in
the **baseline** commit (`chore: baseline recovered codebase`), so it can be
re-verified with `git show <commit>:<path> | sed -n '<line>p'`.

> **Note on the paths cited here (public release).** Most of this audit points at
> files under `scripts/`, which is not part of the published tree — the sweep
> drivers, the orchestration and the manuscript tooling are internal (see section 8
> of `.gitignore` and the README). The claims themselves stay checkable: the code
> that implements the method is in `src/`, the scoring code in `evaluation/`, the
> training pairs in `data/preference/`, and every artefact in `results/` and
> `evaluation/results/`. Where a line below names a `scripts/...` file, read it as
> the internal driver for the artefact next to it rather than as a link.

The five flaws map onto the code as follows.

---

## Flaw 1 — Single-run fallacy (no variance, no significance)

| Location | Evidence |
|---|---|
| `README.md` §*Scope, limitations* | *"Every number is single-run. One seed per arm; no variance or confidence interval is reported."* |
| `scripts/run_stage1_main.sh:27-37` | Exactly one training invocation per language, no seed loop. |
| `scripts/run_ablation_point1.sh:118-126` | One run per ablation arm (`Run A`, `Run B`), seed taken implicitly from `configs/dpo_config.yaml`. |
| `configs/dpo_config.yaml:50` | `seed: 42` is the only seed in the pipeline. |
| `src/trainer.py:89` | `seed=t.get("seed", 42)` — a single scalar, no `data_seed`, no `full_determinism`. |
| `evaluation/eval_all_baselines.py:325-329` | Writes one number per cell of `all_baselines_results.json`; no mean/std, no CI. |
| `scripts/train_vr_dpo.py` | Has **no** `--seed` flag at all; the only seeding is `torch.manual_seed` inside the *data-generation* script. |

Consequence: effects such as ViQuAD EM `0.211 → 0.217` are reported as
*directional* only, and there is no mechanism to reject a claim whose effect is
smaller than seed noise.

**Fix**: `evaluation/statistics.py` (mean±std, paired bootstrap, Welch t-test,
significance gate), `scripts/aggregate_seeds.py`, `scripts/run_multiseed_eval.sh`,
and `--seed/--data-seed/--full-determinism` plumbing through
`scripts/train_vr_dpo.py`, `src/trainer.py` and the evaluation entry points.

**Fix (Table 1 specifically)**: the headline ablation could not be repaired by the
generic pipeline alone, because that pipeline trains its own `proposed` /
`vanilla_dpo` pair rather than the three arms of the paper's Table 1. The
replication therefore re-runs the *identical* Point-1 protocol once per seed:

* `scripts/run_multiseed_ablation.sh` — trains `vanilla_dpo` / `margin_only` /
  `margin_nll` for each seed under `checkpoints/multiseed/<arm>_s<seed>/`, with
  `--resume` + a retry loop (the WSL VM is torn down under load, so progress must
  be incremental);
* `scripts/multiseed_ablation_eval.py` — scores each (arm, seed) adapter with the
  **same metric functions** `evaluation/eval_ablation_point1.py` uses, and merges
  the rows into `evaluation/results/multiseed/ablation_per_seed.json`;
* `scripts/statistical_evaluation.py` — paired *t*-test **and** Wilcoxon
  side-by-side, Shapiro–Wilk screen, Cohen's *d*, Student-t/bootstrap 95 % CIs,
  and FDR-BH correction across the reported metrics, writing
  `results/multi_seed_report.md` + `results/multi_seed_comparison.json`.

Any table that remains single-seed must keep the label; the replication covers
Table 1, which is where the sub-σ claim lived.

---

## Flaw 2 — Multilingual collapse (DuReader EM ≈ 0, ViQuAD abstention ≈ chance)

| Location | Evidence |
|---|---|
| `evaluation/eval_all_baselines.py:127-129` | `tokenize()` = `re.findall(r'\w+', text.lower())`. For Chinese, a whole run of Han characters is **one** `\w+` token, so `token_f1` and `is_correct` collapse. |
| `evaluation/eval_all_baselines.py:132-144` | `token_f1` is built on that whitespace tokenizer → Chinese F1 ≈ 0. |
| `evaluation/eval_all_baselines.py:167-174` | `is_correct_zh` works around it with character n-grams + a `0.3` overlap threshold, but strict EM (needed for the paper) is still computed by `is_correct` on raw substrings → DuReader EM `0.007`. |
| `evaluation/eval_all_baselines.py:98-111` | `is_correct` is pure substring/whitespace overlap — no Vietnamese diacritic normalisation, no word segmentation. |
| `src/trainer.py:155-162`, `scripts/train_vr_dpo.py:269-272` | LoRA is hard-coded `r=16, alpha=32`; no config path to scale rank/alpha or to attach per-language adapters. |
| `src/vr_dpo_trainer.py:578-583` | Loss is a plain weighted mean over the batch; there is **no** language-balanced batching or per-language loss scaling, so high-resource English batches dominate the gradient. |
| `docs/report.md` §6.1 | *"Refusal Acc thấp trên ViQuAD"*, *"giới hạn tiếng Trung"*. |

**Fix**: `evaluation/multilingual_metrics.py` (language-specific EM/F1:
character-level + Jieba for `zh`, `underthesea`/`pyvi` word segmentation with
accent-folded fallback for `vi`), `src/lora_config.py` (config-driven
`all-linear` / rank-scale / LoRA-MoE per-language adapters),
`src/lang_balancing.py` (language-balanced sampler + per-language loss scaling).

**Status of the Chinese half**: the language-aware scorer existed but was never
wired into the table reviewers read, so DuReader EM stayed at `0.000` under the
whitespace tokenizer while a correct scorer sat unused. Two changes close that:

* `evaluation/tokenizer_fertility.py` quantifies the ceiling the tokenizer
  imposes (`results/tokenizer_fertility.json`): Chinese costs 0.675 tokens per
  character against English's 0.254, 25.07 tokens per gold answer against
  5.09, and **no** Chinese answer is a single token — so a token-exact boundary
  is 4.9x more expensive there. The paper reports this as
  Section 4.5 ("Tokenizer Bottleneck").
* `evaluation/eval_ablation_point1.py` gained
  `extractive_metrics_multilingual()` and a `metric_backend` switch, and
  `scripts/multiseed_ablation_eval.py` gained `--metric-backend multilingual`
  plus `--adapter-root`, so the Chinese arms are scored with the language-aware
  tokenizer instead of the whitespace one.
* **Measured on all three trained arms** (`checkpoints/multiseed_zh/*_s42`,
  DuReader, seed 42), same generations under both scorers:

  | arm | scorer | EM | F1 | Ref F1 |
  |---|---|---|---|---|
  | vanilla_dpo | whitespace | 0.000 | 0.0414 | 0.6288 |
  | vanilla_dpo | character-level | 0.000 | 0.0475 | 0.6288 |
  | margin_only | whitespace | 0.000 | 0.0499 | 0.6311 |
  | margin_only | character-level | 0.0141 | 0.0635 | 0.6311 |
  | margin_nll | whitespace | 0.000 | 0.0565 | 0.6321 |
  | margin_nll | character-level | 0.0070 | 0.0600 | 0.6321 |

  The whitespace scorer reports `EM = 0` for *every* arm; the character-level
  scorer recovers `0.007`–`0.014`, i.e. it was hiding real (if small) Chinese
  span copying. Refusal metrics are identical because the generations are
  unchanged. Both scorers agree the magnitude is negligible
  (`F1 <= 0.064`), so the *claim* stands while the old "EM = 0" wording did not.
  Artefacts: `evaluation/results/multiseed_zh/ablation_per_seed.json` and
  `..._legacy.json`; reported as the two-scorer table of Section 4.5.

* **ROUGE-L, the metric a reviewer asked for, was implemented rather than argued
  away.** `evaluation/multilingual_metrics.py` gained `lcs_length`,
  `rouge_l_score` (Lin's LCS F-measure) and `max_rouge_l`, computed over the
  *language-aware* tokens (jieba/per-character for `zh`) or over characters
  (`granularity="char"`). `scripts/rouge_l_ablation.py` generates each
  (arm, seed, dataset) response set once, caches it under
  `evaluation/results/responses/`, and scores it, so a later metric change is
  CPU-only. Measured on the same three arms (seed 42, answerable half),
  `results/rouge_l_ablation.json`:

  | split | arm | EM | token F1 | ROUGE-L | ROUGE-L (char) |
  |---|---|---|---|---|---|
  | DuReader | vanilla_dpo | 0.000 | 0.0475 | 0.0454 | 0.0668 |
  | DuReader | margin_only | 0.014 | 0.0635 | 0.0611 | 0.0853 |
  | DuReader | margin_nll | 0.007 | 0.0600 | 0.0572 | 0.0843 |
  | DuReader | base | 0.014 | 0.1272 | 0.1233 | 0.1569 |
  | ViQuAD | vanilla_dpo | 0.217 | 0.3480 | 0.3476 | 0.4791 |
  | ViQuAD | margin_only | 0.229 | 0.3675 | 0.3671 | 0.4919 |
  | ViQuAD | margin_nll | 0.177 | 0.3129 | 0.3115 | 0.4810 |
  | ViQuAD | base | 0.143 | 0.3955 | 0.3881 | 0.5053 |

  Three findings. (i) At token granularity ROUGE-L is numerically identical to
  token F1 (max gap 0.003), because the gold answers are short and
  order-preserving, so the LCS is the whole intersection — ROUGE-L adds nothing
  there and the paper says so instead of implying it was withheld. (ii) At
  character granularity — the standard unit for Chinese — ROUGE-L is the most
  generous metric tried, 1.4–1.6x token F1, and *still* separates the languages:
  0.085 (zh) against 0.492 (vi). The Chinese conclusion is therefore
  metric-independent, which is a stronger answer than the earlier prose
  argument. (iii) The frozen backbone scores *higher* Chinese char-level ROUGE-L
  (0.157) than any trained arm, so DPO trades some Chinese span copying for the
  refusal behaviour — recorded in the paper rather than left implicit.

  **Bug found while building this**: the first version generated responses in
  the file's own order, but `evaluate_arm` generates `answerable + impossible`
  and the extraction metrics read the first `len(answerable)` responses. With the
  test file interleaved, that misaligned every row and collapsed ViQuAD EM from
  0.229 to 0.006. `ordered_split()` now fixes the order, the cache key records
  `ordering: answerable_first`, and `tests/test_rouge_l_ablation.py` pins it.
  After the fix the cached F1 reproduces the published Table 5 to four decimals
  (0.047533 / 0.063466 / 0.059975), which is the check that caught it.

---

## Flaw 3 — Extraction vs. abstention zero-sum tug-of-war

| Location | Evidence |
|---|---|
| `src/vr_dpo_trainer.py:586-587` | `weighted = weighted + policy_nll_loss * self.args.rpo_alpha` — a single static scalar coupling the margin-DPO loss and the NLL anchor. When the two point in opposite directions the sum is a weighted tug-of-war, not a Pareto move. |
| `src/vr_dpo_trainer.py:28-32` | Docstring itself frames the anchor as "counteracting" the collapse — i.e. an opposing force. |
| `README.md` §*Scope* | *"Margin weighting lowers every refusal metric … the NLL anchor then more than doubles Ref F1 … at a strict-EM cost. This is a genuine extraction/refusal trade-off, not a free improvement."* |
| `scripts/run_ablation_point1.sh:10-15` | Only `α_NLL ∈ {0, 1}` is ever tested → no intermediate operating point. |
| `evaluation/metrics.py` | `balanced_f1` exists but no risk-coverage / AU-RC joint score is wired into the headline evaluation. |

**Fix**: `src/gradient_balancing.py` (PCGrad projection + GradNorm weighting),
`PCGrad`-aware loss path in `src/vr_dpo_trainer.py`, `scripts/pareto_sweep.py`
(grid/Bayesian sweep over `γ, α`), and an AU-RC / harmonised macro score in
`evaluation/metrics.py`.

---

## Flaw 4 — Router overfitting & distribution shift

| Location | Evidence |
|---|---|
| `src/moe_router.py:59-77` | `AbstentionRouter`: `dropout=0.1`, **no LayerNorm**, mean-pools only the final hidden layer. |
| `scripts/train_abstention_router.py:131` | `vecs.append(out.hidden_states[-1]...)` — a single frozen layer; no multi-layer aggregation. |
| `scripts/train_abstention_router.py:283` | `--wd 0.01` (light L2). |
| `scripts/train_abstention_router.py:233` | `abstain_acc = (p_abs > 0.5)` — hard-coded `τ = 0.5`. |
| `src/moe_router.py:81` | `route(..., tau: float = 0.5)` — hard-coded default threshold. |
| `configs/moe_config.json:10` | `"refusal_threshold": 0.5`. |
| `README.md` §*Known weak spots* | *"the abstention head overfits (train AUROC 0.799 → validation 0.649, test 0.657)"*; ViQuAD AUROC `0.518`. |

**Fix**: `src/moe_router.py` (LayerNorm + dropout ≥ 0.3 + multi-layer
aggregation + optional top-2 unfreeze), `evaluation/calibration.py`
(temperature/Platt scaling + threshold optimisation for FPR@95TPR / expected
cost), and wiring in `scripts/train_abstention_router.py` / `src/moe_inference.py`
/ `configs/moe_config.json`.

---

## Flaw 5 — Verifier data leakage (gold-span dependency → pseudo-SFT)

| Location | Evidence |
|---|---|
| `src/verifiable_pairs.py:85-86` | `gold_detail = scorer.score(gold_response, evidence); chosen_score = gold_detail["total"]` — the *reward margin* is anchored on the gold answer. |
| `src/verifiable_pairs.py:122` | `"chosen": gold_response` — `chosen` is always the gold span. |
| `src/grounded_reward.py:59-73` | `alias_score` returns `1.0` iff the candidate contains a **context-verified surface form of the gold answer** — a lexical match to the reference, not to the passage. |
| `src/evidence_extractor.py:419` | `"verified_aliases": extract_aliases(answer, context, lang)` — aliases are gold-derived. |
| `src/reward_verifier.py:18-43` | `verify_candidate` scores `verified_aliases` / `knowledge_facts` objects — both gold-derived. |

Consequence: DPO is rewarded for reproducing the gold string, i.e. it
degenerates into pseudo-SFT and cannot penalise *unsupported extrapolation* that
happens to share tokens with the reference.

**Fix**: `src/context_verifier.py` — reference-free, context-grounded
verification (NLI entailment premise-checking with a deterministic lexical
fallback, plus a Q²-style consistency score), and a segregated pair-generation
path so the reward measures **evidential grounding** rather than token overlap.

**Measured status**: the paper reports the *gold-supervised* scorer and says so
("the reward is not label-free", Section 3.2). To show the resulting model does
not merely string-match, `scripts/faithfulness_probe.py` rewrites the passage of
173/175 answerable ViQuAD items by substituting the gold answer with an absent
donor answer and re-asks the question:

| arm | follows the rewritten context | repeats the original span | abstains |
|---|---|---|---|
| frozen backbone | 20.8% | 0.6% | 4.0% |
| vanilla DPO | 9.8% | 1.2% | 22.5% |
| margin + NLL | 12.1% | 1.7% | 35.8% |

`repeats_original` stays at or below 1.7% everywhere, so the expert is not
recalling a memorised span, and abstention rises monotonically with the
mechanism under study — evidence-conditioned refusal. Artefacts:
`evaluation/results/faithfulness/vi_{base,vanilla_s42,margin_nll_s42}.json`.
Not yet covered: paraphrase / word-order perturbation and attention analysis.

---

## Files added / changed by this branch

```
AUDIT.md                              (this document)
evaluation/statistics.py              NEW  Task 1
evaluation/multilingual_metrics.py    NEW  Task 2
evaluation/calibration.py             NEW  Task 4
src/gradient_balancing.py             NEW  Task 3
src/context_verifier.py               NEW  Task 5
src/lora_config.py                    NEW  Task 2
src/lang_balancing.py                 NEW  Task 2
scripts/aggregate_seeds.py            NEW  Task 1
scripts/pareto_sweep.py               NEW  Task 3
scripts/run_multiseed_eval.sh         NEW  Task 1
scripts/run_pareto_frontier.sh        NEW  Task 3
scripts/run_multiseed_eval.slurm      NEW  Task 1
evaluation/metrics.py                 EDIT Task 3 (AU-RC / harmonised score)
evaluation/eval_all_baselines.py      EDIT Task 1/2 (seeds, lang metrics)
src/trainer.py                        EDIT Task 1/2 (seed, LoRA config)
src/vr_dpo_trainer.py                 EDIT Task 2/3 (lang scaling, PCGrad)
src/moe_router.py                     EDIT Task 4
scripts/train_vr_dpo.py               EDIT Task 1/2/3 (flags)
scripts/train_abstention_router.py    EDIT Task 4
src/moe_inference.py                  EDIT Task 4 (calibrated τ)
configs/moe_config.json               EDIT Task 4
tests/test_statistics.py              NEW
tests/test_multilingual_metrics.py    NEW
tests/test_calibration.py             NEW
tests/test_gradient_balancing.py      NEW
tests/test_context_verifier.py        NEW
tests/test_lora_config.py             NEW
tests/test_lang_balancing.py          NEW
```

---

## Flaw 4 (router overfitting / distribution shift) — comprehensive fix

Two pre-existing defects were found and repaired while doing this, and the
calibration question was then answered with measurements rather than wording.

**Bug 1 — `collect()` had no header.** `scripts/train_abstention_router.py`
contained the body of `collect()` sitting unreachable after
`calibrate_router`'s `return`, so `main()` died with
`NameError: name 'collect' is not defined` before extracting a single hidden
state. The router could not be trained at all from this checkout.

**Bug 2 — the calibration was fitted on the wrong quantity.** The abstention
head is a 2-way classifier trained with cross-entropy, so
`P(abstain) = softmax(z)[1] = sigmoid(z1 - z0)`. `evaluate_router` scored that,
but `calibrate_router` fitted temperature and the threshold on `sigmoid(z1)`
alone. The two are different distributions, which is why the stored `tau` did
not correspond to the reported AUROC. Both now use the logit difference
`d = z1 - z0`.

**Measured, after the fix** (`scripts/per_language_calibration.py`,
`results/per_language_calibration.json`):

| quantity | original | regularised re-train |
|---|---|---|
| train AUROC | 0.7992 | **0.7387** |
| validation AUROC | 0.6492 | **0.6529** |
| gap | 0.1500 | **0.0862** |

The anti-overfitting configuration (dropout 0.3, LayerNorm, L2 decay,
three-layer aggregation) roughly halves the gap but does not close it — at 0.5B
the answerability signal really is this thin. Temperature scaling on the pooled
validation split gives `T = 1.29` (ECE 0.037 -> 0.029).

> **Superseded by Flaw 4b.** The rows above were measured before the pooling bug
> was found; re-measuring on the corrected representation gives train 0.7606,
> validation 0.6709 and `T = 1.19 ± 0.06`, and ECE no longer improves
> (0.050 -> 0.055). The numbers are left in place so the audit trail shows what
> was true when the fix was made; the current values are the ones in the paper.

**Seed replication (closes the Table 3 single-seed caveat).** The manuscript
originally carried a caveat claiming a seed-replicated router would need
re-training all three language experts (~30 GPU-hours). That is true end-to-end
but not for the numbers that vary. The abstention head consumes only the frozen
backbone's cached hidden states plus the ground-truth `is_impossible` label, and
language routing is a deterministic function of those same frozen states, so the
head can be re-trained per seed in seconds. `scripts/router_seed_study.py`
(seeds 42/1337/2024/7/99, `results/router_seed_study.json`) reports:

| quantity | mean ± std over 5 seeds |
|---|---|
| train AUROC | 0.7642 ± 0.0037 |
| validation AUROC | 0.6728 ± 0.0018 |
| test AUROC | 0.6582 ± 0.0020 |
| train/validation gap | 0.0913 ± 0.0041 |
| language-routing accuracy | 1.0000 ± 0.0000 |
| test AUROC, vi / en / zh | 0.5310 ± 0.0066 / 0.6324 ± 0.0064 / 0.7013 ± 0.0022 |
| refusal F1 @ τ=0.5, vi / en / zh | 0.0370 ± 0.0378 / 0.5444 ± 0.0267 / 0.7240 ± 0.0208 |

These are the values after the Flaw 4b pooling fix; the first version of this
study, run on the unmasked representation, gave train 0.7411 ± 0.0043, validation
0.6477 ± 0.0055, test 0.6493 ± 0.0040 and a gap of 0.0933 ± 0.0096.

Two consequences. (i) The regularisation gain is not a lucky seed: the gap is
stable at 0.091 ± 0.004, well below the 0.1500 the unregularised head showed.
(ii) Vietnamese refusal F1 at the global threshold has a standard
deviation *larger than its own mean*, so τ=0.5 is not merely poor for Vietnamese
but unstable — which strengthens, rather than weakens, the per-language-τ
recommendation. Zero variance in language routing confirms the analytical claim
that it is seed-independent.

**Calibrated operating points, same five seeds (closes the mixed-provenance
comparison).** The paper originally reported a five-seed uncalibrated baseline
against a *single-seed* calibration, which is not apples-to-apples, and quoted
2.3% Vietnamese abstention (five-seed head) next to 0.7% (deployed router). The
study now fits temperature and per-language thresholds inside the same loop, via
`calibrate_and_score()` (which mirrors `scripts/per_language_calibration.py`
exactly: same logit difference `z1 - z0`, same 0.95 TPR target):

| operating point | vi | en | zh |
|---|---|---|---|
| τ = 0.5 | 0.0512 ± 0.0639 | 0.5299 ± 0.0195 | 0.7315 ± 0.0103 |
| one global τ* = 0.3520 ± 0.0128 | 0.5632 ± 0.0047 | 0.5769 ± 0.0080 | 0.7488 ± 0.0070 |
| per-language τ* = 0.3876 ± 0.0075 / 0.3129 ± 0.0141 / 0.3907 ± 0.0569 | 0.5675 ± 0.0025 | 0.5764 ± 0.0054 | 0.7532 ± 0.0094 |

Test refusal F1, mean ± std over five seeds. The conclusion is unchanged and now
internally consistent: calibration recovers Vietnamese refusal completely
(0.05 → 0.57) while the per-language gain over one global τ is small
(+0.004 vi, −0.001 en, +0.004 zh), and abstention rate at τ = 0.5 is
2.3 ± 2.6% (vi), 50.9 ± 5.4% (en), 68.7 ± 4.4% (zh) against impossible shares of
38.8% / 37.6% / 59.3%.

**Bug found while building this.** `threshold_for_tpr` returned the ROC threshold
verbatim, but `roc_curve` counts a positive at `score >= thr` while the deployed
scorer flags at `score > tau` (`operating_point`, `expected_cost`). With ties at
the threshold the fitted τ therefore under-delivered its TPR target. It now
returns `nextafter(thr, -inf)`. No reported figure moved (the real probability
vectors have no ties at τ), which is the check that it was a latent edge case and
not a silent mismeasurement; `tests/test_router_seed_study.py` pins the
invariant.

## Flaw 4b — the router's input depended on the batch, not on the prompt

Found while fixing the residual "reported operating point is uncalibrated" item.

**The bug.** Both hidden-state paths pooled with `h.float().mean(dim=1)`, which
averages over *every* sequence position including left-padding. The number of pad
tokens a row receives is set by the longest prompt in its batch, so the pooled
vector was a function of batching. Measured by
`scripts/hidden_pooling_check.py` on the ViQuAD test split (24 prompts):

| pooling | max abs difference, batch 8 vs 32 | relative |
|---|---|---|
| `mean(dim=1)` (old) | **24.32** | 1.2e-01 |
| masked mean | 0.639 | 3.7e-03 |
| masked mean + mask-derived `position_ids` | **0.380** | 2.2e-03 |

against a mean magnitude of 1.1, and 2.2e-03 is the bf16 resolution — i.e. the
corrected form is batch-invariant up to rounding.

**Why it mattered.** `train_abstention_router` extracts at
`--hidden-batch-size 8`, while `MoEEngine` chunks at 32. The deployed router was
therefore scored, in Table 3, on a representation it was never trained on: at
τ = 0.5 the old pipeline reported 519 abstentions and a Vietnamese abstain rate
of 12.9%, while the batch-8 representation the router actually learned gives
0.7%. The second half of the bug is `position_ids`: Qwen2 defaults to
`arange(seq_len)`, so with left padding every real token's RoPE phase shifted by
the pad count.

**The fix.** `src/moe_router.pool_last_layers` and `position_ids_from_mask` are
now the single implementation, called by both `extract_hidden` and
`MoEEngine.pooled_hidden_states`. The cache filename carries
`POOL_SCHEMA = "masked"`, so a stale unmasked cache is invalidated rather than
silently reused as if it came from the current code.

**Consequences, measured after re-extraction and retraining** (the representation
change invalidates the old head, so the router was retrained from the corrected
cached states and all downstream artefacts regenerated):

| quantity | before (unmasked) | after (masked) |
|---|---|---|
| train AUROC | 0.7411 ± 0.0043 | 0.7642 ± 0.0037 |
| validation AUROC | 0.6477 ± 0.0055 | 0.6728 ± 0.0018 |
| test AUROC | 0.6493 ± 0.0040 | 0.6582 ± 0.0020 |
| train/val gap | 0.0933 ± 0.0096 | 0.0913 ± 0.0041 |
| test AUROC vi / en / zh | 0.5272 / 0.6203 / 0.6893 | 0.5310 / 0.6324 / 0.7013 |
| per-language τ* | 0.388 / 0.313 / 0.391 | 0.373 / 0.322 / 0.380 |
| temperature T | 1.25 ± 0.04 | 1.19 ± 0.06 |
| Table 3 matrix @ τ=0.5 | [[151,0,0,24],[0,188,0,124],[0,0,63,79],[98,76,40,292]] | [[174,0,0,1],[0,186,0,126],[0,0,68,74],[109,72,38,287]] |

Every qualitative conclusion survives: routing is still exact, Vietnamese
abstention is still chance (0.531), the gap is still roughly halved but not
closed, and calibration still recovers Vietnamese refusal (0.04 → 0.56). One
finding got weaker and is now stated as measured: temperature scaling no longer
improves ECE on the deployed router's calibration split (0.050 → 0.055, was
0.037 → 0.029), so the paper says calibration buys the *threshold*, not sharper
probabilities.

**Residual point closed.** Table 3 now names its operating point and quantifies
the alternative: τ = 0.5 gives branch accuracy 0.630 and abstention F1 0.578,
while the calibrated per-language thresholds reach F1 0.636 but over-refuse
(87.1% abstention, accuracy 0.520). τ = 0.5 therefore carries the end-to-end
figures as an *informed* choice — it is the better branch-accuracy point — and
τ* is reported as the high-recall alternative, instead of the choice being left
implicit. Artefact: `results/confusion_at_operating_point.json`.

**Guard.** `tests/test_hidden_pooling.py` pins the masked/position-aware form,
asserts the two production call sites cannot regress to the unmasked mean, and
checks the cache schema is in the filename.

**A single global `tau` is wrong per language**, which is the substantive
finding. On the test split, at the hardcoded `tau = 0.5`:

| lang | AUROC | abstain rate | refusal F1 at `tau=0.5` | at global calibrated `tau` | at per-language `tau*` |
|---|---|---|---|---|---|
| vi | 0.5320 | 0.007 | **0.0000** | 0.5561 | **0.5662** |
| en | 0.6225 | 0.452 | 0.5169 | 0.5840 | 0.5840 |
| zh | 0.6877 | 0.719 | 0.7380 | 0.7514 | **0.7653** |

Per-language thresholds `tau* = 0.38 (vi), 0.31 (en), 0.45 (zh)` were fitted on
each language's own validation rows. Vietnamese abstention stays at AUROC 0.53 —
chance — at every threshold, because calibration can move the operating point but
cannot create signal the representation does not carry.
