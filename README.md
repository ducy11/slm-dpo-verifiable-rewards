# Grounded Preference Optimization for Reliable Small Language Models in Multilingual Question Answering

[![Venue](https://img.shields.io/badge/Venue-SOICT%202026-blue.svg)](#citation)
[![Paper](https://img.shields.io/badge/Paper-SOICT%202026%20(CCIS)-red.svg)](#citation)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](requirements.txt)

**Duc-Y Nguyen, Viet-Hang Duong**<br>
Faculty of Computer Science, University of Information Technology (VNU-HCM), Ho Chi Minh City, Vietnam<br>
Corresponding author: Viet-Hang Duong — `hangdv@uit.edu.vn`

Paper ID **6039**, SOICT 2026, to appear in Springer *Communications in Computer and
Information Science* (CCIS), short paper (11 pages).

## Overview

An extractive question-answering model has to do two things that pull in opposite
directions: return the answer span when the context supports it, and refuse when it
does not. At 0.5B parameters, plain DPO leaves that tension uncontrolled, and the
usual fix -- reporting one number that went up -- hides the cost that went down.

This repository holds the code, the training pairs and every artefact behind the
paper's numbers. The paper's claim is deliberately narrow: **it maps the
extraction/abstention surface of a 0.5B model and reports where each mechanism
helps**, not a configuration that improves both axes at once. Six of the seven
operating points on the measured grid are Pareto-optimal and no point dominates
another; two controls (a shared multilingual adapter and a trained SFT arm) score
above the whole tuned grid on the joint H-Macro, and the paper says so.

* Base model: `Qwen/Qwen2.5-0.5B-Instruct` — 494M parameters, 151,936-entry embedding.
* Hardware: everything fits in **12 GB of VRAM on a single NVIDIA RTX 3060**
  (BFloat16, WSL2). No multi-GPU, no hosted inference.
* Datasets: **UIT-ViQuAD 2.0** (vi), **SQuAD 2.0** (en), **DuReader** (zh), each with
  its unanswerable items.

### 1. Verifiable-margin-weighted DPO with an NLL anchor

A preference pair whose two completions are barely separated only injects noise, so
each pair is weighted by its own verifiable margin ΔR, rectified at zero and
normalized over the training set so that the mean weight is 1. The NLL anchor
(α_NLL = 1.0) keeps the policy near the reference and is what buys refusal
behaviour; the paper reports it as a *cost* on strict exact match, not a free gain.
Both switches live in one place (`--margin-mode`, `--rpo-alpha`), which is how the
matched ablation arms differ in the mechanism and in nothing else.

### 2. Deterministic grounded verifier — offline, CPU only

`R(y, c) = 0.4·S(y, c) + 0.6·{FactCover(y, c) if answerable, Grounded(y, c) if impossible}`,
computed from the passage and the gold span by string rules only: no retriever, no
LLM judge, no learned scorer (0.39 ms per extraction, 0.08 ms per candidate). It is
**reference-guided and therefore an oracle-style upper bound inside a controlled
benchmark**, not an open-domain fact checker, and it is **never queried at
inference** — it only decides which pairs survive construction. The paper reports a
reference-free scorer that never sees the gold answer as the sharper comparison on
two of three languages (pooled 0.962 against 0.925).

### 3. Two-axis router over three LoRA experts

One MLP over the frozen backbone's mean-pooled states feeds two heads. Axis 1 picks
the language expert (vi / en / zh, 8.8M parameters each, r=16, α=32); Axis 2 is not
a fourth adapter but an abstention decision at a fixed τ = 0.5 that either routes to
the expert or emits that language's refusal template. The router trains on frozen
hidden states, so the backbone and the experts are untouched by it.


## Repository layout

```
src/                     the method: reward verifier, evidence extraction, the
                         margin-weighted DPO trainer, LoRA/MoE wiring, router
evaluation/              scoring and evaluation code: benchmark_verifier,
                         eval_multi_dataset, calibration, metrics,
                         multilingual_metrics, tokenizer_fertility, ...
  evaluation/results/    every evaluation artefact the paper cites
configs/                 training configurations (DPO, MoE, per language)
data/preference/         the preference pairs that were actually trained on,
                         committed so the pair-construction step can be skipped
results/                 per-seed artefacts: the multi-seed comparison, the
                         router seed study, the calibration grid, the verifier
                         leakage audit, the vocabulary and fertility measurements
tests/                   pytest suite (see "Tests" below)
requirements.txt         pinned, including the load-bearing TRL pin
LICENSE                  MIT
```

### What is deliberately not published

Two directories exist in the author's working copy and are excluded here
(section 8 of `.gitignore`):

* `docs/` — the manuscript sources, the camera-ready PDFs, the publisher's
  guidelines and the administrative forms. None of it is part of the released
  artifact, and the repository builds and runs without it.
* `scripts/` — the sweep drivers, the experiment orchestration, the debugging
  helpers and the manuscript tooling. They are written for one machine (WSL2
  paths, a single RTX 3060, a watchdog and resume protocol for a host that kills
  long processes) and would not run unchanged elsewhere. The method they drive is
  in `src/`, the scoring is in `evaluation/`, the data they consumed is in
  `data/preference/`, and every number they produced is in `results/` and
  `evaluation/results/`.

The consequence is worth stating plainly: the released tree lets you inspect the
method, the scoring code, the training pairs and every artefact, and it lets you
re-run the evaluation, but it does not ship a one-command training driver. The
pytest suite detects the situation (`tests/conftest.py`) and skips exactly the
tests that import the unpublished code instead of failing.

## Environment setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` is fully pinned. Three of those pins are load-bearing rather
than cosmetic, and they are the reason the file is not regenerated casually:

* **`trl==0.11.0`** — `src/vr_dpo_trainer.py` reimplements that version's
  `DPOTrainer.get_batch_loss_metrics` to weight each pair by its verifiable reward
  margin. TRL ≥ 0.12 moved the logic to `_compute_loss` and dropped
  `DPOConfig.rpo_alpha`, so a newer TRL either raises inside `build_dpo_config()`
  or — worse — never calls the override, and training silently runs *plain DPO*
  while the recorded config still claims `margin_mode=linear`.
* **`torch` / `torchvision` / `torchaudio`** — all three must come from the same
  CUDA major (the file points at the CUDA 13.0 wheel index); a mismatch raises at
  import time, which surfaces as a pytest collection error rather than as an
  obvious torch problem.
* **`transformers` / `tokenizers` / `peft` / `huggingface_hub`** — pinned to what
  TRL 0.11.0 resolves against, for the same reason as the TRL pin.

Optional environment variables (`.env.example`) are needed only for a Hugging Face
token on a rate-limited machine and for a W&B key if you re-enable logging; the
configs ship with `report_to: "none"` and none of the paper's numbers need either.

## Reproducing the reported numbers

The training pairs are committed under `data/preference/`, so the expensive
pair-construction step can be skipped and the evaluation can be run directly. Each
row below names the artefact that backs a claim in the paper.

| Paper item | Artefact in this repository | How it is produced |
|---|---|---|
| Table 1 — ViQuAD ablation, mean ± std over three seeds | `evaluation/results/multiseed/ablation_per_seed.json` (+ `_detail.json`) | `python -m evaluation.eval_ablation_point1` per arm, aggregated by the statistical layer |
| Table 2 — verifier effectiveness (separation AUROC, precision/recall/F1) | `evaluation/results/verifier_benchmark_results.json` | `python -m evaluation.benchmark_verifier` (CPU only) |
| Table 3 — router confusion matrix and per-language τ* | `results/confusion_at_operating_point.json`, `results/per_language_calibration.json` | `python -m evaluation.calibration`, then the confusion artefact |
| Pareto surface, six of seven points non-dominated | `evaluation/results/pareto/{pareto,points,points_per_seed}.json` | `python -m evaluation.eval_multi_dataset` per grid point |
| Shared-adapter and SFT controls | `evaluation/results/pareto/sft_per_seed.json`, `evaluation/results/multiseed_zh/` | same protocol, control arms |
| Router seed study (five seeds) | `results/router_seed_study.json` | repeated router training, one seed per run |
| Verifier leakage audit (0.925 upper bound) | `results/verifier_leakage.json` | reference-free vs gold-supervised comparison |
| Tokenizer ceiling for Chinese | `results/tokenizer_fertility.json`, `results/vocab_composition.json` | `python -m evaluation.tokenizer_fertility` |
| 12 GB VRAM claim | `evaluation/results/` (peak-memory logs) | `python -m evaluation.measure_inference_memory` |

### Evaluation entry points

```bash
# Grounded verifier over the ViQuAD test items (CPU only) -> Table 2
python -m evaluation.benchmark_verifier

# Per-language metrics for a trained adapter (EM / F1 / refusal F1)
python -m evaluation.eval_multi_dataset \
    --base-model Qwen/Qwen2.5-0.5B-Instruct \
    --model-path outputs/vr_dpo_vi_margin_anchor/final \
    --output-dir evaluation/results/viquad

# Trade-off curve for one checkpoint
python -m evaluation.eval_model \
    --base-model Qwen/Qwen2.5-0.5B-Instruct \
    --model-path outputs/vr_dpo_vi_margin_anchor/final \
    --test-data data/preference/dpo_test.jsonl \
    --output-dir evaluation/results/viquad

# Threshold calibration and the language-aware Chinese scorer
python -m evaluation.calibration
python -m evaluation.multilingual_metrics      # Han-aware F1 instead of whitespace F1

# Tokenizer fertility and inference memory
python -m evaluation.tokenizer_fertility
python -m evaluation.measure_inference_memory

# Regenerate the LaTeX tables from the artefacts above
python -m evaluation.generate_latex_tables
```

Every module takes `--help`; none of them needs the unpublished `scripts/` tree.

### Tests

```bash
python -m pytest              # 568 tests on the author's checkout
SOICT_SCRIPTS_PUBLISHED=0 python -m pytest   # what a public clone runs
```

`tests/conftest.py` explains the difference: in a checkout without `scripts/`, the
ten test modules that import the sweep code at module level are ignored and the
three that import it inside a test are skipped, so the suite stays green
(251 passed, 66 skipped) rather than reporting collection errors.


## Scope and known limitations

These are the boundaries the paper states, repeated here because they matter more
than the headline numbers:

* **No configuration improves both axes.** Margin weighting buys lenient accuracy
  and token F1 and pays in refusal F1; the NLL anchor does the reverse and more
  than doubles Vietnamese refusal F1 (q = 0.004) at a quantified strict-EM cost.
  The exact-match change of margin weighting (+0.006) is smaller than the seed
  standard deviation and is reported as *not claimed*.
* **Two controls beat the whole tuned grid** on the joint H-Macro (a shared
  multilingual adapter at 0.375 and a trained SFT arm at 0.370, against 0.365–0.368
  for the grid), and the SFT arm also leads on lenient accuracy. Preference
  optimization here buys a controllable family — a surface, a selection rule, and
  routing plus calibrated abstention that a single fine-tuned arm does not expose —
  not a dominating operating point.
* **The verifier's 0.925 separation is an in-benchmark upper bound**, measured with
  access to the gold span at pair-construction time. It is not open-domain factual
  verification and it is never queried at inference.
* **Chinese extraction stays negligible** (EM 0.007–0.014; character-level ROUGE-L
  0.085 against 0.492) because the vocabulary is English-dominated (62.2% pure
  ASCII, 16.9% with any Han character), and **Vietnamese abstention is at chance**
  (AUROC 0.531 ± 0.007) on 111 impossible items out of 10,286.
* **The end-to-end routing is single-run** and the abstention head overfits
  (train-to-test AUROC gap 0.09); effects below the seed standard deviation are not
  called significant anywhere in the paper.

## Citation

```bibtex
@inproceedings{nguyen2026grounded,
  author    = {Nguyen, Duc-Y and Duong, Viet-Hang},
  title     = {Grounded Preference Optimization for Reliable Small Language Models
               in Multilingual Question Answering},
  booktitle = {Proceedings of the 15th International Symposium on Information and
               Communication Technology (SOICT 2026)},
  series    = {Communications in Computer and Information Science},
  publisher = {Springer Nature Singapore},
  address   = {Singapore},
  year      = {2026},
  note      = {Short paper}
}
```

The DOI and page numbers are assigned by Springer after the proceedings are
compiled; this entry is updated when they appear.

## License

MIT — see [LICENSE](LICENSE). The released artefacts (`results/`,
`evaluation/results/`, `data/preference/`) are covered by the same terms; the
datasets they were derived from keep their own licences (UIT-ViQuAD 2.0, SQuAD 2.0,
DuReader), and `Qwen/Qwen2.5-0.5B-Instruct` keeps its own model licence.

## Contact

Viet-Hang Duong (corresponding author) — `hangdv@uit.edu.vn`

