# Grounded Preference Optimization for Reliable Small Language Models in Multilingual Question Answering

[![Venue](https://img.shields.io/badge/Venue-SOICT%202026-blue.svg)](#citation)
[![Paper](https://img.shields.io/badge/Paper-SOICT%202026%20(to%20appear)-red.svg)](#citation)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13%20%2B%20CUDA%2013.0-EE4C2C.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.45.2-FFD21E.svg)](https://github.com/huggingface/transformers)
[![TRL](https://img.shields.io/badge/TRL-0.11.0-1F6FEB.svg)](https://github.com/huggingface/trl)
[![PEFT](https://img.shields.io/badge/PEFT-0.13.2-6E40C9.svg)](https://github.com/huggingface/peft)
[![SLM](https://img.shields.io/badge/Backbone-Qwen2.5--0.5B--Instruct-00A67E.svg)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

**Duc-Y Nguyen** and **Viet-Hang Duong**
Faculty of Computer Science, University of Information Technology, Ho Chi Minh City, Vietnam
Vietnam National University, Ho Chi Minh City, Vietnam
`25730094@ms.uit.edu.vn`, `hangdv@uit.edu.vn`

> Official code, configuration and evaluation artefacts for the SOICT 2026 paper
> *"Grounded Preference Optimization for Reliable Small Language Models in Multilingual
> Question Answering"*.

---

## Overview

Extractive question answering with a **0.5B-parameter** small language model (SLM) must
reproduce the answer span when the passage supports it and **abstain** when it does not.
Plain DPO weights every preference pair equally and lets the policy drift away from the
reference distribution, which leaves the extraction/abstention trade-off uncontrolled.

This repository implements and evaluates **three self-contained mechanisms** that keep
verification and routing local to the model — no reward model, no LLM judge, and no
external verifier at inference time.

### 1. Verifiable-margin-weighted DPO with an NLL anchor

Every preference pair is re-weighted by a **dataset-normalized** function of the
deterministic verifiable reward margin `ΔR(x) = R(y_w | x) − R(y_l | x)`, so `E[w] = 1`
and the effective learning rate is preserved. An **NLL anchor on the chosen response**
(`α_NLL = 1.0`, the RPO-style term exposed by TRL's `rpo_alpha`) counteracts reference
drift.

| Hyper-parameter | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` (494M, hidden size 896, 151,936-token vocabulary) |
| Adapter | LoRA over all linear layers — **8,798,208** trainable parameters per expert |
| Margin weighting | dataset-normalized linear weights (404 distinct values, mean 0.9999) |
| NLL anchor | `α_NLL = 1.0` (`rpo_alpha`) |
| Gradient accumulation | `B = 8` (per-device batch size 1) |
| DPO temperature | `β = 0.1` with the sigmoid loss |
| Learning rate / schedule | `5.0e-7`, cosine, warm-up ratio 0.1 |
| Epochs / sequence length | 3, `max_length = 384` (prompt 320) |
| Precision / memory | BFloat16 prediction, gradient checkpointing, `num_logits_to_keep = 1` |

### 2. Deterministic grounded verifier (offline, CPU only)

Candidates are scored with evidence mined **offline** from the passage together with the
gold span — span match, lexical overlap, gold-span aliases validated against the passage,
mined fact coverage and per-language refusal lexicons:

```
R(y, c) = 0.4 * S + 0.6 * FactCover
```

* `S` (`alias_score`) — 1.0 if the candidate contains a context-verified surface form of
  the gold answer (accent-insensitive), otherwise 0.0.
* `FactCover` (`fact_score`) — share of mined `(subject, relation, object)` triples whose
  object appears in the candidate. For unanswerable items it becomes *groundedness*: the
  share of the candidate's content terms supported by the passage.

It is pure CPU string processing, costs **≈0.54 ms per item** (two candidate scorings) and
is never queried at inference: it is used only to build training pairs. Measured separation
AUROC on the 1,135 multilingual test items (2,270 candidates): **0.922** ViQuAD /
**0.884** SQuAD / **0.998** DuReader, **0.925** pooled.

### 3. Two-axis calibrated router over three LoRA experts

A single MLP over **adapter-free** mean-pooled last-layer hidden states (D = 896) exposes
two heads:

* **Language head** — softmax over `{vi, en, zh}` dispatching to three frozen VR-DPO LoRA
  experts (one frozen 494M backbone + three disjoint adapters, not three model copies).
* **Abstention head** — `P(abstain)`, gated at **τ = 0.5**; above the threshold the request
  is served by a deterministic canonical refusal template (zero generation cost, and it
  cannot hallucinate by construction).

Labels come from ground truth (`lang` / `source_dataset` for the language axis,
`is_impossible` for the abstention axis), and the router is trained on representations
identical to inference time (all adapters disabled). Test language accuracy **1.0**,
abstention AUROC **0.657**, ECE **0.071**, Brier **0.233**.

---

## Repository structure

```
.
├── configs/                      # Version-controlled experiment configuration
│   ├── dpo_config.yaml           #   ViQuAD (vi) VR-DPO run
│   ├── squad_dpo_config.yaml     #   SQuAD (en) VR-DPO run
│   ├── zh_dpo_config.yaml        #   DuReader (zh) VR-DPO run
│   ├── combined_dpo_config.yaml  #   joint multilingual control run
│   └── moe_config.json           #   canonical two-axis router / expert wiring
│
├── src/                          # Importable library (no CLI)
│   ├── evidence_extractor.py     #   offline evidence mining + language detection
│   ├── grounded_reward.py        #   GroundedRewardScorer: R(y,c) = 0.4*S + 0.6*FactCover
│   ├── reward_verifier.py        #   documented alias/fact formula (legacy API)
│   ├── verifiable_pairs.py       #   reward-ranked pair construction + hard-negative mining
│   ├── vr_dpo_trainer.py         #   VRDPOTrainer: margin weighting + NLL anchor loss
│   ├── moe_router.py             #   AbstentionRouter (language head + abstention head)
│   ├── moe_inference.py          #   MoEEngine: router-driven batched generation
│   ├── data_loader.py            #   plain-DPO dataset loading
│   ├── trainer.py                #   plain-DPO baseline trainer
│   └── utils.py                  #   JSONL I/O helpers
│
├── scripts/                      # Data preparation, training and integrity gates
│   ├── download_squad.py         #   fetch SQuAD 2.0 -> data/raw/squad_raw/
│   ├── process_dureader.py       #   DuReader preprocessing -> data/raw/dureader_raw/
│   ├── generate_viquad_dpo.py    #   plain ViQuAD DPO pairs
│   ├── generate_squad_dpo.py     #   plain SQuAD DPO pairs
│   ├── generate_zh_dpo.py        #   plain DuReader DPO pairs
│   ├── generate_verifiable_candidates.py  # sampled candidates + grounded scoring
│   ├── build_abstention_data.py  #   abstention-calibration split
│   ├── merge_dpo_datasets.py     #   combined multilingual split
│   ├── filter_dpo_data.py        #   token-length filtering
│   ├── train_vr_dpo.py           #   train ONE LoRA expert (margin mode / rpo-alpha)
│   ├── train_abstention_router.py#   train the two-axis router MLP
│   ├── train_lora_moe.py         #   legacy 3-phase single-head MoE pipeline
│   ├── run_stage1_main.sh        #   Vi + En + Zh experts end to end, then verify
│   ├── run_ablation_point1.sh    #   vanilla-DPO and margin-only control arms
│   ├── verify_stage1_artifacts.py#   loadability gate on trained adapters
│   ├── check_ablation_integrity.py#  proves the ablation arms differ only in the switch
│   ├── smoke_vr_dpo.py           #   ~1 min CPU check that BOTH mechanisms change the loss
│   └── make_framework_figure.py  #   redraw Figure 1
│
├── evaluation/                   # Reproduction entry points (one per table)
│   ├── benchmark_verifier.py     #   Table 2: verifier separation / P-R-F1 / latency
│   ├── eval_ablation_point1.py   #   Table 1: matched ablation on the full ViQuAD test
│   ├── eval_moe_pipeline.py      #   Table 3: real router, real experts, end to end
│   ├── router_tau_sweep.py       #   coverage/risk curve over tau
│   ├── measure_inference_memory.py#  peak VRAM + parameter accounting
│   ├── eval_all_baselines.py     #   7 models x 4 datasets baseline grid
│   ├── generate_latex_tables.py  #   baseline grid -> LaTeX tables
│   ├── metrics.py                #   EM / overlap-F1 / AUROC / ECE / Brier
│   └── results/                  #   COMMITTED deliverables (JSON, CSV, LaTeX, PNG)
│       ├── ablation_point1_results.json      # Table 1
│       ├── verifier_benchmark_results.json   # Table 2
│       ├── moe_end2end_eval.json             # Table 3
│       ├── confusion_matrix_router.csv       # Table 3
│       ├── router_tau_sweep_test.json
│       ├── inference_memory.json
│       └── all_baselines/all_baselines_results.json
│
├── tests/                        # Unit tests for the reward, trainer and router maths
├── data/preference/              # Committed preference data (plain + verifiable-reward)
├── docs/                         # (git-ignored) internal reports, design notes, manuscripts
├── checkpoints/                  # (git-ignored) ablation arms + ref-logp cache
├── outputs/                      # (git-ignored) trained experts, router, logs
└── requirements.txt              # Exact reproducible environment (see below)
```

**Data vs. artefacts.** `data/preference/` and `evaluation/results/` are committed
deliverables. `data/raw/`, `checkpoints/` and `outputs/` are **git-ignored** and must be
regenerated with the steps below; they hold tens of MB of raw dumps and hundreds of MB of
adapter weights respectively.

---

## Environment setup

The paper's numbers were produced on **one NVIDIA GeForce RTX 3060 (12 GB) under WSL2**
with BFloat16. Everything — pair construction, training, routing and inference — fits in
that envelope; `num_logits_to_keep = 1` is what makes per-device batch size 1 feasible.

```bash
git clone https://github.com/ducy11/slm-dpo-verifiable-rewards.git
cd slm-dpo-verifiable-rewards

python3 -m venv .venv
source .venv/bin/activate          # Windows/WSL: source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Key pinned versions

| Package | Pin | Why it matters |
|---|---|---|
| `torch` | `2.13.0+cu130` | CUDA 13.0 wheel index (`--extra-index-url` in `requirements.txt`) |
| `transformers` | `4.45.2` | `Trainer` API used by the trainer override |
| `trl` | `0.11.0` | **Load-bearing.** `src/vr_dpo_trainer.py` overrides `DPOTrainer.get_batch_loss_metrics`. TRL ≥ 0.12 moved that logic to `_compute_loss` and dropped `DPOConfig.rpo_alpha` / `max_prompt_length`, so an upgrade silently degrades training to *plain DPO* while `variant.json` still claims `margin_mode=linear, rpo_alpha=1.0`. |
| `peft` | `0.13.2` | LoRA adapters |
| `datasets` | `5.0.0` | Dataset loading / caching |
| `huggingface_hub` | `0.26.5` | Whatever `trl 0.11.0` resolves to |
| `tokenizers` | `0.20.3` | Pinned with `transformers` |
| `accelerate` | `1.14.0` | Trainer backend |
| `numpy` | `2.4.4` | `--resume` needs the numpy RNG allowlist (see `train_vr_dpo.py`) |
| `python-docx` | `1.2.0` | Only for regenerating the paper `.docx` |
| `wandb` | *not installed* | All configs ship with `report_to: "none"`; the runs were fully offline |

> **Do not unpin TRL.** After touching `requirements.txt`, run
> `python -m scripts.smoke_vr_dpo`: it fails if the trainer override stops being called or
> if either mechanism stops changing the loss.

### Hardware / CUDA notes

* `requirements.txt` adds `--extra-index-url https://download.pytorch.org/whl/cu130`. `torch`,
  `torchvision` and `torchaudio` must share the same CUDA major version, otherwise
  `torchvision` raises at import and `transformers` / `trl` fail to import — which surfaces
  as a pytest *collection* error rather than an obvious torch problem.
* Do **not** export `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before DPO training.
  The `log_softmax` over the 151,936-token vocabulary needs a ~430 MiB contiguous block that
  `expandable_segments` fails to map on this WSL/CUDA setup. Both shell drivers `unset` it
  explicitly.
* Long runs on WSL2 are terminated without a traceback. Every driver script is therefore
  resumable (`--resume`, per-split caches, `save_steps: 10`).

### Optional environment variables

No token is required to reproduce the paper — every dataset and checkpoint is public. If
you hit a rate limit (or want to relocate the Hugging Face cache), copy the template:

```bash
cp .env.example .env      # .env is git-ignored; never commit a real token
```

| Variable | Effect |
|---|---|
| `HF_TOKEN` | Read automatically by `huggingface_hub`; only needed for gated assets or rate limits |
| `HF_HOME` | Relocates the model/dataset cache (useful to keep the WSL ext4 image small) |
| `WANDB_API_KEY` / `WANDB_MODE` | Optional tracker; the paper's runs used `report_to: "none"` |

---

## Reproducibility

The four steps below reproduce **Table 1** (ViQuAD preference-optimization ablation),
**Table 2** (grounded-verifier effectiveness/efficiency) and **Table 3** (router confusion
matrix and calibration). Datasets are ordered by cost: Step 1a is skippable, because the
plain preference splits consumed by Step 1c/1d are already committed under
`data/preference/`.

### Step 1 — Data preparation and the offline verifier

```bash
# 1a. Raw text dumps (all public; written to data/raw/, which is git-ignored)
python -m scripts.download_squad          # SQuAD 2.0 -> data/raw/squad_raw/data/*.parquet
python -m scripts.process_dureader        # DuReader  -> data/raw/dureader_raw/data/*.parquet
#     UIT-ViQuAD 2.0: download the official train/dev/test JSON from
#     https://github.com/tuanbc88/ai_question_answering, place it beside
#     data/raw/viquad_raw/process_viquad.py and run:
python data/raw/viquad_raw/process_viquad.py     # -> "UIT-ViQuAD 2.0"/ HuggingFace DatasetDict

# 1b. Plain DPO pairs: chosen = gold span (or the language's refusal string),
#     rejected = hallucination sampled from the base SLM at T = 0.8 with no
#     abstention instruction in the prompt.
python -m scripts.generate_viquad_dpo --n-samples 5000 --batch-size 32
python -m scripts.generate_squad_dpo  --n-samples 5000 --batch-size 32
python -m scripts.generate_zh_dpo     --n-samples 5000 --batch-size 8
python -m scripts.merge_dpo_datasets              # combined multilingual split

# 1c. Verifiable-reward pairs: sample K=4 candidates per question, mine the evidence
#     from the passage + gold span, score with R(y,c), keep the confident-wrong
#     hard negative.  Mean reward margins 0.77-0.82, 0% degenerate pairs.
python -m scripts.generate_verifiable_candidates --lang all --k 4 \
    --alias-weight 0.4 --fact-weight 0.6
python -m scripts.build_abstention_data           # abstention-calibration split

# 1d. Grounded verifier on the 1,135 test items / 2,270 candidates (CPU only) -> Table 2
python -m evaluation.benchmark_verifier
```

Outputs: `data/raw/*_triplets.jsonl` (ignored), `data/preference/**` (committed) and
`evaluation/results/verifier_benchmark_results.json` (Table 2 deliverable).

### Step 2 — Train the LoRA experts (margin-weighted DPO + NLL anchor)

Each expert differs from its plain-DPO baseline **only** in the two mechanisms under study,
so `--margin-mode` and `--rpo-alpha` are the only switches:

```bash
# The paper's method: dataset-normalized margin weights + NLL anchor
# (margin=linear, rpo_alpha=1.0) for vi, en and zh, then a loadability gate.
bash scripts/run_stage1_main.sh
#  -> outputs/vr_dpo_vi_margin_anchor/final
#  -> outputs/vr_dpo_en_margin_anchor/final
#  -> outputs/vr_dpo_zh_margin_anchor/final

# Single expert, explicit flags (what the driver runs under the hood):
python -m scripts.train_vr_dpo --config configs/dpo_config.yaml --lang vi \
    --tag margin_anchor --margin-mode linear --rpo-alpha 1.0

# Matched control arms for Table 1 on exactly the same data, seed and LoRA rank:
#   Run A  vanilla DPO  --margin-mode none   --rpo-alpha 0.0   (neither mechanism)
#   Run B  margin-only  --margin-mode linear --rpo-alpha 0.0   (weighting, no anchor)
bash scripts/run_ablation_point1.sh

# Prove the arms differ in the switch and in nothing else (exit 1 otherwise):
python -m scripts.check_ablation_integrity
```

Both drivers are **resumable** (`--resume`, `save_steps: 10`, shared reference-log-prob
cache) because the WSL2 host terminates long processes without a traceback, and both `unset
PYTORCH_CUDA_ALLOC_CONF`. Before investing GPU hours, verify the loss path on CPU:

```bash
python -m scripts.smoke_vr_dpo     # ~1 min: fails if the TRL override is not called
```

### Step 3 — Train the two-axis router

The router consumes **adapter-free** mean-pooled last-layer hidden states from the frozen
base model, exactly as at inference time, and learns both heads from ground-truth labels
(`lang` / `source_dataset`, `is_impossible`):

```bash
python -m scripts.train_abstention_router
#  -> outputs/dpo_lora_moe_qwen2_5_0_5b/router/abstention_router.pt
#  -> outputs/dpo_lora_moe_qwen2_5_0_5b/router/cache/   (hidden states, reused on re-runs)
```

The expert wiring the evaluator reads is the committed `configs/moe_config.json`
(τ = 0.5, `abstention.mode = "template"`). The three expert paths inside it are produced by
Step 2; the router path is produced here. Hidden states are cached so the (cheap) MLP can be
retrained without redoing the (expensive) forward passes.

### Step 4 — Reproduce the paper tables

```bash
# --- Table 1: matched ViQuAD ablation (SFT reference + vanilla / margin-only / margin+NLL)
#     4 arms x 3 splits is ~80 min of GPU; each (arm, split) row is cached as soon as it
#     is scored, so an interrupted run resumes instead of restarting.
python -m evaluation.eval_ablation_point1
#  -> evaluation/results/ablation_point1_results.json

# --- Table 2: grounded verifier (CPU only, no GPU needed)
python -m evaluation.benchmark_verifier
#  -> evaluation/results/verifier_benchmark_results.json

# --- Table 3: real router + real experts over all 1,135 test items
python -m evaluation.eval_moe_pipeline           # tau: --tau > config refusal_threshold
                                                 #      > the router's calibrated tau
#  -> evaluation/results/moe_end2end_eval.json
#  -> evaluation/results/confusion_matrix_router.csv
python -m evaluation.router_tau_sweep            # coverage/risk at tau = 0.5 / 0.85 / 0.3
python -m evaluation.measure_inference_memory    # peak VRAM, adapter/router parameter counts

# --- Supporting baseline grid (7 models x 4 datasets) and its LaTeX tables
python -m evaluation.eval_all_baselines --measure-latency
python -m evaluation.generate_latex_tables
```

### Step 5 — Robustness refactor (multi-seed, multilingual metrics, Pareto, calibration)

These address the five flaws catalogued in [`AUDIT.md`](AUDIT.md). All new modules
are CPU-unit-tested and framework-light; the heavy parts reuse the existing
pipeline.

```bash
# --- Multi-seed study: mean +/- std + paired bootstrap / Welch significance gate
#     Trains the proposed arm and a vanilla-DPO baseline per seed, evaluates each
#     with language-specific EM/F1, then prints the aggregation table.
bash scripts/run_multiseed_eval.sh                       # default 5 seeds
SEEDS="42 1337" LANGS="vi" bash scripts/run_multiseed_eval.sh
DETERMINISTIC=1 bash scripts/run_multiseed_eval.sh       # cuDNN determinism (~10-30% slower)
DETERMINISTIC=1 ALLOW_NON_DETERMINISTIC_FALLBACK=1 \
    bash scripts/run_multiseed_eval.sh                   # warn + fall back, never abort
CORRECTION=bonferroni bash scripts/run_multiseed_eval.sh # conservative FWER (default fdr_bh)
#  -> evaluation/results/multiseed/results.json
#  -> evaluation/results/multiseed/aggregation.{json,md,tex}
#  -> results/multi_seed_comparison.json  (SciPy stats artefact, step 5 above)
#  -> results/multi_seed_report.md
# SLURM array (one seed per task) + dependent aggregation job:
mkdir -p logs && JID=$(sbatch --parsable scripts/run_multiseed_eval.slurm)
sbatch --dependency=afterok:$JID scripts/run_multiseed_eval.slurm aggregate

# --- Multi-seed replication of Table 1 (the ViQuAD ablation, 3 arms x N seeds).
#     Same protocol as scripts/run_ablation_point1.sh, repeated per seed; the
#     metric code is imported from evaluation.eval_ablation_point1 so rows stay
#     comparable with the single-run table.
bash scripts/run_multiseed_ablation.sh                   # 3 seeds x 3 arms
SEEDS="42 1337 2024 7 99" bash scripts/run_multiseed_ablation.sh
ARMS="vanilla_dpo margin_only" bash scripts/run_multiseed_ablation.sh
#  -> checkpoints/multiseed/<arm>_s<seed>/final
python -m scripts.multiseed_ablation_eval                # per-seed metrics (ViQuAD)
#  -> evaluation/results/multiseed/ablation_per_seed.json (+ _detail.json)
python -m scripts.statistical_evaluation \
    --results evaluation/results/multiseed/ablation_per_seed.json \
    --proposed margin_only --baseline vanilla_dpo \
    --metrics EM Acc F1 Refusal_F1 --correction fdr_bh --out-dir results
#  -> results/multi_seed_report.md, results/multi_seed_comparison.json

# --- Same protocol for Chinese, scored with the language-aware tokenizer.
#     The whitespace scorer of the original harness collapses a run of Han
#     characters into one token, which is why DuReader F1 sat at ~0.06; the
#     multilingual backend is a measurement instead of a tokenizer artefact.
LANG=zh CKPT_ROOT=checkpoints/multiseed_zh SEEDS="42" \
    bash scripts/run_multiseed_ablation.sh
python -m scripts.multiseed_ablation_eval \
    --adapter-root checkpoints/multiseed_zh --datasets DuReader \
    --metric-backend multilingual \
    --output evaluation/results/multiseed_zh/ablation_per_seed.json

# --- Tokenizer fertility (CPU only): tokens per character/word of the gold
#     answers, i.e. the tokenizer-imposed ceiling on span metrics.
python -m evaluation.tokenizer_fertility
#  -> results/tokenizer_fertility.json

# --- Statistical layer alone (SciPy): paired t-test AND Wilcoxon reported side
#     by side, Student-t & bootstrap 95% CIs, Cohen's d, raw + FDR/Bonferroni
#     adjusted p-values, and a markdown report stating whether
#     "margin weighting > vanilla DPO" holds.
python -m scripts.statistical_evaluation \
    --results evaluation/results/multiseed/results.json \
    --proposed proposed --baseline vanilla_dpo \
    --correction fdr_bh --out-dir results

# --- Pareto sweep over (margin strength gamma, NLL-anchor alpha)
bash scripts/run_pareto_frontier.sh                      # trains + evaluates the grid
RESULTS=evaluation/results/pareto/points.json \
  bash scripts/run_pareto_frontier.sh --offline           # frontier from cached metrics
#  -> evaluation/results/pareto/pareto.{json,md}

# --- Same sweep, spread over the ablation evaluator so every grid point is
#     scored with the same metric code as Table 1. The ablation arms already
#     trained are the (gamma 1, alpha 0) and (gamma 1, alpha 1) points and are
#     NOT retrained: `power` with gamma = 1 reproduces `linear`, and uniform
#     weights are `margin-mode none`.
POINTS="g0_a1:0:1 g1_a0.25:1:0.25 g1_a0.5:1:0.5 g2_a1:2:1" \
    bash scripts/run_pareto_points.sh
python -m scripts.multiseed_ablation_eval \
    --adapter-root checkpoints/pareto --arms g0_a1 g1_a0.25 g1_a0.5 g2_a1 \
    --datasets ViQuAD --metric-backend legacy \
    --output evaluation/results/pareto/points_per_seed.json
python -m scripts.pareto_points \
    --inputs evaluation/results/multiseed/ablation_per_seed.json \
             evaluation/results/pareto/points_per_seed.json \
    --output evaluation/results/pareto/points.json
#  -> .../points.json (flat, for pareto_sweep) and .../points_full.json (mean±std)
python -m scripts.pareto_sweep --gammas 0 1 2 --alphas 0 0.25 0.5 1 \
    --results evaluation/results/pareto/points.json \
    --out-dir evaluation/results/pareto

# --- Reference-free pair generation (removes the gold-span reward leak)
python -m scripts.generate_verifiable_candidates --lang vi --reward-mode context

# --- Re-train an expert with dynamic gradient balancing + language scaling
python -m scripts.train_vr_dpo --config configs/dpo_config.yaml --lang vi \
    --margin-mode power --margin-gamma 1.0 --rpo-alpha 1.0 \
    --grad-balancer gradnorm --lora-preset large --seed 42 --data-seed 42
```

The statistical report now reports **both** the paired Student's *t*-test and the
Wilcoxon signed-rank test side by side (the primary test is chosen by a
Shapiro-Wilk screen, but at `N <= 5` the screen has little power so the secondary
test is always shown), and corrects for **multiple testing** across the metrics
with `statsmodels.stats.multitest.multipletests` (FDR/Benjamini-Hochberg by
default, `CORRECTION=bonferroni` for FWER; native SciPy-compatible fallback).
Its tables carry raw *and* adjusted p-values, and the `*`/`**` markers reflect
the adjusted thresholds.

Determinism is **warn-only**: `DETERMINISTIC=1` enables deterministic
cuDNN/PyTorch kernels (a ~10-30 % GPU overhead advisory is logged), and
`ALLOW_NON_DETERMINISTIC_FALLBACK=1` (or `--warn-deterministic`) lets operations
with no deterministic kernel fall back — PyTorch names each op it warns about
instead of raising, so a long run cannot die mid-epoch.

New modules: `evaluation/statistics.py`, `evaluation/multilingual_metrics.py`,
`evaluation/calibration.py`, `src/gradient_balancing.py`, `src/context_verifier.py`,
`src/lora_config.py`, `src/lang_balancing.py`, `scripts/statistical_evaluation.py`
(SciPy paired tests + `results/multi_seed_report.md`), `scripts/multiseed_eval.py`
and `scripts/multiseed_ablation_eval.py` (per-seed metrics; the latter reuses the
Point-1 ablation's own metric code) plus the drivers
`scripts/run_multiseed_eval.sh` / `scripts/run_multiseed_ablation.sh`.

### Artefact → table map

| Paper artefact | Command | Committed file |
|---|---|---|
| Table 1 — ViQuAD preference-optimization ablation | `evaluation.eval_ablation_point1` | `evaluation/results/ablation_point1_results.json` |
| Table 1 (multi-seed) — Mean ± Std + significance | `scripts.run_multiseed_ablation` + `scripts.multiseed_ablation_eval` | `evaluation/results/multiseed/ablation_per_seed.json`, `results/multi_seed_report.md` |
| Section 4.3 — Pareto surface + operating point | `scripts.pareto_points` + `scripts.pareto_sweep` | `evaluation/results/pareto/points_seed42.json`, `pareto.{json,md}` |
| Section 4.4 — grounding vs memorisation probe | `scripts.faithfulness_probe` | `evaluation/results/faithfulness/vi_{base,vanilla_s42,margin_nll_s42}.json` |
| Section 4.4 — gold-span vs reference-free verifier | `scripts.verifier_leakage_audit` | `results/verifier_leakage.json` |
| Section 4.5 — per-language abstention calibration | `scripts.train_abstention_router`, `scripts.per_language_calibration` | `outputs/dpo_lora_moe_qwen2_5_0_5b/router/router_report.json`, `results/per_language_calibration.json` |
| Section 4.5 — abstention-head seed study (5 seeds) | `scripts.router_seed_study` | `results/router_seed_study.json` |
| Section 4.5 — confusion matrix at a stated operating point | `scripts.confusion_at_operating_point` | `results/confusion_at_operating_point.json` |
| Pooling batch-invariance measurement | `scripts.hidden_pooling_check` | (prints; see `AUDIT.md`, Flaw 4b) |
| Section 4.5 — tokenizer fertility + Chinese re-score | `evaluation.tokenizer_fertility`, `scripts.multiseed_ablation_eval --metric-backend multilingual` | `results/tokenizer_fertility.json`, `evaluation/results/multiseed_zh/ablation_per_seed{,_legacy}.json` |
| Section 4.6 — ROUGE-L (token + character granularity) | `scripts.rouge_l_ablation` | `results/rouge_l_ablation.json`, `evaluation/results/responses/*.json` |
| Table 2 — grounded verifier (AUROC / P-R-F1 / latency) | `evaluation.benchmark_verifier` | `evaluation/results/verifier_benchmark_results.json` |
| Table 3 — routing confusion matrix + calibration | `evaluation.eval_moe_pipeline` | `evaluation/results/moe_end2end_eval.json`, `confusion_matrix_router.csv` |
| Coverage/risk at τ ∈ {0.3, 0.5, 0.85} | `evaluation.router_tau_sweep` | `evaluation/results/router_tau_sweep_test.json` |
| Deployment cost (peak VRAM, parameters) | `evaluation.measure_inference_memory` | `evaluation/results/inference_memory.json` |
| Multilingual baseline grid | `evaluation.eval_all_baselines` | `evaluation/results/all_baselines/all_baselines_results.json` |
| Multi-seed significance (SciPy) | `scripts.statistical_evaluation` | `results/multi_seed_comparison.json`, `results/multi_seed_report.md` |

### Unit tests

```bash
python -m pytest             # pytest.ini pins testpaths=tests, pythonpath=.
```

`tests/` covers the verifiable-reward maths, reward-ranked pair construction, the
margin-weighting / NLL-anchor loss path, the router heads and the Stage-1 artifact gate.

---

## Scope, limitations and honest reporting

These are the caveats the paper itself states; they are repeated here so a reader of the
artefact is not misled by a single headline number.

* **The ViQuAD ablation is multi-seed; the rest of the paper is still single-run.** Table 1 is
  reported as mean ± std over three independent seeds (42, 1337, 2024), with a paired
  Student's *t*-test and a Wilcoxon signed-rank test side by side, Benjamini–Hochberg
  correction across the four metrics and α = 0.05. The replication **refutes** the original
  one-point EM claim: EM 0.211 ± 0.006 → 0.217 ± 0.006 (Δ = +0.006, q₁ = 0.151) is inside
  seed noise, while the lenient-Accuracy and token-F1 gains (Δ = +0.023 and +0.017,
  q < 0.05) and the refusal-F1 regression (Δ = −0.061) do hold. The verifier, router and
  end-to-end numbers remain single-seed and are labelled as such in the paper.
  → Artefacts: `evaluation/results/multiseed/ablation_per_seed.json`,
  [`results/multi_seed_report.md`](results/multi_seed_report.md) (margin weighting) and
  [`results/anchor/multi_seed_report.md`](results/anchor/multi_seed_report.md) (NLL anchor);
  reproduce with `bash scripts/run_multiseed_ablation.sh` then
  `bash scripts/run_multiseed_ablation_stats.sh`. See
  [`AUDIT.md`](AUDIT.md) (Flaw 1) for the mapping from the flaw to these artefacts.
* **The two mechanisms move in opposite directions.** Margin weighting *lowers* every
  refusal metric on ViQuAD relative to vanilla DPO (Ref F1 0.264 ± 0.022 → 0.203 ± 0.013);
  the NLL anchor then more than doubles Ref F1 (0.203 ± 0.013 → 0.414 ± 0.003) at a strict-EM
  cost (0.217 ± 0.006 → 0.175 ± 0.003). This is
  a genuine extraction/refusal trade-off, not a free improvement.
* **Only `α_NLL ∈ {0, 1}` was tested**, so no intermediate operating point is known, and
  because no arm pairs the anchor with unweighted DPO the anchor's effect is identified only
  *conditionally on margin weighting*.
* **Known weak spots.** Vietnamese abstention is close to chance (per-split AUROC 0.518);
  Chinese span extraction is near zero (EM 0.000, F1 0.06) though refusal is strong (0.961);
  the abstention head overfits (train AUROC 0.799 → validation 0.649, test 0.657).
  → **Root cause quantified**: the 151,936-token vocabulary is English-dominated, so a
  Chinese gold answer costs 25.07 tokens (vs 5.09 for English) and none is a single token —
  see `results/tokenizer_fertility.json`, `python -m evaluation.tokenizer_fertility`, and
  Section 4.5 of the paper. **Partly a scoring artefact**: on all three trained zh arms
  (`evaluation/results/multiseed_zh/ablation_per_seed{,_legacy}.json`) the whitespace scorer
  reports EM = 0 everywhere, while a character-level scorer recovers EM 0.007–0.014 and F1
  0.048–0.064 (vs 0.041–0.057). Refusal metrics are identical either way, and both scorers
  agree the magnitude is negligible — the *claim* holds, the old "EM = 0" wording did not.
* **The reported threshold is fitted per language.** The router stores a
  validation-calibrated threshold, but it is one global FPR-at-95%-TPR value; at
  the hardcoded τ = 0.5 the Vietnamese refusal F1 on the test split is exactly
  zero, and per-language thresholds (τ* = 0.38 vi / 0.31 en / 0.45 zh) lift it to
  0.57. See `results/per_language_calibration.json` and Section 4.5.
* **The router is regularised but still shifted.** Dropout 0.3, LayerNorm, L2
  decay and three-layer hidden-state aggregation halve the train/held-out AUROC
  gap (0.150 → 0.086) without closing it.
* **The verifier cannot always separate candidates:** 14.7 % of test pairs have a
  non-positive reward margin (mean margin 0.688). Such pairs were filtered before weighting,
  so the rectified weighting never fires on them.
* **No LLM judge, reward model or external verifier is used at inference.** The grounded
  reward is computed only during pair construction and is never queried when serving.

## Citation

When you use this code or its artefacts, please cite:

```bibtex
@inproceedings{Nguyen2026GroundedDPO,
  author    = {Nguyen, Duc-Y and Duong, Viet-Hang},
  title     = {Grounded Preference Optimization for Reliable Small Language Models
               in Multilingual Question Answering},
  booktitle = {Proceedings of the 2026 International Symposium on Information
               and Communication Technology (SOICT 2026)},
  series    = {Lecture Notes in Computer Science},
  publisher = {Springer},
  address   = {Ho Chi Minh City, Vietnam},
  year      = {2026},
  note      = {To appear}
}
```

### Datasets and models used

| Resource | Paper | Source |
|---|---|---|
| Qwen2.5-0.5B-Instruct | `yang2024qwen` | <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct> |
| UIT-ViQuAD 2.0 | `nguyen2020viquad` | <https://github.com/tuanbc88/ai_question_answering> |
| SQuAD 2.0 | `rajpurkar2018squad` | <https://huggingface.co/datasets/rajpurkar/squad_v2> |
| DuReader | `he2018dureader` | <https://huggingface.co/datasets/hfl/dureader> |

Please respect each upstream licence when redistributing derived data.

## License

Released under the **MIT License** — see [LICENSE](LICENSE).

Copyright (c) 2026 Nguyen Duc Y.

## Contact

Questions about the method, the code or a failed reproduction attempt are welcome:
**Duc-Y Nguyen** — `25730094@ms.uit.edu.vn` (ORCID pending).
For a bug, please open an issue with the exact command, the commit hash and the full log.

