"""Measure peak GPU memory of one end-to-end MoE answer (batch 1, greedy 64 tokens).

The paper reports the deployment footprint of the routed pipeline. The
parameter counts are fixed by the adapters/router, but the peak inference
memory was previously quoted without a committed measurement. This script
measures it on the available device and writes

    evaluation/results/inference_memory.json

so the figure can be traced to a run.

What is measured
----------------
* adapter parameters (sum over the three LoRA experts) and router parameters,
* ``torch.cuda.max_memory_allocated`` / ``max_memory_reserved`` around a single
  ``batch_size=1`` greedy generation of ``max_new_tokens = 64`` through the
  routed pipeline (abstention in ``template`` mode, so abstained prompts would
  not generate at all -- the prompt used here is answerable).

Usage:
    python -m evaluation.measure_inference_memory            # first ViQuAD test prompt
    python -m evaluation.measure_inference_memory --index 5
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict

import torch
from safetensors.torch import load_file

from src.moe_inference import MoEEngine, load_expert_paths

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: Committed routing config (see evaluation/eval_moe_pipeline.py for why the
#: canonical copy lives under configs/ rather than inside the ignored outputs/).
MOE_CONFIG = os.path.join(REPO_ROOT, "configs/moe_config.json")
if not os.path.exists(MOE_CONFIG):
    MOE_CONFIG = os.path.join(
        REPO_ROOT, "outputs/dpo_lora_moe_qwen2_5_0_5b/moe_config.json"
    )
OUT_PATH = os.path.join(REPO_ROOT, "evaluation/results/inference_memory.json")
TEST_FILE = os.path.join(REPO_ROOT, "data/preference/dpo_test.jsonl")


def adapter_params(path: str) -> int:
    """Trainable parameters of one LoRA adapter directory."""
    total = 0
    for fname in ("adapter_model.safetensors", "adapter_model.bin"):
        fpath = os.path.join(path, fname)
        if os.path.exists(fpath):
            tensors = (load_file(fpath) if fname.endswith(".safetensors")
                       else torch.load(fpath, map_location="cpu"))
            total = sum(int(t.numel()) for t in tensors.values())
            break
    return total


def router_params(path: str) -> int:
    payload: Dict[str, Any] = torch.load(path, map_location="cpu")
    state = payload.get("router_state_dict", payload)
    return sum(int(v.numel()) for v in state.values() if hasattr(v, "numel"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=int, default=0,
                    help="start row index into the ViQuAD test split")
    ap.add_argument("--num-prompts", type=int, default=8,
                    help="number of single-prompt runs; the peak is the max over them")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device available; this measurement needs the GPU")

    with open(MOE_CONFIG, encoding="utf-8") as fh:
        cfg = json.load(fh)
    expert_paths = load_expert_paths(MOE_CONFIG)

    rows = []
    with open(TEST_FILE, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    answerable = [r for r in rows if not r.get("is_impossible")]
    k = max(1, args.num_prompts)
    prompts = [answerable[(args.index + i) % len(answerable)]["prompt"] for i in range(k)]

    n_adapters = sum(
        adapter_params(os.path.join(REPO_ROOT, p)) for p in expert_paths.values()
    )
    n_router = router_params(os.path.join(REPO_ROOT, cfg["router_path"]))

    engine = MoEEngine(
        cfg["base_model"],
        expert_paths,
        cfg["router_path"],
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        abstention_mode=cfg["abstention"]["mode"],
        refusal_text=cfg["abstention"]["refusal_text"],
    )

    torch.cuda.empty_cache()
    runs = []
    for i, prompt in enumerate(prompts):
        torch.cuda.reset_peak_memory_stats()
        out = engine.generate([prompt], tau=cfg["refusal_threshold"], batch_size=1)
        response = out[0].get("response", "")
        n_tok = len(engine.tokenizer(response, add_special_tokens=False)["input_ids"])
        runs.append({
            "run": i,
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1),
            "response_tokens": n_tok,
            "from_template": bool(out[0].get("from_template")),
        })
        print(f"  run {i}: peak_alloc={runs[-1]['peak_allocated_mb']:.1f} MB "
              f"peak_reserved={runs[-1]['peak_reserved_mb']:.1f} MB "
              f"tokens={n_tok}")

    record = {
        "device": torch.cuda.get_device_name(0),
        "device_total_memory_mb": round(
            torch.cuda.get_device_properties(0).total_memory / 2**20, 1
        ),
        "batch_size": 1,
        "max_new_tokens": args.max_new_tokens,
        "num_runs": len(runs),
        "tau": cfg["refusal_threshold"],
        "abstention_mode": cfg["abstention"]["mode"],
        "adapter_parameters": n_adapters,
        "router_parameters": n_router,
        "trainable_parameters": n_adapters + n_router,
        "base_model": cfg["base_model"],
        "prompt_source": (f"data/preference/dpo_test.jsonl answerable rows "
                          f"{args.index}..{args.index + k - 1}"),
        "peak_allocated_mb": max(r["peak_allocated_mb"] for r in runs),
        "peak_reserved_mb": max(r["peak_reserved_mb"] for r in runs),
        "max_response_tokens": max(r["response_tokens"] for r in runs),
        "runs": runs,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2, ensure_ascii=False)
    for key, value in record.items():
        print(f"{key:<28}: {value}")


if __name__ == "__main__":
    main()
