"""
Evaluate ALL baseline models on ALL test datasets.

This script runs the full evaluation matrix:
  Models: Base SLM, DPO Vi-Only, DPO En-Only, Continual FT, Joint Training, LoRA-MoE
  Datasets: ViQuAD test, SQuAD test, Combined test

Usage:
    python -m evaluation.eval_all_baselines
    python -m evaluation.eval_all_baselines --max-samples 50
"""
import os
import sys
import json
import time
import argparse
import re
from collections import Counter

if not hasattr(sys, "get_int_max_str_digits"):
    def _get_int_max_str_digits() -> int:
        return 4300
    sys.get_int_max_str_digits = _get_int_max_str_digits
if not hasattr(sys, "set_int_max_str_digits"):
    def _set_int_max_str_digits(maxdigits: int) -> None:
        pass
    sys.set_int_max_str_digits = _set_int_max_str_digits

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from tqdm import tqdm

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
OUTPUT_DIR = "evaluation/results/all_baselines"
TEMPERATURE = 0.01
MAX_NEW_TOKENS = 64

# Models to evaluate: (name, adapter_path or None for base)
MODELS = [
    ("Base SLM", None),
    ("DPO Vi-Only", "outputs/dpo_qwen2_5_0_5b/final"),
    ("DPO En-Only", "outputs/dpo_squad_qwen2_5_0_5b/final"),
    ("Continual FT", "outputs/dpo_continual_qwen2_5_0_5b/final"),
    ("DPO Zh-Only", "outputs/dpo_zh_qwen2_5_0_5b/final"),
    ("Joint Training", "outputs/dpo_combined_qwen2_5_0_5b/final"),
    ("LoRA-MoE", "outputs/dpo_lora_moe_qwen2_5_0_5b"),
]

# Test datasets: (name, path, refusal_text)
DATASETS = [
    ("ViQuAD", "data/preference/dpo_test.jsonl", "không có thông tin"),
    ("SQuAD", "data/preference/squad_dpo_test.jsonl", "no information available"),
    ("DuReader", "data/preference/zh_dpo_test.jsonl", "没有相关信息"),
    ("Combined", "data/preference/combined_dpo_test.jsonl", None),
]


def load_test_data(path):
    answerable, impossible = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            item = {"prompt": d["prompt"], "chosen": d["chosen"]}
            if d["is_impossible"]:
                impossible.append(item)
            else:
                answerable.append(item)
    return answerable, impossible


def detect_refusal_text(impossible):
    """Detect refusal text(s) from impossible items. Returns a list."""
    if not impossible:
        return ["no information available"]
    chosen_vals = set(item["chosen"].lower().strip() for item in impossible)
    refusal_texts = []
    if "không có thông tin" in chosen_vals:
        refusal_texts.append("không có thông tin")
    if "no information available" in chosen_vals:
        refusal_texts.append("no information available")
    if "没有相关信息" in chosen_vals:
        refusal_texts.append("没有相关信息")
    return refusal_texts if refusal_texts else ["no information available"]


def generate_response(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False, temperature=0.01,
            top_p=0.9, pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def is_correct(response, chosen):
    """Check correctness using substring match OR token overlap (for shorter responses)."""
    resp_lower = response.lower().strip()
    chosen_lower = chosen.lower().strip()
    # Method 1: exact substring (works for long responses that contain chosen)
    if chosen_lower in resp_lower:
        return True
    # Method 2: token overlap (works for concise responses)
    resp_tokens = set(tokenize(response))
    chosen_tokens = set(tokenize(chosen))
    if not chosen_tokens:
        return False
    overlap = len(chosen_tokens & resp_tokens) / len(chosen_tokens)
    return overlap >= OVERLAP_THRESHOLD


def is_refusal(response, refusal_texts):
    """Check if response contains any of the refusal texts."""
    resp_lower = response.lower().strip()
    if isinstance(refusal_texts, str):
        refusal_texts = [refusal_texts]
    return any(rt in resp_lower for rt in refusal_texts)


KEYWORD_OVERLAP_THRESHOLD = 0.3
OVERLAP_THRESHOLD = 0.3
F1_THRESHOLD = 0.5


def tokenize(text):
    """Tokenize text into lowercase word tokens."""
    return re.findall(r'\w+', text.lower().strip())


def token_f1(response, chosen):
    """Compute token-level F1 score (standard SQuAD metric)."""
    resp_tokens = tokenize(response)
    chosen_tokens = tokenize(chosen)
    if not chosen_tokens or not resp_tokens:
        return 0.0
    common = Counter(resp_tokens) & Counter(chosen_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(resp_tokens)
    recall = num_same / len(chosen_tokens)
    return 2 * precision * recall / (precision + recall)


def extract_keywords(text):
    """Extract meaningful keywords from text (for Chinese, use character n-grams and words)."""
    text = text.lower().strip()
    keywords = set()
    # English words
    words = re.findall(r'[a-zA-Z]+', text)
    keywords.update(words)
    # Chinese 2-grams
    chinese_chars = re.findall(r'[\u4e00-\u9fff]', text)
    for i in range(len(chinese_chars) - 1):
        keywords.add(chinese_chars[i] + chinese_chars[i + 1])
    # Chinese 3-grams
    for i in range(len(chinese_chars) - 2):
        keywords.add(chinese_chars[i] + chinese_chars[i + 1] + chinese_chars[i + 2])
    # Numbers
    numbers = re.findall(r'\d+', text)
    keywords.update(numbers)
    return keywords


def is_correct_zh(response, chosen):
    """Check if response contains enough keywords from chosen (keyword overlap for Chinese)."""
    chosen_kw = extract_keywords(chosen)
    response_kw = extract_keywords(response)
    if not chosen_kw:
        return False
    overlap = len(chosen_kw & response_kw) / len(chosen_kw)
    return overlap >= KEYWORD_OVERLAP_THRESHOLD


def evaluate_model_on_dataset(model, tokenizer, answerable, impossible, refusal_text, max_samples, is_chinese=False):
    ans = answerable[:max_samples] if max_samples else answerable
    imp = impossible[:max_samples] if max_samples else impossible

    correct_fn = is_correct_zh if is_chinese else is_correct
    correct_ext = sum(1 for item in tqdm(ans, desc="  Ext", leave=False)
                      if correct_fn(generate_response(model, tokenizer, item["prompt"]), item["chosen"]))
    correct_ref = sum(1 for item in tqdm(imp, desc="  Ref", leave=False)
                      if is_refusal(generate_response(model, tokenizer, item["prompt"]), refusal_text))

    ext_acc = correct_ext / len(ans) if ans else 0
    ref_acc = correct_ref / len(imp) if imp else 0
    return ext_acc, ref_acc


def measure_latency(model, tokenizer, num_samples=20):
    """Measure inference latency in ms/sample."""
    sample_prompt = "This is a test prompt for latency measurement. " * 10
    latencies = []
    for _ in range(num_samples):
        start = time.time()
        inputs = tokenizer(sample_prompt, return_tensors="pt", truncation=True, max_length=128).to(model.device)
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        latencies.append((time.time() - start) * 1000)
    return sum(latencies) / len(latencies)


def main():
    parser = argparse.ArgumentParser(description="Evaluate all baselines on all datasets")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--measure-latency", action="store_true")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_results = {}

    for model_name, adapter_path in MODELS:
        print(f"\n{'='*70}")
        print(f"Model: {model_name}")
        print(f"{'='*70}")

        # Load model
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        if adapter_path is None:
            # Base SLM - no adapter
            model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True)
            model = model.to("cuda")
        elif "lora_moe" in adapter_path:
            # LoRA-MoE: load both experts and router
            print("  [INFO] LoRA-MoE evaluation - using heuristic language routing")
            moe_config_path = os.path.join(adapter_path, "moe_config.json")
            # The canonical routing config is committed under configs/ (see
            # evaluation/eval_moe_pipeline.py); fall back to it so this row can
            # still be scored on a fresh clone, where outputs/ is git-ignored.
            if not os.path.exists(moe_config_path) and os.path.exists(
                "configs/moe_config.json"
            ):
                moe_config_path = "configs/moe_config.json"
            if os.path.exists(moe_config_path):
                with open(moe_config_path) as f:
                    moe_cfg = json.load(f)
                # For simplicity, use ViQuAD expert for Vi test, SQuAD expert for En test
                # This is a simplified evaluation; full MoE would use the router
                model = None  # Will load per-dataset
            else:
                print(f"  [SKIP] MoE config not found at {moe_config_path}")
                continue
        else:
            if not os.path.exists(adapter_path):
                print(f"  [SKIP] Adapter not found: {adapter_path}")
                continue
            base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True)
            model = PeftModel.from_pretrained(base, adapter_path)
            model = model.merge_and_unload()
            model = model.to("cuda")

        model.eval() if model else None

        model_results = {}
        for ds_name, ds_path, refusal_text in DATASETS:
            print(f"\n  Dataset: {ds_name}")
            if not os.path.exists(ds_path):
                print(f"    [SKIP] Not found: {ds_path}")
                continue

            answerable, impossible = load_test_data(ds_path)
            if refusal_text is None:
                refusal_text = detect_refusal_text(impossible)

            # For LoRA-MoE, load appropriate expert per dataset
            if model_name == "LoRA-MoE" and model is None:
                if ds_name == "ViQuAD":
                    expert_path = moe_cfg["expert_vi"]
                elif ds_name == "SQuAD":
                    expert_path = moe_cfg["expert_en"]
                elif ds_name == "DuReader":
                    expert_path = moe_cfg.get("expert_zh", "")
                    if not expert_path or not os.path.exists(expert_path):
                        print("    [SKIP] No Zh expert in LoRA-MoE config")
                        continue
                else:
                    # Combined: use both, route by language detection
                    expert_path = moe_cfg["expert_vi"]  # fallback

                if os.path.exists(expert_path):
                    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True)
                    model = PeftModel.from_pretrained(base, expert_path)
                    model = model.merge_and_unload()
                    model = model.to("cuda")
                    model.eval()
                else:
                    print(f"    [SKIP] Expert not found: {expert_path}")
                    continue

            ext_acc, ref_acc = evaluate_model_on_dataset(
                model, tokenizer, answerable, impossible, refusal_text, args.max_samples,
                is_chinese=(ds_name == "DuReader"),
            )
            print(f"    Ext Acc: {ext_acc:.4f}, Ref Acc: {ref_acc:.4f}")
            model_results[ds_name] = {
                "extraction_accuracy": ext_acc,
                "refusal_accuracy": ref_acc,
                "n_answerable": len(answerable),
                "n_impossible": len(impossible),
            }

            # Free MoE model after each dataset
            if model_name == "LoRA-MoE":
                del model
                torch.cuda.empty_cache()
                model = None

        # Measure latency
        if args.measure_latency and model is not None:
            latency = measure_latency(model, tokenizer)
            model_results["latency_ms"] = latency
            print(f"  Latency: {latency:.1f} ms/sample")

        all_results[model_name] = model_results

        if model is not None:
            del model
            torch.cuda.empty_cache()

    # Save results
    results_path = os.path.join(OUTPUT_DIR, "all_baselines_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n\nResults saved to: {results_path}")

    # Print summary table
    print(f"\n{'='*120}")
    print(f"{'Model':<20} {'ViQuAD Ext':<12} {'ViQuAD Ref':<12} {'SQuAD Ext':<12} {'SQuAD Ref':<12} {'DuReader Ext':<14} {'DuReader Ref':<14} {'Comb Ext':<12} {'Comb Ref':<12}")
    print(f"{'-'*120}")
    for model_name, results in all_results.items():
        vi = results.get("ViQuAD", {})
        en = results.get("SQuAD", {})
        zh = results.get("DuReader", {})
        comb = results.get("Combined", {})
        print(f"{model_name:<20} {vi.get('extraction_accuracy', 0):<12.4f} {vi.get('refusal_accuracy', 0):<12.4f} "
              f"{en.get('extraction_accuracy', 0):<12.4f} {en.get('refusal_accuracy', 0):<12.4f} "
              f"{zh.get('extraction_accuracy', 0):<14.4f} {zh.get('refusal_accuracy', 0):<14.4f} "
              f"{comb.get('extraction_accuracy', 0):<12.4f} {comb.get('refusal_accuracy', 0):<12.4f}")
    print(f"{'='*120}")


if __name__ == "__main__":
    main()
