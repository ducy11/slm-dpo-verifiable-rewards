"""
Evaluate a DPO-trained model on MULTIPLE test datasets.

This script evaluates a single model checkpoint across several test sets
(ViQuAD, SQuAD, Combined) to provide a comprehensive comparison.

For each dataset, computes:
- Extraction Accuracy (answerable questions)
- Refusal Accuracy (impossible questions)
- Trade-off curve across temperatures

Usage:
    python -m evaluation.eval_multi_dataset
    python -m evaluation.eval_multi_dataset --model-path outputs/dpo_combined_qwen2_5_0_5b/final
    python -m evaluation.eval_multi_dataset --model-path outputs/dpo_combined_qwen2_5_0_5b/final --max-samples 50
"""
import os
import sys
import json
import argparse

# Workaround for sys.get_int_max_str_digits
if not hasattr(sys, "get_int_max_str_digits"):
    def _get_int_max_str_digits() -> int:
        return 4300
    sys.get_int_max_str_digits = _get_int_max_str_digits
if not hasattr(sys, "set_int_max_str_digits"):
    def _set_int_max_str_digits(maxdigits: int) -> None:
        pass
    sys.set_int_max_str_digits = _set_int_max_str_digits

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from tqdm import tqdm


BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_ADAPTER_PATH = "outputs/dpo_combined_qwen2_5_0_5b/final"
OUTPUT_DIR = "evaluation/results/multi"
MAX_NEW_TOKENS = 64

# Datasets to evaluate: (name, test_data_path, refusal_text)
DATASETS = [
    ("ViQuAD 2.0", "data/preference/dpo_test.jsonl", "không có thông tin"),
    ("SQuAD 2.0", "data/preference/squad_dpo_test.jsonl", "no information available"),
    ("Combined", "data/preference/combined_dpo_test.jsonl", None),  # auto-detect
]

TEMPERATURES = [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]


def load_test_data(path):
    """Load test data and split into answerable/impossible."""
    answerable = []
    impossible = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            item = {
                "prompt": d["prompt"],
                "chosen": d["chosen"],
                "question": d.get("question", ""),
                "context": d.get("context", ""),
                "source_dataset": d.get("source_dataset", ""),
            }
            if d["is_impossible"]:
                impossible.append(item)
            else:
                answerable.append(item)
    return answerable, impossible


def detect_refusal_text(answerable, impossible):
    """Auto-detect refusal text from the chosen field of impossible questions."""
    if impossible:
        chosen_vals = set(item["chosen"].lower().strip() for item in impossible)
        if "không có thông tin" in chosen_vals:
            return "không có thông tin"
        if "no information available" in chosen_vals:
            return "no information available"
    return "no information available"


def generate_response(model, tokenizer, prompt, max_new_tokens=64, temperature=0.1, top_p=0.9):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 0.01),
            top_p=top_p,
            pad_token_id=tokenizer.pad_token_id,
        )
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return response


def is_refusal(response, refusal_text):
    return refusal_text in response.lower().strip()


def is_correct_extraction(response, chosen):
    chosen_clean = chosen.lower().strip()
    response_clean = response.lower().strip()
    if chosen_clean in response_clean:
        return True
    if response_clean == chosen_clean:
        return True
    return False


def evaluate_dataset(model, tokenizer, answerable, impossible, refusal_text, temperatures, max_samples=None):
    """Evaluate model on a single dataset across temperatures."""
    ans_items = answerable[:max_samples] if max_samples else answerable
    imp_items = impossible[:max_samples] if max_samples else impossible

    extraction_accs = []
    refusal_accs = []

    for temp in temperatures:
        # Extraction accuracy
        correct_ext = 0
        for item in tqdm(ans_items, desc=f"  Ans T={temp}", leave=False):
            resp = generate_response(model, tokenizer, item["prompt"], temperature=temp)
            if is_correct_extraction(resp, item["chosen"]):
                correct_ext += 1
        ext_acc = correct_ext / len(ans_items) if ans_items else 0

        # Refusal accuracy
        correct_ref = 0
        for item in tqdm(imp_items, desc=f"  Imp T={temp}", leave=False):
            resp = generate_response(model, tokenizer, item["prompt"], temperature=temp)
            if is_refusal(resp, refusal_text):
                correct_ref += 1
        ref_acc = correct_ref / len(imp_items) if imp_items else 0

        extraction_accs.append(ext_acc)
        refusal_accs.append(ref_acc)
        print(f"    T={temp}: Ext={ext_acc:.4f}, Ref={ref_acc:.4f}")

    return extraction_accs, refusal_accs


def plot_comparison(all_results, temperatures, output_path):
    """Plot comparison across datasets."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    colors = {"ViQuAD 2.0": "b", "SQuAD 2.0": "r", "Combined": "g"}
    markers = {"ViQuAD 2.0": "o", "SQuAD 2.0": "s", "Combined": "D"}

    # Extraction accuracy
    ax = axes[0]
    for ds_name, results in all_results.items():
        c = colors.get(ds_name, "k")
        m = markers.get(ds_name, "o")
        ax.plot(temperatures, results["extraction_accs"], f"{c}-{m}", linewidth=2, markersize=7, label=ds_name)
    ax.set_xlabel("Temperature", fontsize=13)
    ax.set_ylabel("Extraction Accuracy", fontsize=13)
    ax.set_title("Extraction Accuracy (Answerable)\nacross Datasets", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)

    # Refusal accuracy
    ax = axes[1]
    for ds_name, results in all_results.items():
        c = colors.get(ds_name, "k")
        m = markers.get(ds_name, "o")
        ax.plot(temperatures, results["refusal_accs"], f"{c}-{m}", linewidth=2, markersize=7, label=ds_name)
    ax.set_xlabel("Temperature", fontsize=13)
    ax.set_ylabel("Refusal Accuracy", fontsize=13)
    ax.set_title("Refusal Accuracy (Impossible)\nacross Datasets", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Comparison plot saved to: {output_path}")


def plot_scatter_comparison(all_results, temperatures, output_path):
    """Plot extraction vs refusal scatter for all datasets."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    colors = {"ViQuAD 2.0": "blue", "SQuAD 2.0": "red", "Combined": "green"}
    markers = {"ViQuAD 2.0": "o", "SQuAD 2.0": "s", "Combined": "D"}

    for ds_name, results in all_results.items():
        c = colors.get(ds_name, "black")
        m = markers.get(ds_name, "o")
        ax.scatter(results["extraction_accs"], results["refusal_accs"], c=c, marker=m, s=120, zorder=5, edgecolors="black", label=ds_name)
        ax.plot(results["extraction_accs"], results["refusal_accs"], f"{c}--", alpha=0.3, linewidth=1)

    ax.set_xlabel("Extraction Accuracy (Answerable)", fontsize=14)
    ax.set_ylabel("Refusal Accuracy (Impossible)", fontsize=14)
    ax.set_title("Extraction vs Refusal Trade-off\nacross Datasets", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.plot([0, 1], [0, 1], "k:", alpha=0.2, label="y=x")
    ax.legend(fontsize=11)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Scatter comparison saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate DPO model on multiple datasets")
    parser.add_argument("--model-path", type=str, default=DEFAULT_ADAPTER_PATH)
    parser.add_argument("--base-model", type=str, default=BASE_MODEL)
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--max-samples", type=int, default=None, help="Limit samples per category")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    print("=" * 70)
    print("Multi-Dataset Evaluation")
    print("=" * 70)
    print(f"\nLoading base model: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, trust_remote_code=True
    )

    print(f"Loading DPO adapter: {args.model_path}")
    model = PeftModel.from_pretrained(base_model, args.model_path)
    model = model.merge_and_unload()
    model = model.to("cuda")
    model.eval()
    print(f"  Model loaded on {model.device}")

    all_results = {}

    for ds_name, test_path, refusal_text in DATASETS:
        print(f"\n{'=' * 70}")
        print(f"Dataset: {ds_name}")
        print(f"  Test data: {test_path}")

        if not os.path.exists(test_path):
            print(f"  [SKIP] File not found")
            continue

        answerable, impossible = load_test_data(test_path)
        print(f"  Answerable: {len(answerable)}, Impossible: {len(impossible)}")

        # Auto-detect refusal text if not specified
        if refusal_text is None:
            refusal_text = detect_refusal_text(answerable, impossible)
            print(f"  Auto-detected refusal text: '{refusal_text}'")

        print(f"\n  Evaluating at {len(TEMPERATURES)} temperatures...")
        ext_accs, ref_accs = evaluate_dataset(
            model, tokenizer, answerable, impossible, refusal_text, TEMPERATURES, args.max_samples
        )

        all_results[ds_name] = {
            "extraction_accs": ext_accs,
            "refusal_accs": ref_accs,
            "n_answerable": len(answerable),
            "n_impossible": len(impossible),
            "refusal_text": refusal_text,
        }

        print(f"\n  {ds_name} Summary:")
        print(f"  {'Temp':<8} {'Ext Acc':<12} {'Ref Acc':<12}")
        print(f"  {'-'*32}")
        for t, ea, ra in zip(TEMPERATURES, ext_accs, ref_accs):
            print(f"  {t:<8} {ea:<12.4f} {ra:<12.4f}")

    # Save combined results
    results = {
        "temperatures": TEMPERATURES,
        "datasets": all_results,
    }
    results_path = os.path.join(args.output_dir, "multi_dataset_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n\nResults saved to: {results_path}")

    # Generate comparison plots
    if all_results:
        print("\nGenerating comparison plots...")
        plot_path = os.path.join(args.output_dir, "multi_dataset_comparison.png")
        plot_comparison(all_results, TEMPERATURES, plot_path)

        scatter_path = os.path.join(args.output_dir, "multi_dataset_scatter.png")
        plot_scatter_comparison(all_results, TEMPERATURES, scatter_path)

    # Final summary table
    print(f"\n{'=' * 70}")
    print("FINAL SUMMARY (all datasets)")
    print(f"{'=' * 70}")
    print(f"{'Dataset':<15} {'Temp':<8} {'Ext Acc':<12} {'Ref Acc':<12}")
    print(f"{'-' * 47}")
    for ds_name, results in all_results.items():
        for t, ea, ra in zip(TEMPERATURES, results["extraction_accs"], results["refusal_accs"]):
            print(f"{ds_name:<15} {t:<8} {ea:<12.4f} {ra:<12.4f}")
    print(f"{'=' * 70}")

    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
