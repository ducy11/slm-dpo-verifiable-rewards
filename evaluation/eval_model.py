"""
Evaluate DPO-trained model on test set.

Computes:
- Extraction Accuracy: for answerable questions, does model extract correct answer?
- Refusal Accuracy: for impossible questions, does model say "không có thông tin"?
- Trade-off Curve: vary generation temperature to show extraction vs refusal trade-off

Usage:
    python -m evaluation.eval_model
    python -m evaluation.eval_model --model-path outputs/dpo_qwen2_5_0_5b/final
"""
import os
import sys
import json
import argparse
import numpy as np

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
DEFAULT_ADAPTER_PATH = "outputs/dpo_qwen2_5_0_5b/final"
TEST_DATA_PATH = "data/preference/dpo_test.jsonl"
OUTPUT_DIR = "evaluation/results"
MAX_NEW_TOKENS = 64
REFUSAL_TEXT = "không có thông tin"


def load_test_data(path: str):
    """Load test data and split into answerable/impossible."""
    answerable = []
    impossible = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            item = {
                "prompt": d["prompt"],
                "chosen": d["chosen"],
                "question": d["question"],
                "context": d["context"],
            }
            if d["is_impossible"]:
                impossible.append(item)
            else:
                answerable.append(item)
    return answerable, impossible


def generate_response(model, tokenizer, prompt, max_new_tokens=64, temperature=0.1, top_p=0.9):
    """Generate a single response from the model."""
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


def is_refusal(response: str) -> bool:
    """Check if response is a refusal ('không có thông tin')."""
    return REFUSAL_TEXT in response.lower().strip()


def is_correct_extraction(response: str, chosen: str) -> bool:
    """Check if response contains the correct answer (chosen)."""
    chosen_clean = chosen.lower().strip()
    response_clean = response.lower().strip()
    if chosen_clean in response_clean:
        return True
    # Also check if response IS the chosen (exact match)
    if response_clean == chosen_clean:
        return True
    return False


def evaluate_at_temperature(model, tokenizer, answerable, impossible, temperature, max_samples=None):
    """Evaluate model at a given temperature."""
    # Sample subsets if needed
    ans_items = answerable[:max_samples] if max_samples else answerable
    imp_items = impossible[:max_samples] if max_samples else impossible

    # Extraction accuracy on answerable questions
    correct_extraction = 0
    total_answerable = len(ans_items)
    for item in tqdm(ans_items, desc=f"Answerable (T={temperature})", leave=False):
        response = generate_response(model, tokenizer, item["prompt"], temperature=temperature)
        if is_correct_extraction(response, item["chosen"]):
            correct_extraction += 1

    # Refusal accuracy on impossible questions
    correct_refusal = 0
    total_impossible = len(imp_items)
    for item in tqdm(imp_items, desc=f"Impossible (T={temperature})", leave=False):
        response = generate_response(model, tokenizer, item["prompt"], temperature=temperature)
        if is_refusal(response):
            correct_refusal += 1

    extraction_acc = correct_extraction / total_answerable if total_answerable > 0 else 0
    refusal_acc = correct_refusal / total_impossible if total_impossible > 0 else 0

    return extraction_acc, refusal_acc


def plot_tradeoff_curve(temperatures, extraction_accs, refusal_accs, output_path):
    """Plot the trade-off curve between extraction accuracy and refusal accuracy."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 7))

    # Plot both curves vs temperature
    ax.plot(temperatures, extraction_accs, "b-o", linewidth=2, markersize=8, label="Extraction Accuracy (Answerable)")
    ax.plot(temperatures, refusal_accs, "r-s", linewidth=2, markersize=8, label="Refusal Accuracy (Impossible)")

    ax.set_xlabel("Temperature", fontsize=14)
    ax.set_ylabel("Accuracy", fontsize=14)
    ax.set_title("Trade-off Curve: Extraction vs Refusal Accuracy\n(DPO Model on ViQuAD 2.0 Test Set)", fontsize=14)
    ax.legend(fontsize=12, loc="center right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xscale("linear")

    # Add value labels
    for i, (t, ea, ra) in enumerate(zip(temperatures, extraction_accs, refusal_accs)):
        ax.annotate(f"{ea:.2f}", (t, ea), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9, color="blue")
        ax.annotate(f"{ra:.2f}", (t, ra), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=9, color="red")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Trade-off curve saved to: {output_path}")


def plot_tradeoff_scatter(extraction_accs, refusal_accs, temperatures, output_path):
    """Plot extraction vs refusal accuracy as a scatter plot (Pareto frontier)."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))

    scatter = ax.scatter(extraction_accs, refusal_accs, c=temperatures, cmap="viridis", s=150, zorder=5, edgecolors="black")

    # Connect points with a line
    ax.plot(extraction_accs, refusal_accs, "k--", alpha=0.3, linewidth=1)

    # Add temperature labels
    for i, t in enumerate(temperatures):
        ax.annotate(f"T={t}", (extraction_accs[i], refusal_accs[i]),
                     textcoords="offset points", xytext=(10, 5), fontsize=10)

    ax.set_xlabel("Extraction Accuracy (Answerable)", fontsize=14)
    ax.set_ylabel("Refusal Accuracy (Impossible)", fontsize=14)
    ax.set_title("Extraction vs Refusal Trade-off\n(DPO Model on ViQuAD 2.0 Test Set)", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)

    # Add diagonal reference line
    ax.plot([0, 1], [0, 1], "k:", alpha=0.2, label="y=x (no trade-off)")
    ax.legend(fontsize=11)

    # Colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Temperature", fontsize=12)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Trade-off scatter plot saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate DPO model with trade-off curve")
    parser.add_argument("--model-path", type=str, default=DEFAULT_ADAPTER_PATH)
    parser.add_argument("--base-model", type=str, default=BASE_MODEL)
    parser.add_argument("--test-data", type=str, default=TEST_DATA_PATH)
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--max-samples", type=int, default=None, help="Limit samples per category for faster eval")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Load test data
    print("=" * 60)
    print("DPO Model Evaluation - Trade-off Curve")
    print("=" * 60)
    print(f"\nLoading test data from: {args.test_data}")
    answerable, impossible = load_test_data(args.test_data)
    print(f"  Answerable: {len(answerable)} samples")
    print(f"  Impossible: {len(impossible)} samples")

    # 2. Load model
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

    # 3. Evaluate at different temperatures
    temperatures = [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
    extraction_accs = []
    refusal_accs = []

    print(f"\nEvaluating at {len(temperatures)} temperatures...")
    for temp in temperatures:
        print(f"\n--- Temperature = {temp} ---")
        ext_acc, ref_acc = evaluate_at_temperature(
            model, tokenizer, answerable, impossible, temp, args.max_samples
        )
        extraction_accs.append(ext_acc)
        refusal_accs.append(ref_acc)
        print(f"  Extraction Accuracy: {ext_acc:.4f} ({ext_acc*100:.1f}%)")
        print(f"  Refusal Accuracy:    {ref_acc:.4f} ({ref_acc*100:.1f}%)")

    # 4. Save results
    results = {
        "temperatures": temperatures,
        "extraction_accuracy": extraction_accs,
        "refusal_accuracy": refusal_accs,
        "n_answerable": len(answerable),
        "n_impossible": len(impossible),
    }
    results_path = os.path.join(args.output_dir, "tradeoff_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {results_path}")

    # 5. Plot trade-off curves
    print("\nGenerating plots...")
    curve_path = os.path.join(args.output_dir, "tradeoff_curve.png")
    plot_tradeoff_curve(temperatures, extraction_accs, refusal_accs, curve_path)

    scatter_path = os.path.join(args.output_dir, "tradeoff_scatter.png")
    plot_tradeoff_scatter(extraction_accs, refusal_accs, temperatures, scatter_path)

    # 6. Summary
    print(f"\n{'=' * 60}")
    print("Summary:")
    print(f"{'Temperature':<12} {'Extraction Acc':<18} {'Refusal Acc':<15}")
    print(f"{'-' * 45}")
    for t, ea, ra in zip(temperatures, extraction_accs, refusal_accs):
        print(f"{t:<12} {ea:<18.4f} {ra:<15.4f}")
    print(f"{'=' * 60}")

    # Free GPU
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()