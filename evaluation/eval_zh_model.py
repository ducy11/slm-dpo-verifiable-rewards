"""
Evaluate DPO-trained model on DuReader Chinese test set.
Uses keyword overlap instead of exact substring match (DuReader has long-form answers).

Usage:
    python -m evaluation.eval_zh_model
    python -m evaluation.eval_zh_model --model-path outputs/dpo_zh_qwen2_5_0_5b/final
"""
import os, sys, json, argparse, re
if not hasattr(sys, "get_int_max_str_digits"):
    def _get_int_max_str_digits() -> int: return 4300
    sys.get_int_max_str_digits = _get_int_max_str_digits
if not hasattr(sys, "set_int_max_str_digits"):
    def _set_int_max_str_digits(maxdigits: int) -> None: pass
    sys.set_int_max_str_digits = _set_int_max_str_digits

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from tqdm import tqdm

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_ADAPTER_PATH = "outputs/dpo_zh_qwen2_5_0_5b/final"
TEST_DATA_PATH = "data/preference/zh_dpo_test.jsonl"
OUTPUT_DIR = "evaluation/results/zh"
MAX_NEW_TOKENS = 64
REFUSAL_TEXT = "没有相关信息"
KEYWORD_OVERLAP_THRESHOLD = 0.3  # 30% keyword match

def load_test_data(path):
    answerable, impossible = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            item = {"prompt": d["prompt"], "chosen": d["chosen"], "question": d.get("question",""), "context": d.get("context","")}
            if d["is_impossible"]: impossible.append(item)
            else: answerable.append(item)
    return answerable, impossible

def generate_response(model, tokenizer, prompt, max_new_tokens=64, temperature=0.1, top_p=0.9):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=temperature>0, temperature=max(temperature,0.01), top_p=top_p, pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def is_refusal(response):
    return REFUSAL_TEXT in response

def extract_keywords(text):
    """Extract meaningful keywords from text (for Chinese, use character n-grams and words)."""
    text = text.lower().strip()
    # For Chinese: extract 2-gram and 3-gram characters + any English words
    keywords = set()
    # English words
    words = re.findall(r'[a-zA-Z]+', text)
    keywords.update(words)
    # Chinese 2-grams
    chinese_chars = re.findall(r'[\u4e00-\u9fff]', text)
    for i in range(len(chinese_chars) - 1):
        keywords.add(chinese_chars[i] + chinese_chars[i+1])
    # Chinese 3-grams
    for i in range(len(chinese_chars) - 2):
        keywords.add(chinese_chars[i] + chinese_chars[i+1] + chinese_chars[i+2])
    # Numbers
    numbers = re.findall(r'\d+', text)
    keywords.update(numbers)
    return keywords

def is_correct_extraction(response, chosen):
    """Check if response contains enough keywords from chosen (keyword overlap)."""
    chosen_kw = extract_keywords(chosen)
    response_kw = extract_keywords(response)
    if not chosen_kw:
        return False
    overlap = len(chosen_kw & response_kw) / len(chosen_kw)
    return overlap >= KEYWORD_OVERLAP_THRESHOLD

def evaluate_at_temperature(model, tokenizer, answerable, impossible, temperature, max_samples=None):
    ans = answerable[:max_samples] if max_samples else answerable
    imp = impossible[:max_samples] if max_samples else impossible
    correct_ext = sum(1 for item in tqdm(ans, desc=f"Ans T={temperature}", leave=False) if is_correct_extraction(generate_response(model, tokenizer, item["prompt"], temperature=temperature), item["chosen"]))
    correct_ref = sum(1 for item in tqdm(imp, desc=f"Imp T={temperature}", leave=False) if is_refusal(generate_response(model, tokenizer, item["prompt"], temperature=temperature)))
    return correct_ext/len(ans) if ans else 0, correct_ref/len(imp) if imp else 0

def plot_tradeoff_curve(temperatures, ext_accs, ref_accs, output_path):
    fig, ax = plt.subplots(1, 1, figsize=(10, 7))
    ax.plot(temperatures, ext_accs, "b-o", linewidth=2, markersize=8, label="Extraction Accuracy (Answerable)")
    ax.plot(temperatures, ref_accs, "r-s", linewidth=2, markersize=8, label="Refusal Accuracy (Impossible)")
    ax.set_xlabel("Temperature", fontsize=14)
    ax.set_ylabel("Accuracy", fontsize=14)
    ax.set_title("Trade-off Curve: Extraction vs Refusal Accuracy\n(DPO Model on DuReader Test Set)", fontsize=14)
    ax.legend(fontsize=12, loc="center right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)
    for i, (t, ea, ra) in enumerate(zip(temperatures, ext_accs, ref_accs)):
        ax.annotate(f"{ea:.2f}", (t, ea), textcoords="offset points", xytext=(0,10), ha="center", fontsize=9, color="blue")
        ax.annotate(f"{ra:.2f}", (t, ra), textcoords="offset points", xytext=(0,-15), ha="center", fontsize=9, color="red")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Trade-off curve saved to: {output_path}")

def plot_tradeoff_scatter(ext_accs, ref_accs, temperatures, output_path):
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    scatter = ax.scatter(ext_accs, ref_accs, c=temperatures, cmap="viridis", s=150, zorder=5, edgecolors="black")
    ax.plot(ext_accs, ref_accs, "k--", alpha=0.3, linewidth=1)
    for i, t in enumerate(temperatures):
        ax.annotate(f"T={t}", (ext_accs[i], ref_accs[i]), textcoords="offset points", xytext=(10,5), fontsize=10)
    ax.set_xlabel("Extraction Accuracy (Answerable)", fontsize=14)
    ax.set_ylabel("Refusal Accuracy (Impossible)", fontsize=14)
    ax.set_title("Extraction vs Refusal Trade-off\n(DPO Model on DuReader Test Set)", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.plot([0,1],[0,1], "k:", alpha=0.2, label="y=x")
    ax.legend(fontsize=11)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Temperature", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Trade-off scatter plot saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate DPO model on DuReader")
    parser.add_argument("--model-path", type=str, default=DEFAULT_ADAPTER_PATH)
    parser.add_argument("--base-model", type=str, default=BASE_MODEL)
    parser.add_argument("--test-data", type=str, default=TEST_DATA_PATH)
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    print("=" * 60)
    print("DPO Model Evaluation - DuReader (Chinese) - Keyword Overlap")
    print("=" * 60)
    print(f"\nLoading test data from: {args.test_data}")
    answerable, impossible = load_test_data(args.test_data)
    print(f"  Answerable: {len(answerable)} samples")
    print(f"  Impossible: {len(impossible)} samples")
    print(f"\nLoading base model: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, trust_remote_code=True)
    print(f"Loading DPO adapter: {args.model_path}")
    model = PeftModel.from_pretrained(base_model, args.model_path)
    model = model.merge_and_unload()
    model = model.to("cuda")
    model.eval()
    print(f"  Model loaded on {model.device}")
    temperatures = [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
    extraction_accs, refusal_accs = [], []
    print(f"\nEvaluating at {len(temperatures)} temperatures...")
    print(f"Keyword overlap threshold: {KEYWORD_OVERLAP_THRESHOLD}")
    for temp in temperatures:
        print(f"\n--- Temperature = {temp} ---")
        ext_acc, ref_acc = evaluate_at_temperature(model, tokenizer, answerable, impossible, temp, args.max_samples)
        extraction_accs.append(ext_acc)
        refusal_accs.append(ref_acc)
        print(f"  Extraction Accuracy: {ext_acc:.4f} ({ext_acc*100:.1f}%)")
        print(f"  Refusal Accuracy:    {ref_acc:.4f} ({ref_acc*100:.1f}%)")
    results = {"dataset": "DuReader", "method": "keyword_overlap", "threshold": KEYWORD_OVERLAP_THRESHOLD, "temperatures": temperatures, "extraction_accuracy": extraction_accs, "refusal_accuracy": refusal_accs, "n_answerable": len(answerable), "n_impossible": len(impossible)}
    results_path = os.path.join(args.output_dir, "tradeoff_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {results_path}")
    print("\nGenerating plots...")
    curve_path = os.path.join(args.output_dir, "tradeoff_curve.png")
    plot_tradeoff_curve(temperatures, extraction_accs, refusal_accs, curve_path)
    scatter_path = os.path.join(args.output_dir, "tradeoff_scatter.png")
    plot_tradeoff_scatter(extraction_accs, refusal_accs, temperatures, scatter_path)
    print(f"\n{'='*60}")
    print("Summary:")
    print(f"{'Temperature':<12} {'Extraction Acc':<18} {'Refusal Acc':<15}")
    print(f"{'-'*45}")
    for t, ea, ra in zip(temperatures, extraction_accs, refusal_accs):
        print(f"{t:<12} {ea:<18.4f} {ra:<15.4f}")
    print(f"{'='*60}")
    del model
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
