"""
Generate LaTeX tables from real evaluation results.

Reads JSON results from evaluation/results/all_baselines/ and generates
LaTeX tables for the scientific report.

Usage:
    python -m evaluation.generate_latex_tables
"""
import os
import json

RESULTS_PATH = "evaluation/results/all_baselines/all_baselines_results.json"
MODELS_ORDER = ["Base SLM", "DPO Vi-Only", "DPO En-Only", "DPO Zh-Only",
                "Continual FT", "Joint Training", "LoRA-MoE"]
DATASETS = [("ViQuAD (Vi)", "ViQuAD"), ("SQuAD (En)", "SQuAD"),
            ("DuReader (Zh)", "DuReader"), ("Combined", "Combined")]


def load_results():
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_metric(results, model, dataset, metric):
    return results.get(model, {}).get(dataset, {}).get(metric, 0.0)


def generate_main_table(results):
    """Generate main results table (real data from JSON, 4 datasets)."""
    ext_cols = {k: [] for _, k in DATASETS}
    ref_cols = {k: [] for _, k in DATASETS}
    lat_vals = []
    for m in MODELS_ORDER:
        for _, k in DATASETS:
            ext_cols[k].append(get_metric(results, m, k, "extraction_accuracy"))
            ref_cols[k].append(get_metric(results, m, k, "refusal_accuracy"))
        lat = results.get(m, {}).get("latency_ms")
        if lat:
            lat_vals.append(lat)
    best_ext = {k: max(v) for k, v in ext_cols.items()}
    best_ref = {k: max(v) for k, v in ref_cols.items()}
    best_lat = min(lat_vals) if lat_vals else 0

    header_ds = " & ".join(f"\\multicolumn{{2}}{{c|}}{{\\textbf{{{lbl}}}}}" for lbl, _ in DATASETS)
    sub_header = " & ".join("Ext.~Acc. & Ref.~Acc." for _ in DATASETS)
    latex = r"""\begin{table}[htbp]
\centering
\caption{Performance comparison of different training strategies on multilingual DPO.
Ext.~Acc.~=~Extraction Accuracy (substring or token overlap $\geq$ 0.3),
Ref.~Acc.~=~Refusal Accuracy, Lat~=~Inference Latency (ms/sample).
Best results in \textbf{bold}.}
\label{tab:main_results}
\resizebox{\textwidth}{!}{
\begin{tabular}{l|""" + "|".join(["cc"] * len(DATASETS)) + r"""|c}
\toprule
\multirow{2}{*}{\textbf{Method}} & """ + header_ds + r""" & \multirow{2}{*}{\textbf{Lat(ms)}} \\
& """ + sub_header + r""" & \\
\midrule
"""
    for m in MODELS_ORDER:
        row_name = rf"\textbf{{{m} (Ours)}}" if m == "LoRA-MoE" else m
        if m == "LoRA-MoE":
            latex += r"\midrule" + "\n"
        cells = []
        for _, k in DATASETS:
            ext = get_metric(results, m, k, "extraction_accuracy")
            ref = get_metric(results, m, k, "refusal_accuracy")
            es = rf"\textbf{{{ext:.2f}}}" if ext == best_ext[k] and ext > 0 else f"{ext:.2f}"
            rs = rf"\textbf{{{ref:.2f}}}" if ref == best_ref[k] and ref > 0 else f"{ref:.2f}"
            cells.append(f"{es} & {rs}")
        lat = results.get(m, {}).get("latency_ms")
        ls = rf"\textbf{{{lat:.0f}}}" if lat and lat == best_lat else (f"{lat:.0f}" if lat else "--")
        latex += f"{row_name} & " + " & ".join(cells) + f" & {ls}" + r" \\" + "\n"
    latex += r"""\bottomrule
\end{tabular}
}
\end{table}"""
    return latex


def generate_forgetting_table(results):
    """Generate forgetting rate table from real data.
    Before = DPO Vi-Only ViQuAD (Phase 1), After = method's ViQuAD acc."""
    vi_ext = get_metric(results, "DPO Vi-Only", "ViQuAD", "extraction_accuracy")
    vi_ref = get_metric(results, "DPO Vi-Only", "ViQuAD", "refusal_accuracy")
    rows = []
    for method in ["Continual FT", "Joint Training", "LoRA-MoE"]:
        ae = get_metric(results, method, "ViQuAD", "extraction_accuracy")
        ar = get_metric(results, method, "ViQuAD", "refusal_accuracy")
        fr_e = (vi_ext - ae) / vi_ext * 100 if vi_ext > 0 else 0
        fr_r = (vi_ref - ar) / vi_ref * 100 if vi_ref > 0 else 0
        avg = (fr_e + fr_r) / 2
        ours = method == "LoRA-MoE"
        nm = rf"\textbf{{{method} (Ours)}}" if ours else method
        av = rf"\textbf{{{avg:.1f}}}" if ours else f"{avg:.1f}"
        rows.append(f"{nm} & {vi_ext:.2f} & {ae:.2f} & {fr_e:.1f} & {vi_ref:.2f} & {ar:.2f} & {fr_r:.1f} & {av}")
    body = " \\\\\n".join(rows)
    return r"""\begin{table}[htbp]
\centering
\caption{Catastrophic forgetting analysis.
Acc.~Before~=~ViQuAD accuracy after Phase~1 (DPO Vi-Only).
Acc.~After~=~ViQuAD accuracy after subsequent training.
FR~=~$(Acc.~Before - Acc.~After) / Acc.~Before \times 100$.}
\label{tab:forgetting}
\begin{tabular}{l|ccc|ccc|c}
\toprule
\multirow{2}{*}{\textbf{Method}} & \multicolumn{3}{c|}{\textbf{ViQuAD Ext.~Acc.}} & \multicolumn{3}{c|}{\textbf{ViQuAD Ref.~Acc.}} & \multirow{2}{*}{\textbf{Avg FR(\%)}} \\
& Before & After & FR(\%) & Before & After & FR(\%) & \\
\midrule
""" + body + r""" \\
\bottomrule
\end{tabular}
\end{table}"""


def generate_latency_table(results):
    """Generate latency table from real data."""
    params = {"Base SLM": 0, "DPO Vi-Only": 1.5, "DPO En-Only": 1.5, "DPO Zh-Only": 1.5,
              "Continual FT": 1.5, "Joint Training": 1.5, "LoRA-MoE": 4.5}
    lat_vals = [results.get(m, {}).get("latency_ms") for m in MODELS_ORDER if results.get(m, {}).get("latency_ms")]
    best_lat = min(lat_vals) if lat_vals else 0
    rows = []
    for m in MODELS_ORDER:
        lat = results.get(m, {}).get("latency_ms")
        p = params.get(m, 1.5)
        ours = m == "LoRA-MoE"
        nm = rf"\textbf{{{m} (Ours)}}" if ours else m
        ls = rf"\textbf{{{lat:.0f}}}" if lat and lat == best_lat else (f"{lat:.0f}" if lat else "--")
        rows.append(f"{nm} & {p} & {ls}")
    body = " \\\\\n".join(rows)
    return r"""\begin{table}[htbp]
\centering
\caption{Inference latency comparison.
All measurements on NVIDIA RTX 3060, batch\_size=1, max\_new\_tokens=64.
LoRA-MoE uses 3 experts (Vi + En + Zh), params = 3 $\times$ 1.5M.}
\label{tab:latency}
\begin{tabular}{l|c|c}
\toprule
\textbf{Method} & \textbf{Params (M)} & \textbf{Latency (ms/sample)} \\
\midrule
""" + body + r""" \\
\bottomrule
\end{tabular}
\end{table}"""


def main():
    results = load_results()
    output_dir = "evaluation/results/latex"
    os.makedirs(output_dir, exist_ok=True)

    tables = {
        "main_results.tex": generate_main_table(results),
        "forgetting_rate.tex": generate_forgetting_table(results),
        "latency.tex": generate_latency_table(results),
    }

    for fname, content in tables.items():
        path = os.path.join(output_dir, fname)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"Generated: {path}")

    combined_path = os.path.join(output_dir, "all_tables.tex")
    with open(combined_path, "w", encoding="utf-8") as f:
        for fname, content in tables.items():
            f.write(f"% === {fname} ===\n")
            f.write(content)
            f.write("\n\n")
    print(f"Generated combined: {combined_path}")
    print(f"\nDone! {len(tables)} LaTeX tables generated in {output_dir}/")


if __name__ == "__main__":
    main()
