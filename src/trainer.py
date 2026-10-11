import os
import sys
import types

# Workaround for environments where sys.get_int_max_str_digits / set_int_max_str_digits
# are missing (needed by torch._dynamo.polyfills.sys).
# Must use proper function signatures to avoid dynamo "Signature mismatch" errors.
if not hasattr(sys, "get_int_max_str_digits"):
    def _get_int_max_str_digits() -> int:
        return 4300
    sys.get_int_max_str_digits = _get_int_max_str_digits

if not hasattr(sys, "set_int_max_str_digits"):
    def _set_int_max_str_digits(maxdigits: int) -> None:
        pass
    sys.set_int_max_str_digits = _set_int_max_str_digits
    
import argparse
import os
from typing import Dict, Any, Optional

import torch
import yaml
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOTrainer, DPOConfig
from trl.trainer.dpo_trainer import _tokenize
from peft import LoraConfig, get_peft_model
from src.lang_balancing import LanguageBalancedSampler
from src.lora_config import build_lora_config, describe_lora_config
from src.utils import read_records, set_global_seed
torch.cuda.empty_cache()

def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_preference_dataset(
    data_path: str, split_name: str = "train", keep_lang: bool = False
) -> Optional[Dataset]:
    """Load DPO preference pairs from a JSON/JSONL file into a HuggingFace Dataset.

    Supports both ``.json`` (JSON array) and ``.jsonl`` (one record per line).
    Returns None if the file does not exist (e.g. no validation/test split).

    ``keep_lang`` adds a ``lang`` column (from ``lang`` or ``source_dataset``),
    which is what the language-balanced sampler keys on.
    """
    if not data_path or not os.path.exists(data_path):
        print(f"[{split_name}] No data file found at '{data_path}' -> skipping.")
        return None

    pairs = read_records(data_path)

    if not pairs:
        print(f"[{split_name}] Empty data file '{data_path}' -> skipping.")
        return None

    # DPOTrainer expects columns: prompt, chosen, rejected
    data: Dict[str, list] = {"prompt": [], "chosen": [], "rejected": []}
    if keep_lang:
        data["lang"] = []
        from src.moe_router import SOURCE_TO_LANG

    for pair in pairs:
        data["prompt"].append(pair["prompt"])
        data["chosen"].append(pair["chosen"])
        data["rejected"].append(pair["rejected"])
        if keep_lang:
            lang = pair.get("lang") or SOURCE_TO_LANG.get(
                pair.get("source_dataset", ""), "en"
            )
            data["lang"].append(lang)

    ds = Dataset.from_dict(data)
    print(f"[{split_name}] Loaded {len(ds)} preference pairs from '{data_path}'.")
    return ds


class LangBalancedDPOTrainer(DPOTrainer):
    """``DPOTrainer`` whose batches interleave languages.

    The combined multilingual set is dominated by English, so a uniform random
    sampler hands the optimiser English-heavy batches and lets them overpower
    the Vietnamese/Chinese gradients. Overriding ``_get_train_sampler`` with a
    :class:`~src.lang_balancing.LanguageBalancedSampler` guarantees every batch
    draws from several languages instead. No-op when no ``lang`` column is given.
    """

    def __init__(self, *args, lang_labels: Optional[list] = None,
                 sampler_seed: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self._lang_labels = list(lang_labels) if lang_labels else None
        self._sampler_seed = int(sampler_seed)

    def _get_train_sampler(self):
        if not self._lang_labels:
            return super()._get_train_sampler()
        return LanguageBalancedSampler(self._lang_labels, seed=self._sampler_seed)



def build_dpo_config(cfg: Dict[str, Any]) -> DPOConfig:
    """Build DPOConfig from YAML config."""
    t = cfg["training"]
    d = cfg["data"]

    return DPOConfig(
        output_dir=t["output_dir"],
        num_train_epochs=t.get("num_train_epochs", 3),
        per_device_train_batch_size=t.get("per_device_train_batch_size", 2),
        per_device_eval_batch_size=t.get("per_device_eval_batch_size", 2),
        gradient_accumulation_steps=t.get("gradient_accumulation_steps", 4),
        learning_rate=t.get("learning_rate", 5e-7),
        lr_scheduler_type=t.get("lr_scheduler_type", "cosine"),
        warmup_ratio=t.get("warmup_ratio", 0.1),
        logging_steps=t.get("logging_steps", 2),
        save_steps=t.get("save_steps", 10),
        save_total_limit=t.get("save_total_limit", 2),
        eval_steps=t.get("eval_steps", 10),
        eval_strategy=t.get("eval_strategy", "no"),
        bf16=t.get("bf16", True),
        beta=t.get("beta", 0.1),
        loss_type=t.get("loss_type", "sigmoid"),
        max_grad_norm=t.get("max_grad_norm", 1.0),
        seed=t.get("seed", 42),
        data_seed=t.get("data_seed", t.get("seed", 42)),
        full_determinism=t.get("full_determinism", False),
        report_to=t.get("report_to", "none"),
        remove_unused_columns=t.get("remove_unused_columns", False),
        max_length=d.get("max_length", 1024),
        max_prompt_length=d.get("max_prompt_length", 512),
        precompute_ref_log_probs=t.get("precompute_ref_log_probs", False),
    )


def train(config_path: str):
    """Main DPO training entry point."""
    cfg = load_config(config_path)
    m = cfg["model"]
    d = cfg["data"]

    # ---- 0. Seed every RNG before anything else is built ----------------
    t_cfg = cfg.get("training", {})
    set_global_seed(
        int(t_cfg.get("seed", 42)),
        deterministic=bool(t_cfg.get("full_determinism", False)),
    )

    # ---- 1. Load tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(
        m["model_name_or_path"],
        trust_remote_code=m.get("trust_remote_code", True),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- 2. Load policy model ----
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(m.get("torch_dtype", "bfloat16"), torch.bfloat16)

    model = AutoModelForCausalLM.from_pretrained(
        m["model_name_or_path"],
        trust_remote_code=m.get("trust_remote_code", True),
        torch_dtype=torch_dtype,
    )

    # ---- 3. Reference model ----
    ref_model_name = m.get("ref_model_name_or_path")
    if ref_model_name:
        ref_model = AutoModelForCausalLM.from_pretrained(
            ref_model_name,
            trust_remote_code=m.get("trust_remote_code", True),
            torch_dtype=torch_dtype,
        )
    else:
        ref_model = None  # DPOTrainer sẽ tự tạo ref từ base model

    # ---- 4. Load preference datasets ----
    # Prioritze train/validation/tét split; fallback to the main file if any part is missing
    train_path = d.get("train_data_path") or d.get("preference_data_path")
    val_path = d.get("validation_data_path")
    test_path = d.get("test_data_path")

    # Language-balanced batching (see src/lang_balancing.py). Opt-in via
    # training.balanced_sampler so the single-language runs are unaffected.
    use_balanced_sampler = bool(t_cfg.get("balanced_sampler", False))
    train_dataset = load_preference_dataset(
        train_path, "train", keep_lang=use_balanced_sampler
    )
    val_dataset = load_preference_dataset(val_path, "validation")
    test_dataset = load_preference_dataset(test_path, "test")
    eval_dataset = val_dataset

    if train_dataset is None:
        raise FileNotFoundError(
            f"Training data not found. Check 'train_data_path'/'preference_data_path' in config. "
            f"Run `python -m scripts.generate_dpo_pairs` first."
        )

    # ---- 5. LoRA (config-driven; see src/lora_config.py) ----
    # Defaults reproduce the baseline (r=16, alpha=32, all-linear); a "lora:"
    # block in the YAML can scale capacity or restrict target modules, and the
    # resolved modules are recorded so a table can state them.
    lora_cfg = cfg.get("lora", {}) or {}
    peft_config = build_lora_config(
        rank=int(lora_cfg.get("rank", 16)),
        alpha=lora_cfg.get("alpha"),
        scale=lora_cfg.get("scale"),
        preset=lora_cfg.get("preset"),
        dropout=float(lora_cfg.get("dropout", 0.05)),
        target_modules=lora_cfg.get("target_modules", "all-linear"),
        include_mlp=bool(lora_cfg.get("include_mlp", True)),
    )
    print(f"[LoRA] {describe_lora_config(peft_config)}")

    # ---- 6. Build DPO trainer ----
    dpo_config = build_dpo_config(cfg)

    # Pass eval_dataset=None when eval_strategy="no" to avoid OOM during eval
    use_eval_dataset = eval_dataset if dpo_config.eval_strategy != "no" else None

    lang_labels = None
    if use_balanced_sampler and train_dataset is not None and "lang" in train_dataset.column_names:
        lang_labels = list(train_dataset["lang"])
        from collections import Counter
        print(f"[lang-balance] sampler over {dict(Counter(lang_labels))}")

    trainer_cls = LangBalancedDPOTrainer if lang_labels else DPOTrainer
    trainer = trainer_cls(
        model=model,
        ref_model=None,
        peft_config=peft_config,
        args=dpo_config,
        train_dataset=train_dataset,
        eval_dataset=use_eval_dataset,
        tokenizer=tokenizer,
        **({"lang_labels": lang_labels, "sampler_seed": int(t_cfg.get("seed", 42))}
           if lang_labels else {}),
    )

    # ---- 7. Tokenize test dataset thủ công ----
    test_dataset_tokenized = None
    if test_dataset is not None:
        test_dataset_tokenized = test_dataset.map(
            _tokenize,
            fn_kwargs={
                "tokenizer": tokenizer,
                "args": dpo_config,
                "processor": None,
                "model": None,
            },
            batched=True,
            desc="Tokenizing test dataset",
        )

    # ---- 7. Train ----
    # Clear cache after precompute_ref_log_probs to free GPU memory
    torch.cuda.empty_cache()
    print("Starting DPO training...")
    trainer.train()

    # ---- 8. Save ----
    final_dir = os.path.join(dpo_config.output_dir, "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Training complete. Model saved to {final_dir}")

    # ---- 9. Optional: evaluate on test set ----
    if test_dataset_tokenized is not None:
        print("Evaluating on test set...")
        test_metrics = trainer.evaluate(
            eval_dataset=test_dataset_tokenized,
            metric_key_prefix="test",
        )
        print("Test metrics:", test_metrics)


def main():
    parser = argparse.ArgumentParser(description="DPO training for SLM")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/dpo_config.yaml",
        help="Path to DPO config YAML",
    )
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()