from typing import List, Dict
from datasets import Dataset
from transformers import PreTrainedTokenizer
from src.reward_verifier import VerifiableRewardVerifier
from src.utils import read_records

class DPODataLoader:
    def __init__(self, tokenizer: PreTrainedTokenizer):
        self.tokenizer = tokenizer

    def build_dpo_dataset(self, raw_data_path: str, verifier: VerifiableRewardVerifier) -> Dataset:
        raw_records = read_records(raw_data_path)

        dpo_data = {"prompt": [], "chosen": [], "rejected": []}

        for record in raw_records:
            pair = verifier.process_item(record)

            if pair["chosen"] != pair["rejected"]:
                dpo_data["prompt"].append(pair["prompt"])
                dpo_data["chosen"].append(pair["chosen"])
                dpo_data["rejected"].append(pair["rejected"])

        return Dataset.from_dict(dpo_data)
