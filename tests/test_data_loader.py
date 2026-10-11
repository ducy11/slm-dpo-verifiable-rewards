"""
Unit tests for DPODataLoader
"""

import unittest
from unittest.mock import MagicMock, patch
from datasets import Dataset
from src.data_loader import DPODataLoader

class TestDPODataLoader(unittest.TestCase):
    
    def setUp(self):
        """Set up mock tokenizer, mock verifier, and dataloader instance"""
        self.mock_tokenizer = MagicMock()
        self.mock_verifier = MagicMock()
        self.data_loader = DPODataLoader(tokenizer=self.mock_tokenizer)

        self.sample_raw_records = [
            {
                "prompt": "Bản 'Dạ cổ hoài lang' do ai sáng tác?",
                "responses": [
                    "Bản Dạ cổ hoài lang do Cao Văn Lầu sáng tác.",
                    "Bản Dạ cổ hoài lang do Viễn Châu sáng tác."
                ]
            }
        ]

    def test_init(self):
        """Test initialization and tokenizer assignment"""
        self.assertEqual(self.data_loader.tokenizer, self.mock_tokenizer)

    @patch("src.data_loader.read_records")
    def test_build_dpo_dataset_success(self, mock_read_records):
        """Test building dataset with valid preference pairs"""
        # build_dpo_dataset() goes through read_records(), which calls
        # os.path.exists() first -- so patching builtins.open/json.load never
        # took effect and the test died with FileNotFoundError. Patch the name
        # that src/data_loader.py actually imported instead.
        mock_read_records.return_value = self.sample_raw_records

        self.mock_verifier.process_item.return_value = {
            "question_id": "cl_101",
            "prompt": "Bản 'Dạ cổ hoài lang' do ai sáng tác?",
            "chosen": "Bản Dạ cổ hoài lang do Cao Văn Lầu sáng tác.",
            "rejected": "Bản Dạ cổ hoài lang do Viễn Châu sáng tác.",
            "chosen_score": 1.0,
            "rejected_score": 0.0
        }

        dataset = self.data_loader.build_dpo_dataset(
            raw_data_path="data/raw/cai_luong_triplets.jsonl",
            verifier=self.mock_verifier
        )

        self.assertIsInstance(dataset, Dataset)
        self.assertEqual(len(dataset), 1)
        self.assertEqual(dataset[0]["prompt"], "Bản 'Dạ cổ hoài lang' do ai sáng tác?")
        self.assertEqual(dataset[0]["chosen"], "Bản Dạ cổ hoài lang do Cao Văn Lầu sáng tác.")
        self.assertEqual(dataset[0]["rejected"], "Bản Dạ cổ hoài lang do Viễn Châu sáng tác.")
        self.mock_verifier.process_item.assert_called_once()

    @patch("src.data_loader.read_records")
    def test_build_dpo_dataset_filters_identical_pairs(self, mock_read_records):
        mock_read_records.return_value = self.sample_raw_records

        self.mock_verifier.process_item.return_value = {
            "prompt": "Bản 'Dạ cổ hoài lang' do ai sáng tác?",
            "chosen": "Cùng một câu trả lời",
            "rejected": "Cùng một câu trả lời"
        }

        dataset = self.data_loader.build_dpo_dataset("data/raw/dummy.jsonl", self.mock_verifier)

        self.assertIsInstance(dataset, Dataset)
        self.assertEqual(len(dataset), 0)
        
if __name__ == "__main__":
    unittest.main()
