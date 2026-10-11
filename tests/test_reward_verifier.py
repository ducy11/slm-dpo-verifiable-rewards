"""
Unit tests for VerifiableRewardVerifier
"""

import os
import unittest
from src.reward_verifier import VerifiableRewardVerifier
from src.utils import read_records

class TestVerifiableRewardVerifier(unittest.TestCase):
    def setUp(self):
        """Set up the verifier instance and load the sample item directly form cai_luong_triplets.json"""
        self.verifier = VerifiableRewardVerifier(alias_weight=0.4, fact_weight=0.6)

        self.test_facts = [
            {
                "subject": "Dạ cổ hoài lang", 
                "relation": "tác giả", 
                "object": "Cao Văn Lầu"
            },
            {
                "subject": "Dạ cổ hoài lang", 
                "relation": "năm sáng tác", 
                "object": "1919"}
        ]
        self.test_aliases = ["Cao Văn Lầu", "Sáu Lầu"]
        
        self.test_item = {
            "question_id": "cl_101",
            "prompt": "Bản 'Dạ cổ hoài lang' do ai sáng tác và ra đời vào năm nào?",
            "knowledge_facts": self.test_facts,
            "verified_aliases": self.test_aliases,
            "candidate_responses": [
                "Bản Dạ cổ hoài lang do nhạc sĩ Cao Văn Lầu sáng tác vào năm 1919.",
                "Bản Dạ cổ hoài lang do soạn giả Viễn Châu sáng tác vào năm 1955.",
            ],    
        }

    # ------------------------------------------------------------------
    # 1. UNIT TESTS: Mathematical logic test
    # ------------------------------------------------------------------
    def test_verify_candidate_perfect_match(self):
        """Test response matching all aliases and facts (expected score: 1.0)."""
        perfect_candidate = "Bản Dạ cổ hoài lang do nhạc sĩ Cao Văn Lầu (Sáu Lầu) sáng tác vào năm 1919."
        score = self.verifier.verify_candidate(
            perfect_candidate,
            self.test_facts,
            self.test_aliases
        )
        self.assertEqual(score, 1.0)

    def test_verify_candidate_hallucination(self):
        """Test response with hallucinated facts/aliases (expected score: 0.0)."""
        hallucinated_str = "Bản Dạ cổ hoài lang do soạn giả Viễn Châu sáng tác vào năm 1955."
        score = self.verifier.verify_candidate(
            hallucinated_str,
            self.test_facts,
            self.test_aliases
        )
        self.assertEqual(score, 0.0)

    
    def test_verify_candidate_partial_match(self):
        """Test a custom response matching the alias but only 1 out of 2 facts (expected score: 0.7)."""
        partial_str = "Bản Dạ cổ hoài lang do nhạc sĩ Cao Văn Lầu sáng tác vào thời kỳ đầu."
        score = self.verifier.verify_candidate(
            partial_str,
            self.test_facts,
            self.test_aliases
        )
        self.assertEqual(score, 0.7)

    def test_process_item_dpo_pair(self):
        """Test converting a single raw item into a valid DPO preference pair."""
        result = self.verifier.process_item(self.test_item)

        # Verify key presence and values
        self.assertEqual(result["question_id"], "cl_101")
        self.assertEqual(result["prompt"], self.test_item["prompt"])
        self.assertIn("Cao Văn Lầu", result["chosen"])
        self.assertIn("Viễn Châu", result["rejected"])
        
        # Verify score ordering
        self.assertEqual(result["chosen_score"], 1.0)
        self.assertEqual(result["rejected_score"], 0.0)
        self.assertGreater(result["chosen_score"], result["rejected_score"])

    # ------------------------------------------------------------------
    # 2. INTEGRATION TESTS: Test pipeline
    # ------------------------------------------------------------------
    def test_process_full_dataset(self):
        """Integration test: Convert full JSON dataset into DPO preference pairs.

        Needs the original Cai Luong pilot triplets, which are not part of this
        repo (the project moved on to ViQuAD / SQuAD / DuReader), so skip rather
        than fail when they are absent.
        """
        json_path = next(
            (
                p
                for p in (
                    "data/raw/cai_luong_triplets.jsonl",
                    "data/raw/cai_luong_triplets.json",
                )
                if os.path.exists(p)
            ),
            None,
        )
        if json_path is None:
            self.skipTest(
                "Optional dataset 'data/raw/cai_luong_triplets.{jsonl,json}' is not "
                "present; skipping the integration test."
            )
        
        # read_records() handles both .json (single array) and .jsonl (one
        # object per line), so either extension of the pilot dataset works.
        raw_data = read_records(json_path)

        dpo_pairs = self.verifier.process_dataset(raw_data)
        
        self.assertIsInstance(dpo_pairs, list)
        self.assertGreater(len(dpo_pairs), 0)

        for pair in dpo_pairs:
            self.assertIn("prompt", pair)
            self.assertIn("chosen", pair)
            self.assertIn("rejected", pair)
            self.assertIn("chosen_score", pair)
            self.assertIn("rejected_score", pair)
            self.assertGreater(pair["chosen_score"], pair["rejected_score"])

if __name__ == "__main__":
    unittest.main()