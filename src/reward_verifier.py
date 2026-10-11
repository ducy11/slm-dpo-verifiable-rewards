"""
Purpose: Verifiable Reward Verification based on Knowledge Triplets and Verified Aliases
         to label DPO preference data
"""
import re
from typing import List, Dict, Any

class VerifiableRewardVerifier:
    def __init__(self, alias_weight: float = 0.4, fact_weight: float = 0.6):
        """
        Initialize the verifier with weighting parameters:
        - alias_weight: Weight assigned to the presence of verified aliases (verified_aliases)
        - fact_weight: Weight assigned to the presence of factual objects (knowledge_facts)
        """
        self.alias_weight = alias_weight
        self.fact_weight = fact_weight

    def verify_candidate(self, candidate: str, knowledge_facts: List[Dict[str, str]], verified_aliases: List[str]) -> float:
        """
        Calculate the Verifiable Reward score for a candidate response.
        Return a score bounded within [0.0, 1.0].
        """
        candidate_lower = candidate.lower()

        alias_score = 0.0
        if verified_aliases:
            has_alias = any(
                alias.lower() in candidate_lower for alias in verified_aliases
            )
            alias_score = 1.0 if has_alias else 0.0

        fact_score = 0.0
        if knowledge_facts:
            matched_facts = 0
            for fact in knowledge_facts:
                obj_entity = fact.get("object", "").lower()
                if obj_entity and obj_entity in candidate_lower:
                    matched_facts += 1
            
            fact_score = matched_facts / len(knowledge_facts)

        total_score = (alias_score * self.alias_weight) + (fact_score * self.fact_weight)
        return round(total_score, 4)
    
    def process_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a single raw data item to generate a DPO preference pair (Chosen vs. Rejected)
        """
        question_id = item.get("question_id", "")
        prompt = item.get("prompt", "")
        facts = item.get("knowledge_facts", [])
        aliases = item.get("verified_aliases", [])
        candidates = item.get("candidate_responses", [])

        if not candidates or len(candidates) < 2:
            raise ValueError(
                f"Record {question_id} requires at least 2 responses in candidate_responses to create a DPO pair."
            )

        scored_candidates: List[tuple] = []
        for cand in candidates:
            score = self.verify_candidate(cand, facts, aliases)
            scored_candidates.append((cand, score))

        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        chosen_text, chosen_score = scored_candidates[0]
        rejected_text, rejected_score = scored_candidates[-1]

        return {
            "question_id": question_id,
            "prompt": prompt,
            "chosen": chosen_text,
            "rejected": rejected_text,
            "chosen_score": chosen_score,
            "rejected_score": rejected_score
        }
        
    def process_dataset(self, dataset: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Convert the entire raw dataset into a complete DPO preference dataset
        """
        dpo_pairs = []
        for item in dataset:
            pair = self.process_item(item)
            if pair["chosen_score"] > pair["rejected_score"]:
                dpo_pairs.append(pair)
        return dpo_pairs
        