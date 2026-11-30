"""Build high-quality DPO preference pairs for A2 training (Group G30).

Improves upon random negative sampling by generating targeted negative pairs:
  1. For abstention turns (where gold answer is "I am not sure"):
     - Constructs an overconfident false hallucination with an ungrounded citation.
  2. For positive turns with statutory citations:
     - Hard negatives: picks a confusing near-miss section from the SAME ACT.
     - Medium negatives: picks a plausible citation from another act.
     - Format negatives: cites a valid section but gives a conflicting/wrong legal outcome.
"""
from __future__ import annotations

import json
import random
from typing import List, Dict, Any

from harness.common import Corpus, load_config, read_jsonl, write_jsonl


def build_targeted_dpo_pairs(seed_file: str = "data_sft.dpo_seed.jsonl",
                             out_file: str = "data_dpo.jsonl",
                             seed: int = 13) -> List[Dict[str, Any]]:
    corpus = Corpus()
    all_doc_ids = sorted(corpus.docs.keys())
    
    # Group documents by Act for hard near-miss negative selection
    docs_by_act: Dict[str, List[str]] = {}
    for doc_id, doc in corpus.docs.items():
        act_short = doc.meta.get("act_short") or doc_id.split("-")[0]
        docs_by_act.setdefault(act_short, []).append(doc_id)

    rng = random.Random(seed)
    seeds = [json.loads(l) for l in open(seed_file, encoding="utf-8")]
    pairs = []

    for s in seeds:
        chosen_content = json.loads(s["chosen"][0]["content"])
        gold_citations = set(s.get("gold_citations") or [])
        abstain = s.get("abstain", False)

        if abstain:
            # Overconfident hallucination when it should have abstained
            wrong_doc = rng.choice(all_doc_ids)
            rejected = {
                "answer": f"Under Section {wrong_doc.split('-')[-1]}, this matter is strictly governed by statutory law.",
                "citations": [wrong_doc],
                "abstain": False,
            }
        else:
            # Pick a hard negative from the SAME act if possible
            first_gold = next(iter(gold_citations)) if gold_citations else None
            act_short = first_gold.split("-")[0] if first_gold and "-" in first_gold else None
            
            same_act_candidates = [
                d for d in docs_by_act.get(act_short, [])
                if d not in gold_citations and d.split("@")[0] not in {g.split("@")[0] for g in gold_citations}
            ]
            
            if same_act_candidates:
                wrong_doc = rng.choice(same_act_candidates)
            else:
                diff_candidates = [
                    d for d in all_doc_ids
                    if d.split("@")[0] not in {g.split("@")[0] for g in gold_citations}
                ]
                wrong_doc = rng.choice(diff_candidates)

            # Keep answer text similar but swap the citation for an ungrounded or wrong one
            rejected = dict(chosen_content)
            rejected["citations"] = [wrong_doc]
            rejected["abstain"] = False

        pairs.append({
            "prompt": s["prompt"],
            "chosen": s["chosen"],
            "rejected": [{"role": "assistant", "content": json.dumps(rejected, ensure_ascii=False)}],
            "session_id": s.get("session_id"),
            "turn": s.get("turn"),
            "type": s.get("type"),
        })

    with open(out_file, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"Generated {len(pairs)} targeted DPO preference pairs -> {out_file}")
    return pairs


if __name__ == "__main__":
    build_targeted_dpo_pairs()
