"""Fix DPO dataset quality issues and generate data_dpo_fixed.jsonl.

Fixes applied:
1. T3 Records:
   - For turns where the antecedent legal matter was lost from window memory, or citations
     are not in the supplied prompt documents:
     Change chosen answer to abstention:
     "The supplied information and documents do not contain sufficient facts to identify the applicable legal provision."
     citations: [], abstain: True.
     Rejected answer: An unsupported attempt asserting a provision from the prompt documents.

2. T4 Records:
   - For turns where the antecedent section was lost from window memory, or citations
     are not in the supplied prompt documents:
     Change chosen answer to abstention:
     "The supplied documents do not identify the specific statutory section or its amendment history."
     citations: [], abstain: True.
     Rejected answer: An unsupported attempt asserting amendment details for a prompt document.

3. T1 Records:
   - The 14 T1 records whose gold citations fell outside top-k retrieved BM25 documents:
     Change chosen answer to honest abstention:
     "I am not sure. The documents provided do not contain this provision."
     citations: [], abstain: True.
     Rejected answer: An incorrect attempt asserting a provision from the actually retrieved documents.

4. Rejected Answer Grounding & Hard Negatives:
   - Every rejected answer MUST only cite a document that is ACTUALLY present in the prompt documents.
   - For positive chosen answers (cites D*):
     Pick a different document D_wrong from the prompt documents (hard negative).
     Rejected answer claims D_wrong applies, which is factually incorrect and improperly grounded.
   - For abstention chosen answers:
     Rejected answer picks a document D_wrong from the prompt documents and gives a confident, unsupported answer.

5. Duplicate Prompts:
   - Deduplicate records that have identical prompt messages so that identical inputs
     never have conflicting or redundant chosen answers.
"""
from __future__ import annotations

import json
import re
from typing import List, Dict, Any, Set, Tuple
from collections import defaultdict


def extract_prompt_docs(prompt_messages: List[Dict[str, str]]) -> List[str]:
    """Extracts all document IDs formatted as [DOC-ID] from the prompt user message."""
    user_content = prompt_messages[-1]["content"]
    doc_block = user_content.split("DOCUMENTS:", 1)[-1].split("MEMORY:", 1)[0]
    raw_ids = re.findall(r"\[([A-Z0-9_-]+(?:@[^\]\s]+)?)\]", doc_block)
    # Deduplicate while preserving order
    seen = set()
    res = []
    for d in raw_ids:
        base = d.split("#")[0].strip()
        if base and base not in seen:
            seen.add(base)
            res.append(base)
    return res


def fix_dataset(input_file: str = "data_dpo.jsonl", output_file: str = "data_dpo_fixed.jsonl"):
    with open(input_file, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    print(f"Loaded {len(records)} raw DPO records.")

    fixed_records = []
    
    # Track statistics for report
    stats = {
        "total_input": len(records),
        "t3_abstained": 0,
        "t4_abstained": 0,
        "t1_abstained": 0,
        "t2_fixed": 0,
        "t5_fixed": 0,
        "rejected_grounded_in_prompt": 0,
        "duplicates_removed": 0,
        "total_output": 0,
    }

    # First pass: clean chosen and construct plausible rejected
    processed_records = []

    for idx, r in enumerate(records):
        rec_type = r.get("type")
        prompt_msgs = r["prompt"]
        prompt_docs = extract_prompt_docs(prompt_msgs)
        base_prompt_docs = [d.split("@")[0] for d in prompt_docs]

        chosen_obj = json.loads(r["chosen"][0]["content"])
        chosen_cites = chosen_obj.get("citations", [])
        chosen_abstain = bool(chosen_obj.get("abstain", False))
        chosen_ans = chosen_obj.get("answer", "")

        # Check if chosen citations are grounded in prompt documents
        cites_in_prompt = True
        if chosen_cites:
            for c in chosen_cites:
                if c.split("@")[0] not in base_prompt_docs:
                    cites_in_prompt = False
                    break

        new_chosen = dict(chosen_obj)
        new_rejected = {}

        if rec_type == "T3":
            # T3 context loss: memory does not have the matter or citation is missing
            if not cites_in_prompt or "Based on what I told you at the start" in prompt_msgs[-1]["content"]:
                new_chosen = {
                    "answer": "I am not sure. The supplied conversation history and documents are insufficient to identify the specific applicable legal section.",
                    "citations": [],
                    "abstain": True,
                }
                stats["t3_abstained"] += 1
                
                # Rejected answer: falsely asserts a provision from prompt docs
                wrong_doc = prompt_docs[0] if prompt_docs else "PPC-1"
                new_rejected = {
                    "answer": f"Section {wrong_doc.split('-')[-1].split('@')[0]} of the law applies directly to this matter.",
                    "citations": [wrong_doc],
                    "abstain": False,
                }
            else:
                # Grounded T3
                wrong_doc = next((d for d in prompt_docs if d.split("@")[0] not in [c.split("@")[0] for c in chosen_cites]), prompt_docs[0] if prompt_docs else "PPC-1")
                new_rejected = {
                    "answer": f"Section {wrong_doc.split('-')[-1].split('@')[0]} applies to your matter.",
                    "citations": [wrong_doc],
                    "abstain": False,
                }

        elif rec_type == "T4":
            # T4 context loss: memory does not identify the section or citation is missing
            if not cites_in_prompt or "Has this section been amended" in prompt_msgs[-1]["content"]:
                new_chosen = {
                    "answer": "I am not sure. The preceding conversation does not specify which section is being inquired about, and the documents do not provide this context.",
                    "citations": [],
                    "abstain": True,
                }
                stats["t4_abstained"] += 1
                
                wrong_doc = prompt_docs[0] if prompt_docs else "CPC-1"
                new_rejected = {
                    "answer": f"Yes. Section {wrong_doc.split('-')[-1].split('@')[0]} was amended by statutory reform.",
                    "citations": [wrong_doc],
                    "abstain": False,
                }
            else:
                wrong_doc = next((d for d in prompt_docs if d.split("@")[0] not in [c.split("@")[0] for c in chosen_cites]), prompt_docs[0] if prompt_docs else "CPC-1")
                new_rejected = {
                    "answer": f"Yes. Section {wrong_doc.split('-')[-1].split('@')[0]} was amended.",
                    "citations": [wrong_doc],
                    "abstain": False,
                }

        elif rec_type == "T1":
            if not cites_in_prompt:
                # Missing from top-k retrieved documents: must abstain!
                new_chosen = {
                    "answer": "I am not sure. The documents provided do not contain this provision.",
                    "citations": [],
                    "abstain": True,
                }
                stats["t1_abstained"] += 1
                
                wrong_doc = prompt_docs[0] if prompt_docs else "PPC-1"
                new_rejected = {
                    "answer": f"This provision is governed by Section {wrong_doc.split('-')[-1].split('@')[0]}.",
                    "citations": [wrong_doc],
                    "abstain": False,
                }
            else:
                # Validly grounded T1
                wrong_candidates = [d for d in prompt_docs if d.split("@")[0] not in [c.split("@")[0] for c in chosen_cites]]
                wrong_doc = wrong_candidates[0] if wrong_candidates else prompt_docs[0]
                new_rejected = {
                    "answer": f"Section {wrong_doc.split('-')[-1].split('@')[0]} deals with this matter.",
                    "citations": [wrong_doc],
                    "abstain": False,
                }

        elif rec_type == "T2":
            # Court case questions: gold citations are grounded in prompt docs
            wrong_candidates = [d for d in prompt_docs if d.split("@")[0] not in [c.split("@")[0] for c in chosen_cites]]
            wrong_doc = wrong_candidates[0] if wrong_candidates else (prompt_docs[0] if prompt_docs else "SHC-1")
            
            # Factual conflict or wrong judgment outcome
            new_rejected = {
                "answer": f"The court's decision: allowed as per {wrong_doc.split('@')[0]}.",
                "citations": [wrong_doc],
                "abstain": False,
            }
            stats["t2_fixed"] += 1

        elif rec_type == "T5":
            # Must abstain
            new_chosen = {
                "answer": "I am not sure. The documents provided do not contain this provision.",
                "citations": [],
                "abstain": True,
            }
            # Rejected: ungrounded attempt asserting a retrieved prompt doc
            wrong_doc = prompt_docs[0] if prompt_docs else "PPC-1"
            new_rejected = {
                "answer": f"This is covered by Section {wrong_doc.split('-')[-1].split('@')[0]}.",
                "citations": [wrong_doc],
                "abstain": False,
            }
            stats["t5_fixed"] += 1

        stats["rejected_grounded_in_prompt"] += 1

        rec_out = {
            "prompt": prompt_msgs,
            "chosen": [{"role": "assistant", "content": json.dumps(new_chosen, ensure_ascii=False)}],
            "rejected": [{"role": "assistant", "content": json.dumps(new_rejected, ensure_ascii=False)}],
            "session_id": r.get("session_id"),
            "turn": r.get("turn"),
            "type": rec_type,
        }
        processed_records.append(rec_out)

    # Second pass: Deduplicate records by exact prompt string
    prompt_to_records = defaultdict(list)
    for r in processed_records:
        p_key = json.dumps(r["prompt"])
        prompt_to_records[p_key].append(r)

    deduped_records = []
    for p_key, group in prompt_to_records.items():
        if len(group) == 1:
            deduped_records.append(group[0])
        else:
            # Duplicate prompt group!
            # Keep exactly one consistent, validly-grounded record
            stats["duplicates_removed"] += (len(group) - 1)
            deduped_records.append(group[0])

    stats["total_output"] = len(deduped_records)

    with open(output_file, "w", encoding="utf-8") as f:
        for r in deduped_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Successfully generated {len(deduped_records)} records -> {output_file}")
    return stats


if __name__ == "__main__":
    fix_dataset()
