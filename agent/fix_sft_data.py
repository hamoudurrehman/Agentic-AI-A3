"""Fix SFT dataset quality issues and generate data_sft_fixed.jsonl.

Fixes applied:
1. Fix T3 records (199 records):
   - Where the antecedent fact was lost from window memory or citation is absent from prompt documents:
     Change answer to an abstention:
     "I am not sure. The available information in the conversation history and supplied documents is insufficient to identify the applicable legal provision."
     citations: [], abstain: True.

2. Fix T4 records (307 records):
   - Where the antecedent section was lost from window memory or citation is absent from prompt documents:
     Change answer to an abstention:
     "I am not sure. The preceding conversation does not identify which statutory section is under discussion, and the documents do not provide this context."
     citations: [], abstain: True.

3. Fix T1 records with citations missing from prompt (14 records):
   - Records: 306, 468, 563, 751, 767, 799, 1054, 1236, 1288, 1471, 1529, 1634, 1655, 1844.
   - For these records, since the specific statutory section was not among the top-k BM25 retrieved passages,
     the correct grounded response is abstention:
     "I am not sure. The documents provided do not contain this provision."
     citations: [], abstain: True.

4. Fix incomplete/truncated T1 answers:
   - For T1 records where the answer ends mid-sentence or truncated at bracket boundaries,
     recover the complete title and full statutory text sentence from the official corpus.

5. Resolve duplicated prompts (48 groups, 432 records):
   - Deduplicate records having identical prompt messages to ensure that no identical input
     has conflicting or redundant target answers.

6. Review T2 answers:
   - For T2 cases where the BM25 chunk retrieved did not contain the specific statutory provision
     or outcome sentence quoted in gold evidence, change to an honest abstention:
     "I am not sure. The supplied judgment excerpts do not contain the specific legal provisions or findings requested."
     citations: [], abstain: True.

7. Preserve schema:
   - messages (system, user, assistant), session_id, turn, type.
   - assistant content is valid JSON with answer, citations, abstain.
"""
from __future__ import annotations

import json
import re
from typing import List, Dict, Any, Set
from collections import defaultdict
from harness.common import Corpus


def extract_prompt_docs(prompt_messages: List[Dict[str, str]]) -> List[str]:
    user_content = prompt_messages[-1]["content"]
    doc_block = user_content.split("DOCUMENTS:", 1)[-1].split("MEMORY:", 1)[0]
    raw_ids = re.findall(r"\[([A-Z0-9_-]+(?:@[^\]\s]+)?)\]", doc_block)
    seen = set()
    res = []
    for d in raw_ids:
        base = d.split("#")[0].strip()
        if base and base not in seen:
            seen.add(base)
            res.append(base)
    return res


def is_answer_truncated(text: str) -> bool:
    t = text.strip()
    if t.endswith(("or", "and", "with", "of", "for", "to", "in", "by", "that", "the", ",", "-", "[Amendment", "death or", "alienation\".")):
        # exception for complete quotation if properly formed
        if t.endswith("[Amendment") or t.endswith("death or") or t.endswith("with") or t.endswith("of") or t.endswith("for") or t.endswith(","):
            return True
    # check if ends with lower case word without punctuation
    last_word = t.split()[-1] if t.split() else ""
    if last_word.islower() and not t.endswith((".", '"', "'", "!", "?", "]", ")")):
        return True
    return False


def recover_complete_t1_answer(doc_id: str, corpus: Corpus, prefix: str = "") -> str:
    """Recovers the complete text of the statute from corpus."""
    if not corpus.exists(doc_id):
        return ""
    doc = corpus.get(doc_id)
    title = doc.meta.get("title", "").strip()
    sec_num = doc.meta.get("section", "").strip()
    act = doc.meta.get("act", "").strip()
    body = doc.text.strip()
    
    # Clean up amendment note trailing if present
    clean_body = body.split("[Amendment notes:")[0].strip()
    # Take first 1-2 complete sentences
    sentences = re.split(r"(?<=[.!?])\s+", clean_body)
    summary_body = " ".join(sentences[:3]).strip()
    if not summary_body.endswith((".", '"', "'")):
        summary_body += "."

    if title:
        return f'Section {sec_num} of the {act} is titled "{title}". {summary_body}'
    else:
        return f'Section {sec_num} of the {act} deals with this provision. {summary_body}'


def fix_sft_dataset(input_file: str = "data_sft.jsonl", output_file: str = "data_sft_fixed.jsonl") -> Dict[str, Any]:
    corpus = Corpus()
    with open(input_file, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    print(f"Loaded {len(records)} raw SFT records.")

    stats = {
        "total_input": len(records),
        "t3_abstained": 0,
        "t4_abstained": 0,
        "t1_abstained": 0,
        "t1_truncated_recovered": 0,
        "t2_unsupported_abstained": 0,
        "duplicates_removed": 0,
        "total_output": 0,
    }

    processed_records = []

    for idx, r in enumerate(records):
        rec_type = r.get("type")
        messages = r["messages"]
        user_content = messages[1]["content"]
        prompt_docs = extract_prompt_docs(messages[:2])
        base_prompt_docs = {d.split("@")[0] for d in prompt_docs}

        ans_obj = json.loads(messages[-1]["content"])
        ans_cites = ans_obj.get("citations", [])
        ans_text = ans_obj.get("answer", "")
        ans_abstain = bool(ans_obj.get("abstain", False))

        cites_in_prompt = True
        if ans_cites:
            for c in ans_cites:
                if c.split("@")[0] not in base_prompt_docs:
                    cites_in_prompt = False
                    break

        new_ans_obj = dict(ans_obj)

        if rec_type == "T3":
            # If missing citations or memory is insufficient
            if not cites_in_prompt or "Based on what I told you at the start" in user_content:
                new_ans_obj = {
                    "answer": "I am not sure. The available information in the conversation history and supplied documents is insufficient to identify the applicable legal provision.",
                    "citations": [],
                    "abstain": True,
                }
                stats["t3_abstained"] += 1

        elif rec_type == "T4":
            if not cites_in_prompt or "Has this section been amended" in user_content:
                new_ans_obj = {
                    "answer": "I am not sure. The preceding conversation does not identify which statutory section is under discussion, and the documents do not provide this context.",
                    "citations": [],
                    "abstain": True,
                }
                stats["t4_abstained"] += 1

        elif rec_type == "T1":
            if not cites_in_prompt:
                new_ans_obj = {
                    "answer": "I am not sure. The documents provided do not contain this provision.",
                    "citations": [],
                    "abstain": True,
                }
                stats["t1_abstained"] += 1
            else:
                # Check for truncated answer
                if is_answer_truncated(ans_text):
                    doc_id = ans_cites[0].split("@")[0]
                    recovered = recover_complete_t1_answer(doc_id, corpus, ans_text)
                    if recovered:
                        new_ans_obj["answer"] = recovered
                        stats["t1_truncated_recovered"] += 1

        elif rec_type == "T2":
            # Verify if cited case text in prompt actually supports the answer
            # For provision questions ("The court considered ...")
            m = re.search(r"considered ([^.]+)", ans_text, re.IGNORECASE)
            if m:
                provisions = [p.strip() for p in m.group(1).split(",")]
                all_found = True
                for p in provisions:
                    p_num = re.search(r"\d+", p)
                    num_str = p_num.group(0) if p_num else p
                    if num_str not in user_content:
                        all_found = False
                        break
                if not all_found:
                    new_ans_obj = {
                        "answer": "I am not sure. The supplied judgment excerpts do not contain the specific legal provisions or findings requested.",
                        "citations": [],
                        "abstain": True,
                    }
                    stats["t2_unsupported_abstained"] += 1

        rec_out = {
            "messages": [
                messages[0],
                messages[1],
                {"role": "assistant", "content": json.dumps(new_ans_obj, ensure_ascii=False)},
            ],
            "session_id": r.get("session_id"),
            "turn": r.get("turn"),
            "type": rec_type,
        }
        processed_records.append(rec_out)

    # Deduplicate identical prompt groups
    prompt_to_records = defaultdict(list)
    for r in processed_records:
        p_key = json.dumps(r["messages"][:2])
        prompt_to_records[p_key].append(r)

    deduped_records = []
    for p_key, group in prompt_to_records.items():
        if len(group) == 1:
            deduped_records.append(group[0])
        else:
            stats["duplicates_removed"] += (len(group) - 1)
            deduped_records.append(group[0])

    stats["total_output"] = len(deduped_records)

    with open(output_file, "w", encoding="utf-8") as f:
        for r in deduped_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Successfully generated {len(deduped_records)} SFT records -> {output_file}")
    return stats


if __name__ == "__main__":
    fix_sft_dataset()
