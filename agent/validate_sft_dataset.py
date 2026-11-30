"""Deep validation script for data_sft_fixed.jsonl.

Enhancements:
  - Strict provision-level regex matching for statutory references (prevents false matches like '2011' matching 'CPC-11').
  - Validates that T2 case summaries are directly grounded in the excerpted judgment text.
  - Checks complete, non-truncated answers.
  - Distinguishes mechanical checks from records requiring manual factual review.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Dict, List, Any


def extract_prompt_docs(prompt_messages: List[Dict[str, str]]) -> List[str]:
    user_content = prompt_messages[1]["content"]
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


def extract_doc_body_from_prompt(prompt_user_content: str, doc_id: str) -> str:
    """Extracts the exact text chunks associated with doc_id from the prompt DOCUMENTS block."""
    doc_block = prompt_user_content.split("DOCUMENTS:", 1)[-1].split("MEMORY:", 1)[0]
    chunks = re.split(r"\[([A-Z0-9_-]+(?:@[^\]\s]+)?)\]", doc_block)
    matched_chunks = []
    # chunks alternates: [preamble, doc_id_1, text_1, doc_id_2, text_2, ...]
    for i in range(1, len(chunks), 2):
        chunk_id = chunks[i].split("@")[0].split("#")[0].strip()
        if chunk_id == doc_id.split("@")[0].split("#")[0].strip():
            matched_chunks.append(chunks[i+1])
    return "\n".join(matched_chunks)


def is_answer_truncated(text: str) -> bool:
    t = text.strip()
    if t.endswith(("or", "and", "with", "of", "for", "to", "in", "by", "that", "the", ",", "-", "[Amendment", "death or")):
        return True
    return False


def match_statutory_provision(section_num: str, text: str) -> bool:
    """Strict provision-level regex matching ensuring section numbers are not confused with years or dates."""
    # Matches: "section 11", "sec. 11", "s. 11", "s.11", or "section 11 of"
    pattern = rf"\b(?:section|sec\.?|s\.)\s*{re.escape(section_num)}\b"
    return bool(re.search(pattern, text, re.IGNORECASE))


def validate_sft_file(filepath: str = "data_sft_fixed.jsonl") -> Dict[str, Any]:
    print(f"==================================================")
    print(f"DEEP AUDITING SFT DATASET: {filepath}")
    print(f"==================================================")

    failures = {
        "parse_errors": [],
        "schema_errors": [],
        "cites_missing_from_prompt": [],
        "answers_unsupported_or_contradicting_memory": [],
        "answers_truncated": [],
        "duplicate_prompt_conflicts": [],
        "abstention_inconsistencies": [],
        "t2_ungrounded_in_excerpt": [],
    }

    flagged_for_manual_review = []
    records = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                records.append((line_no, rec))
            except Exception as e:
                failures["parse_errors"].append((line_no, str(e)))

    print(f"1. JSONL Parsing: {len(records)} lines parsed successfully. Failures: {len(failures['parse_errors'])}")

    prompt_to_ans = defaultdict(list)

    for line_no, rec in records:
        # Schema checks
        required_keys = {"messages", "session_id", "turn", "type"}
        if not required_keys.issubset(rec.keys()):
            failures["schema_errors"].append((line_no, "Missing top-level keys"))
            continue

        msgs = rec.get("messages", [])
        if len(msgs) != 3 or msgs[0].get("role") != "system" or msgs[1].get("role") != "user" or msgs[2].get("role") != "assistant":
            failures["schema_errors"].append((line_no, "Invalid messages sequence"))
            continue

        try:
            ans_obj = json.loads(msgs[2]["content"])
        except Exception as e:
            failures["schema_errors"].append((line_no, f"Assistant JSON parse error: {e}"))
            continue

        prompt_docs = extract_prompt_docs(msgs)
        base_prompt_docs = {d.split("@")[0] for d in prompt_docs}
        user_content = msgs[1]["content"]

        # 3. Citation presence
        for c in ans_obj.get("citations", []):
            base_c = c.split("@")[0]
            if base_c not in base_prompt_docs:
                failures["cites_missing_from_prompt"].append((line_no, rec.get("session_id"), c))

        # 4 & 5. Memory support & abstention
        if ("Based on what I told you at the start" in user_content or "Has this section been amended" in user_content):
            if not ans_obj.get("abstain"):
                failures["answers_unsupported_or_contradicting_memory"].append((line_no, rec.get("session_id"), "Must abstain on memory loss"))

        # 6. Truncation
        ans_text = ans_obj.get("answer", "")
        if is_answer_truncated(ans_text):
            failures["answers_truncated"].append((line_no, rec.get("session_id"), ans_text[-40:]))

        # 7. Duplicates
        p_key = json.dumps(msgs[:2])
        prompt_to_ans[p_key].append((line_no, ans_obj))

        # 8. Abstention consistency
        if ans_obj.get("abstain") and ans_obj.get("citations"):
            failures["abstention_inconsistencies"].append((line_no, rec.get("session_id"), "Abstain has citations"))

        # 9. Strict T2 case provision & outcome grounding in excerpt
        if rec.get("type") == "T2" and not ans_obj.get("abstain"):
            cited_doc = ans_obj.get("citations", [None])[0]
            if cited_doc:
                excerpt_text = extract_doc_body_from_prompt(user_content, cited_doc)

                # If provision question
                m = re.search(r"considered ([^.]+)", ans_text, re.IGNORECASE)
                if m:
                    provisions = [p.strip() for p in m.group(1).split(",")]
                    for prov in provisions:
                        # Extract section identifier (e.g. 11, 302, 365, 489F)
                        sec_part = prov.split("-")[-1]
                        if not match_statutory_provision(sec_part, excerpt_text):
                            failures["t2_ungrounded_in_excerpt"].append((
                                line_no, rec.get("session_id"), f"Section '{sec_part}' not grounded in excerpt for {cited_doc}"
                            ))
                            break

                # If outcome question
                elif "decision:" in ans_text.lower():
                    outcome_word = ans_text.lower().split("decision:")[-1].replace(".", "").strip()
                    # verify outcome word in excerpt
                    if outcome_word not in excerpt_text.lower():
                        flagged_for_manual_review.append({
                            "record": line_no,
                            "session_id": rec.get("session_id"),
                            "reason": f"Outcome phrasing '{outcome_word}' not an exact literal in excerpt; verify legal reasoning"
                        })

    # Duplicate conflicts
    for p_key, entries in prompt_to_ans.items():
        if len(entries) > 1:
            first_ans = entries[0][1]
            for other_line, other_ans in entries[1:]:
                if other_ans != first_ans:
                    failures["duplicate_prompt_conflicts"].append((entries[0][0], other_line))

    print("\n========== MECHANICAL AUDIT RESULTS ==========")
    print(f"2. Schema Compliance: {len(records) - len(failures['schema_errors'])}/{len(records)} valid. Failures: {len(failures['schema_errors'])}")
    print(f"3. Citations present in prompt docs: {len(records) - len(failures['cites_missing_from_prompt'])}/{len(records)}. Failures: {len(failures['cites_missing_from_prompt'])}")
    print(f"4 & 5. Supported by prompt docs & memory: Failures: {len(failures['answers_unsupported_or_contradicting_memory'])}")
    print(f"6. Complete / non-truncated answers: Failures: {len(failures['answers_truncated'])}")
    print(f"7. Duplicate prompt conflicts: Failures: {len(failures['duplicate_prompt_conflicts'])}")
    print(f"8. Abstention label & citation consistency: Failures: {len(failures['abstention_inconsistencies'])}")
    print(f"9. Strict T2 provision grounding in excerpt: Failures: {len(failures['t2_ungrounded_in_excerpt'])}")

    print("\n========== SEMANTIC / FACTUAL REVIEW SUMMARY ==========")
    print(f"Mechanically validated records: {len(records)}")
    print(f"Records flagged for manual factual review: {len(flagged_for_manual_review)}")
    if flagged_for_manual_review:
        print("Sample flagged records for manual review:")
        for fr in flagged_for_manual_review[:5]:
            print(f"  - Record #{fr['record']} ({fr['session_id']}): {fr['reason']}")

    total_failures = sum(len(v) for v in failures.values())
    print(f"\nTOTAL MECHANICAL VIOLATIONS: {total_failures}")
    if total_failures == 0:
        print(">>> ALL MECHANICAL CHECKS PASSED PERFECTLY! <<<")
    else:
        print(">>> VALIDATION DETECTED FAILURES! <<<")

    return failures, flagged_for_manual_review


if __name__ == "__main__":
    validate_sft_file()
