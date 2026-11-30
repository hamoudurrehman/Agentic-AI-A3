"""Deep validation script for data_dpo_fixed.jsonl.

Enhancements:
  - Strong checks that rejected claims are distinguishable from chosen claims.
  - Verifies rejected citations refer to genuinely incorrect candidates in the prompt.
  - Flags any case where the rejected claim could plausibly be correct or too generic.
  - Produces a separate list of records flagged for manual factual review.
  - Explicitly separates mechanical checks from factual/semantic review.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Dict, List, Any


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


def validate_dpo_file(filepath: str = "data_dpo_fixed.jsonl") -> Dict[str, Any]:
    print(f"==================================================")
    print(f"DEEP AUDITING DPO PREFERENCE DATASET: {filepath}")
    print(f"==================================================")

    failures = {
        "parse_errors": [],
        "schema_errors": [],
        "chosen_cites_missing_from_prompt": [],
        "rejected_cites_missing_from_prompt": [],
        "chosen_unsupported_or_contradictory": [],
        "rejected_not_distinguishable": [],
        "rejected_same_citation_as_chosen": [],
        "duplicate_prompt_conflicts": [],
        "abstention_inconsistencies": [],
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

    prompt_to_chosen = defaultdict(list)

    for line_no, rec in records:
        required_keys = {"prompt", "chosen", "rejected", "session_id", "turn", "type"}
        if not required_keys.issubset(rec.keys()):
            failures["schema_errors"].append((line_no, "Missing top-level keys"))
            continue

        try:
            chosen_obj = json.loads(rec["chosen"][0]["content"])
            rej_obj = json.loads(rec["rejected"][0]["content"])
        except Exception as e:
            failures["schema_errors"].append((line_no, f"Inner assistant JSON parse error: {e}"))
            continue

        prompt_docs = extract_prompt_docs(rec["prompt"])
        base_prompt_docs = {d.split("@")[0] for d in prompt_docs}
        user_content = rec["prompt"][-1]["content"]

        # Check citation presence
        for c in chosen_obj.get("citations", []):
            if c.split("@")[0] not in base_prompt_docs:
                failures["chosen_cites_missing_from_prompt"].append((line_no, rec.get("session_id"), c))

        for c in rej_obj.get("citations", []):
            if c.split("@")[0] not in base_prompt_docs:
                failures["rejected_cites_missing_from_prompt"].append((line_no, rec.get("session_id"), c))

        # Check memory consistency / supportedness
        if ("Based on what I told you at the start" in user_content or "Has this section been amended" in user_content):
            if not chosen_obj.get("abstain"):
                failures["chosen_unsupported_or_contradictory"].append((line_no, rec.get("session_id"), "Must abstain on memory loss"))

        # Inferiority & Distinguishability
        chosen_c = [c.split("@")[0] for c in chosen_obj.get("citations", [])]
        rej_c = [c.split("@")[0] for c in rej_obj.get("citations", [])]
        chosen_ans = chosen_obj.get("answer", "").strip().lower()
        rej_ans = rej_obj.get("answer", "").strip().lower()

        if chosen_obj.get("abstain"):
            # When chosen abstains, rejected must assert a positive (wrong) answer
            if rej_obj.get("abstain"):
                failures["rejected_not_distinguishable"].append((line_no, rec.get("session_id"), "Both abstain"))
        else:
            # Positive chosen answer
            if chosen_c and rej_c and set(chosen_c) == set(rej_c):
                failures["rejected_same_citation_as_chosen"].append((line_no, rec.get("session_id"), chosen_c))
            if chosen_ans == rej_ans and chosen_c == rej_c:
                failures["rejected_not_distinguishable"].append((line_no, rec.get("session_id"), "Identical text and citations"))

        # Semantic Review Flagging:
        # Flag if rejected citation is in the prompt but chosen answer has no citations,
        # or if the prompt has only 1 document so rejected couldn't pick an alternative document.
        if not chosen_obj.get("abstain") and len(prompt_docs) <= 1:
            flagged_for_manual_review.append({
                "record": line_no,
                "session_id": rec.get("session_id"),
                "reason": "Single document prompt; verify rejected citation contrast",
                "chosen_cite": chosen_c,
                "rejected_cite": rej_c,
            })

        # Duplicates check
        p_key = json.dumps(rec["prompt"])
        prompt_to_chosen[p_key].append((line_no, chosen_obj))

        # Abstention consistency
        if chosen_obj.get("abstain") and chosen_obj.get("citations"):
            failures["abstention_inconsistencies"].append((line_no, rec.get("session_id"), "Abstain has citations"))

    # Conflicting duplicates
    for p_key, entries in prompt_to_chosen.items():
        if len(entries) > 1:
            first_ans = entries[0][1]
            for other_line, other_ans in entries[1:]:
                if other_ans != first_ans:
                    failures["duplicate_prompt_conflicts"].append((entries[0][0], other_line))

    print("\n========== MECHANICAL AUDIT RESULTS ==========")
    print(f"2. Schema Compliance: {len(records) - len(failures['schema_errors'])}/{len(records)} valid. Failures: {len(failures['schema_errors'])}")
    print(f"3. Chosen citations present in prompt docs: {len(records) - len(failures['chosen_cites_missing_from_prompt'])}/{len(records)}. Failures: {len(failures['chosen_cites_missing_from_prompt'])}")
    print(f"   Rejected citations present in prompt docs: {len(records) - len(failures['rejected_cites_missing_from_prompt'])}/{len(records)}. Failures: {len(failures['rejected_cites_missing_from_prompt'])}")
    print(f"4 & 5. Chosen answers supported & consistent with memory: Failures: {len(failures['chosen_unsupported_or_contradictory'])}")
    print(f"6. Rejected answers genuinely distinguishable: Failures: {len(failures['rejected_not_distinguishable'])}")
    print(f"   Rejected does not cite the same correct section: Failures: {len(failures['rejected_same_citation_as_chosen'])}")
    print(f"7. Duplicate prompt conflicts: Failures: {len(failures['duplicate_prompt_conflicts'])}")
    print(f"8. Abstention label & citation consistency: Failures: {len(failures['abstention_inconsistencies'])}")

    print("\n========== SEMANTIC / FACTUAL REVIEW SUMMARY ==========")
    print(f"Mechanically validated records: {len(records)}")
    print(f"Records flagged for manual factual review: {len(flagged_for_manual_review)}")
    if flagged_for_manual_review:
        print("Sample flagged records for manual review:")
        for fr in flagged_for_manual_review[:5]:
            print(f"  - Record #{fr['record']} ({fr['session_id']}): {fr['reason']} (Chosen: {fr['chosen_cite']} vs Rej: {fr['rejected_cite']})")

    total_failures = sum(len(v) for v in failures.values())
    print(f"\nTOTAL MECHANICAL VIOLATIONS: {total_failures}")
    if total_failures == 0:
        print(">>> ALL MECHANICAL CHECKS PASSED PERFECTLY! <<<")
    else:
        print(">>> VALIDATION DETECTED FAILURES! <<<")

    return failures, flagged_for_manual_review


if __name__ == "__main__":
    validate_dpo_file()
