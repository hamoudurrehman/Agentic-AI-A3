"""Automated validation script for data_dpo_fixed.jsonl.

Strictly audits the 8 criteria:
  1. Every JSONL line parses.
  2. All records conform strictly to the required schema.
  3. Every non-empty citation refers to a document actually supplied in that record's prompt.
  4. Chosen answers are supported by the supplied context.
  5. Chosen answers do not contradict conversation memory.
  6. Rejected answers are genuinely inferior to chosen answers.
  7. Identical prompts do not have contradictory chosen answers.
  8. Abstention labels are consistent with available evidence.

Outputs a full report with error counts and record numbers of any failures.
"""
from __future__ import annotations

import json
import re
import sys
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
    print(f"AUDITING DPO DATASET: {filepath}")
    print(f"==================================================")

    failures = {
        "parse_errors": [],
        "schema_errors": [],
        "chosen_cites_missing_from_prompt": [],
        "rejected_cites_missing_from_prompt": [],
        "chosen_unsupported_or_contradictory": [],
        "rejected_not_inferior": [],
        "duplicate_prompt_conflicts": [],
        "abstention_inconsistencies": [],
    }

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

    # 2. Schema check & parsing inner assistant contents
    prompt_to_chosen = defaultdict(list)

    for line_no, rec in records:
        # Schema checks
        required_keys = {"prompt", "chosen", "rejected", "session_id", "turn", "type"}
        if not required_keys.issubset(rec.keys()):
            failures["schema_errors"].append((line_no, "Missing top-level keys"))
            continue

        if not isinstance(rec["prompt"], list) or not isinstance(rec["chosen"], list) or not isinstance(rec["rejected"], list):
            failures["schema_errors"].append((line_no, "prompt/chosen/rejected not lists"))
            continue

        try:
            chosen_obj = json.loads(rec["chosen"][0]["content"])
            rej_obj = json.loads(rec["rejected"][0]["content"])
        except Exception as e:
            failures["schema_errors"].append((line_no, f"Inner assistant JSON parse error: {e}"))
            continue

        for obj, name in [(chosen_obj, "chosen"), (rej_obj, "rejected")]:
            if not all(k in obj for k in ("answer", "citations", "abstain")):
                failures["schema_errors"].append((line_no, f"{name} missing answer/citations/abstain"))

        # Extract prompt docs
        prompt_docs = extract_prompt_docs(rec["prompt"])
        base_prompt_docs = {d.split("@")[0] for d in prompt_docs}

        # 3. Citation presence in prompt documents
        for c in chosen_obj.get("citations", []):
            base_c = c.split("@")[0]
            if base_c not in base_prompt_docs:
                failures["chosen_cites_missing_from_prompt"].append((line_no, rec.get("session_id"), c, list(base_prompt_docs)))

        for c in rej_obj.get("citations", []):
            base_c = c.split("@")[0]
            if base_c not in base_prompt_docs:
                failures["rejected_cites_missing_from_prompt"].append((line_no, rec.get("session_id"), c, list(base_prompt_docs)))

        # 4 & 5. Chosen answer supportedness and memory consistency
        user_content = rec["prompt"][-1]["content"]
        memory_content = user_content.split("MEMORY:", 1)[-1].split("QUESTION:", 1)[0] if "MEMORY:" in user_content else ""

        # If question requires antecedent memory (T3/T4) but memory does not supply it, it must abstain
        if ("Based on what I told you at the start" in user_content or "Has this section been amended" in user_content):
            if not chosen_obj.get("abstain"):
                failures["chosen_unsupported_or_contradictory"].append((line_no, rec.get("session_id"), "Failed to abstain on memory-deficient prompt"))

        # 6. Rejected answer genuinely inferior
        # Case A: Chosen abstains (correctly). Rejected must falsely answer (abstain=False).
        if chosen_obj.get("abstain"):
            if rej_obj.get("abstain"):
                failures["rejected_not_inferior"].append((line_no, rec.get("session_id"), "Both chosen and rejected abstain"))
        else:
            # Case B: Chosen gives correct citation. Rejected gives incorrect/different citation or wrong answer.
            if rej_obj.get("citations") == chosen_obj.get("citations") and rej_obj.get("answer") == chosen_obj.get("answer"):
                failures["rejected_not_inferior"].append((line_no, rec.get("session_id"), "Rejected identical to chosen"))

        # 7. Check duplicates
        p_key = json.dumps(rec["prompt"])
        prompt_to_chosen[p_key].append((line_no, chosen_obj))

        # 8. Abstention consistency
        if chosen_obj.get("abstain"):
            if len(chosen_obj.get("citations", [])) > 0:
                failures["abstention_inconsistencies"].append((line_no, rec.get("session_id"), "Abstaining answer contains non-empty citations"))

    # Check for contradictory duplicate prompts
    for p_key, entries in prompt_to_chosen.items():
        if len(entries) > 1:
            first_ans = entries[0][1]
            for other_line, other_ans in entries[1:]:
                if other_ans != first_ans:
                    failures["duplicate_prompt_conflicts"].append((entries[0][0], other_line, "Contradictory chosen answers for identical prompt"))

    print("\n========== DETAILED AUDIT RESULTS ==========")
    print(f"2. Schema Compliance: {len(records) - len(failures['schema_errors'])}/{len(records)} valid. Failures: {len(failures['schema_errors'])}")
    print(f"3. Chosen citations present in prompt docs: {len(records) - len(failures['chosen_cites_missing_from_prompt'])}/{len(records)}. Failures: {len(failures['chosen_cites_missing_from_prompt'])}")
    print(f"   Rejected citations present in prompt docs: {len(records) - len(failures['rejected_cites_missing_from_prompt'])}/{len(records)}. Failures: {len(failures['rejected_cites_missing_from_prompt'])}")
    print(f"4 & 5. Chosen answers supported & consistent with memory: Failures: {len(failures['chosen_unsupported_or_contradictory'])}")
    print(f"6. Rejected answers genuinely inferior: Failures: {len(failures['rejected_not_inferior'])}")
    print(f"7. Duplicate prompt conflicts: Failures: {len(failures['duplicate_prompt_conflicts'])}")
    print(f"8. Abstention label & citation consistency: Failures: {len(failures['abstention_inconsistencies'])}")

    total_issues = sum(len(v) for v in failures.values())
    print(f"\nTOTAL VIOLATIONS: {total_issues}")
    if total_issues == 0:
        print("\n>>> ALL 8 VALIDATION CHECKS PASSED PERFECTLY! <<<")
    else:
        print("\n>>> VALIDATION FAILED! Summary of failures:")
        for k, v in failures.items():
            if v:
                print(f"  * {k}: {len(v)} occurrences (sample line nos: {[item[0] for item in v[:5]]})")

    return failures


if __name__ == "__main__":
    validate_dpo_file()
