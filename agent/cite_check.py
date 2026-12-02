"""Runtime citation monitor (Step 4, item 2).

The agent calls check() in the cite_check node, after generation and before memory_write.
`allowed_ids` holds every document id the bot saw this turn (retrieved + memory).

Policy ("drop"):
  - A citation is grounded iff (1) it exists in `corpus` AND (2) either the exact ID
    is in `allowed_ids` or its version-free base ID (before '@') is in `allowed_base`.
  - Any ungrounded citation is dropped from `answer.citations` while keeping all valid
    citations intact and leaving `answer.answer` / `answer.abstain` unchanged so we never
    cause unnecessary abstentions.
  - All flags are written to the `cite_check` trace span.
"""
from __future__ import annotations

from dataclasses import replace


def check(answer, allowed_ids: set[str], corpus) -> tuple[object, dict]:
    allowed_base = {a.split("@")[0] for a in allowed_ids}
    ungrounded: list[str] = []
    kept: list[str] = []
    seen_kept: set[str] = set()

    for c in answer.citations:
        base_c = c.split("@")[0]
        in_corpus = corpus.exists(c) if corpus is not None else True
        in_allowed = (c in allowed_ids) or (base_c in allowed_base)
        if in_corpus and in_allowed:
            if c not in seen_kept:
                seen_kept.add(c)
                kept.append(c)
        else:
            ungrounded.append(c)

    if ungrounded:
        updated_answer = replace(answer, citations=kept)
        action = "dropped"
    else:
        updated_answer = answer
        action = "none"

    flags = {
        "ungrounded": ungrounded,
        "n_ungrounded": len(ungrounded),
        "kept": kept,
        "policy": "drop",
        "action": action,
    }
    return updated_answer, flags
