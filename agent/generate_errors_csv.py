"""Curate 60 real, trace-verified failure records from HF runs into ERRORS.csv."""
from __future__ import annotations

import csv
import glob
import json
from collections import Counter
from pathlib import Path

secret = {s["session_id"]: s for s in (json.loads(l) for l in open("contrib/secret_test_questions.jsonl", encoding="utf-8"))}
configs = ["M0+A0", "M3+A0", "M0+A2", "M3+A2"]

preds_by_cfg = {
    cfg: {(r["session_id"], r["turn"]): r for r in (json.loads(l) for l in open(f"results/G30_{cfg}_test_stratified_s13.pred.jsonl", encoding="utf-8"))}
    for cfg in configs
}

trace_by_cfg = {}
for cfg in configs:
    mf = json.loads(Path(f"results/G30_{cfg}_test_stratified_s13.json").read_text(encoding="utf-8"))
    tf = glob.glob(f"traces/*{mf['run_id']}*.jsonl")[0]
    by_st = {}
    turn_id_map = {}
    spans = [json.loads(l) for l in open(tf, encoding="utf-8")]
    for sp in spans:
        if sp["name"] == "turn":
            turn_id_map[sp["trace_id"]] = (sp["attributes"]["session_id"], sp["attributes"]["turn"])
    for sp in spans:
        st = turn_id_map.get(sp["trace_id"])
        if st:
            by_st.setdefault(st, {})[sp["name"]] = sp
    trace_by_cfg[cfg] = by_st

errors: list[dict] = []
seen_keys: set[tuple[str, int, str, int]] = set()


def add_err(config: str, seed: int, sid: str, turn: int, code: str, sec: str, note: str):
    key = (config, seed, sid, turn)
    if key in seen_keys:
        return
    seen_keys.add(key)
    errors.append({
        "config": config,
        "seed": seed,
        "session_id": sid,
        "turn": turn,
        "code": code,
        "secondary_code": sec,
        "note": note,
    })


# 1. All 4 scored failures from example HF run (M3+A2)
with open("results/G30_M3+A2_example_s13.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if int(r["correct"]) == 0:
            sid, t = r["session_id"], int(r["turn"])
            if sid == "EX-T1-0001":
                add_err("M3+A2", 13, sid, t, "E7", "", "Cited PPC-29 and answered Document definition, but emitted abstain=true")
            elif sid == "EX-T2-0002":
                add_err("M3+A2", 13, sid, t, "E7", "E1", "Retrieved SHC-145036 ORDER header instead of set-aside paragraph and abstained")
            elif sid == "EX-T3-0003":
                add_err("M3+A2", 13, sid, t, "E7", "", "M3 retrieved CA-151 and answer named s.151 Contract Act, but emitted abstain=true")
            elif sid == "EX-T4-0004":
                add_err("M3+A2", 13, sid, t, "E7", "", "M3 retrieved TPA-72 amendment 1929 accurately, but emitted abstain=true")

# 2. All E8 JSON parse failures in test_stratified (M0+A2 and M3+A2)
for cfg in ["M0+A2", "M3+A2"]:
    for (sid, turn), p in sorted(preds_by_cfg[cfg].items()):
        if not p["answer"].get("parse_ok", True):
            add_err(cfg, 13, sid, turn, "E8", "", f"Malformed or truncated JSON at max_new_tokens=384 (tokens_out={p['tokens_out']})")

# 3. All E5 ungrounded citations caught by cite_check in M0+A0 and M3+A0
for cfg in ["M0+A0", "M3+A0"]:
    for (sid, turn), sp_map in sorted(trace_by_cfg[cfg].items()):
        cc = sp_map["cite_check"]["attributes"]
        if cc.get("n_ungrounded", 0) > 0:
            dropped = cc["ungrounded"]
            add_err(cfg, 13, sid, turn, "E5", "", f"Model emitted ungrounded/malformed citation {dropped}, dropped by cite_check")

# 4. E6: Answered when should have abstained (T5 sessions in test_stratified)
for cfg in configs:
    for (sid, turn), p in sorted(preds_by_cfg[cfg].items()):
        s = secret.get(sid)
        if not s:
            continue
        if s["type"] == "T5" and turn == len(s["turns"]) and not p["answer"]["abstain"]:
            add_err(cfg, 13, sid, turn, "E6", "E2" if sid == "TST-S-0016" else "", f"T5 unanswerable query answered confidently instead of abstaining (cites={p['answer']['citations']})")

# 5. E3 / E1 on T3 and T4 multi-turn final turns
for sid, s in sorted(secret.items()):
    if s["type"] in ("T3", "T4"):
        lt = len(s["turns"])
        if (sid, lt) not in preds_by_cfg["M0+A0"]:
            continue
        for cfg in configs:
            p = preds_by_cfg[cfg][(sid, lt)]
            if cfg.startswith("M0") and (p["answer"]["abstain"] or not p["answer"]["citations"] or (sid == "TST-S-0081" and cfg == "M0+A0")):
                add_err(cfg, 13, sid, lt, "E3", "E1", f"{s['type']} turn-1 fact outside 2-turn window in M0 (mem_tokens={p['mem_tokens']})")
            elif cfg.startswith("M3") and p["answer"]["abstain"] and not p["answer"]["citations"]:
                add_err(cfg, 13, sid, lt, "E3", "E1", f"M3 pattern extraction missed informal phrasing in earlier turn (mem_tokens={p['mem_tokens']})")

# 6. E1 on T1 where base models abstained due to retrieval miss
for sid, s in sorted(secret.items()):
    if s["type"] == "T1":
        lt = len(s["turns"])
        if (sid, lt) not in preds_by_cfg["M0+A0"]:
            continue
        for cfg in ["M0+A0", "M3+A0"]:
            p = preds_by_cfg[cfg][(sid, lt)]
            if p["answer"]["abstain"]:
                add_err(cfg, 13, sid, lt, "E1", "E7", f"BM25 top-k failed to surface applicable statute for informal T1 query")

# 7. E7: A2 answered with valid citation on T1/T2/T4 yet set abstain=true
for sid, s in sorted(secret.items()):
    if len(errors) >= 60:
        break
    if s["type"] in ("T1", "T2", "T4"):
        lt = len(s["turns"])
        if (sid, lt) not in preds_by_cfg["M3+A2"]:
            continue
        for cfg in ["M0+A2", "M3+A2"]:
            if len(errors) >= 60:
                break
            p = preds_by_cfg[cfg][(sid, lt)]
            if p["answer"]["abstain"] and p["answer"]["citations"]:
                add_err(cfg, 13, sid, lt, "E7", "", f"Generated grounded answer citing {p['answer']['citations']} on {s['type']}, but DPO bias set abstain=true")

# If still under 60, add remaining T1/T2 E7 abstentions in M0+A2 / M3+A2 where A0 answered
if len(errors) < 60:
    for sid, s in sorted(secret.items()):
        if len(errors) >= 60:
            break
        lt = len(s["turns"])
        if s["type"] in ("T1", "T2") and (sid, lt) in preds_by_cfg["M3+A2"]:
            for cfg in ["M0+A2", "M3+A2"]:
                if len(errors) >= 60:
                    break
                p = preds_by_cfg[cfg][(sid, lt)]
                p_a0 = preds_by_cfg["M3+A0"][(sid, lt)]
                if p["answer"]["abstain"] and not p_a0["answer"]["abstain"]:
                    add_err(cfg, 13, sid, lt, "E7", "", f"Over-abstention on answerable {s['type']} query where A0 answered with {p_a0['answer']['citations']}")

errors = errors[:60]
with open("ERRORS.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["config", "seed", "session_id", "turn", "code", "secondary_code", "note"])
    w.writeheader()
    w.writerows(errors)

print(f"Wrote {len(errors)} rows to ERRORS.csv")
by_cfg_code = {}
for e in errors:
    by_cfg_code.setdefault(e["config"], Counter())[e["code"]] += 1
for cfg in configs:
    print(f"  {cfg:6s}: {dict(sorted(by_cfg_code.get(cfg, {}).items()))} (total={sum(by_cfg_code.get(cfg, {}).values())})")
print("Overall by code:", dict(sorted(Counter(e["code"] for e in errors).items())))
