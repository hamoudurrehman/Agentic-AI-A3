import json, glob
from pathlib import Path
from collections import Counter

# Map session_id -> session dict from secret_test_questions.jsonl
secret = {s["session_id"]: s for s in (json.loads(l) for l in open("contrib/secret_test_questions.jsonl", encoding="utf-8"))}

configs = ["M0+A0", "M3+A0", "M0+A2", "M3+A2"]
preds_by_cfg = {
    cfg: {(r["session_id"], r["turn"]): r for r in (json.loads(l) for l in open(f"results/G30_{cfg}_test_stratified_s13.pred.jsonl", encoding="utf-8"))}
    for cfg in configs
}

# Check session types in test_stratified
sess_list = []
seen = set()
for l in open("results/G30_M0+A0_test_stratified_s13.pred.jsonl", encoding="utf-8"):
    sid = json.loads(l)["session_id"]
    if sid not in seen:
        seen.add(sid)
        sess_list.append(sid)

print("Session types in test_stratified:", Counter(secret[s]["type"] for s in sess_list if s in secret))

# Find trace spans per config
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

# Print detailed diagnostics for multi-turn (T3/T4) and cite_check / parse_ok failures
print("\n=== SAMPLE T3/T4 MULTI-TURN COMPARISON (M0+A0 vs M3+A0 vs M0+A2 vs M3+A2) ===")
for sid in sess_list:
    stype = secret.get(sid, {}).get("type", "?")
    if stype in ("T3", "T4"):
        last_turn = len(secret[sid]["turns"])
        q = secret[sid]["turns"][-1]["user"]
        print(f"\n[{stype}] {sid} (turn {last_turn}): {q}")
        for cfg in configs:
            p = preds_by_cfg[cfg][(sid, last_turn)]
            sp_cc = trace_by_cfg[cfg][(sid, last_turn)]["cite_check"]["attributes"]
            sp_mr = trace_by_cfg[cfg][(sid, last_turn)]["memory_read"]["attributes"]
            print(f"  {cfg:6s} | abstain={p['answer']['abstain']} | parse_ok={p['answer'].get('parse_ok')} | cites={p['answer']['citations']} | dropped={sp_cc.get('ungrounded')} | mem_tok={p['mem_tokens']} | ans={p['answer']['answer'][:110]}")
