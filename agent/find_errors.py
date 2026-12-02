import json, glob
from pathlib import Path
from collections import Counter

secret = {s["session_id"]: s for s in (json.loads(l) for l in open("contrib/secret_test_questions.jsonl", encoding="utf-8"))}
configs = ["M0+A0", "M3+A0", "M0+A2", "M3+A2"]

# Load example CSV failures
ex_rows = []
with open("results/G30_M3+A2_example_s13.csv", encoding="utf-8") as f:
    import csv
    for r in csv.DictReader(f):
        if int(r["correct"]) == 0:
            ex_rows.append(r)
print("Example HF failures:", [(r["session_id"], r["turn"], r["family"]) for r in ex_rows])

# Load test_stratified preds and traces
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

# Inspect all sessions in test_stratified (scored-turn equivalents: last turn of each session)
sess_list = []
seen = set()
for l in open("results/G30_M0+A0_test_stratified_s13.pred.jsonl", encoding="utf-8"):
    sid = json.loads(l)["session_id"]
    if sid not in seen:
        seen.add(sid)
        sess_list.append(sid)

print("\n=== ALL 40 TEST_STRATIFIED SESSIONS (FINAL TURN) ===")
for sid in sess_list:
    s = secret[sid]
    stype = s["type"]
    lt = len(s["turns"])
    q = s["turns"][-1]["user"]
    print(f"\n[{stype}] {sid} T{lt}: {q[:120]}")
    for cfg in configs:
        p = preds_by_cfg[cfg][(sid, lt)]
        cc = trace_by_cfg[cfg][(sid, lt)]["cite_check"]["attributes"]
        print(f"  {cfg:6s}: abs={p['answer']['abstain']} ok={p['answer'].get('parse_ok')} cite={p['answer']['citations']} drop={cc.get('ungrounded')} | {p['answer']['answer'][:90]}")
