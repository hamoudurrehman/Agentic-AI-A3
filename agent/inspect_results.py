import json, glob
from pathlib import Path
from collections import Counter

print("=== TEST_STRATIFIED HF RUNS (40 sessions, 71 turns each) ===")
for cfg in ["M0+A0", "M3+A0", "M0+A2", "M3+A2"]:
    mf = json.loads(Path(f"results/G30_{cfg}_test_stratified_s13.json").read_text(encoding="utf-8"))
    preds = [json.loads(l) for l in open(f"results/G30_{cfg}_test_stratified_s13.pred.jsonl", encoding="utf-8")]
    tok_tot = [p["tokens_in"] + p["tokens_out"] for p in preds]
    lats = sorted(p["latency_ms"] for p in preds)
    abst = sum(1 for p in preds if p["answer"]["abstain"])
    with_cites = sum(1 for p in preds if p["answer"]["citations"])
    parse_ok = sum(1 for p in preds if p["answer"].get("parse_ok", True))
    mem_toks = [p["mem_tokens"] for p in preds]
    
    # find matching complete trace
    tfiles = sorted(glob.glob(f"traces/G30_{cfg}_test_stratified_s13_*.jsonl"))
    complete_t = None
    for tf in tfiles:
        if mf["run_id"] in tf:
            complete_t = tf
            break
    dropped_turns = 0
    dropped_cites = 0
    if complete_t:
        for l in open(complete_t, encoding="utf-8"):
            sp = json.loads(l)
            if sp["name"] == "cite_check" and sp["attributes"].get("n_ungrounded", 0) > 0:
                dropped_turns += 1
                dropped_cites += sp["attributes"]["n_ungrounded"]

    print(
        f"{cfg:6s} | wall={mf['wall_clock_s']:6.1f}s | tok/turn={sum(tok_tot)/len(tok_tot):6.1f} "
        f"(in={sum(p['tokens_in'] for p in preds)/len(preds):6.1f}, out={sum(p['tokens_out'] for p in preds)/len(preds):5.1f}) "
        f"| mem_tok={sum(mem_toks)/len(mem_toks):5.1f} "
        f"| p50={lats[len(lats)//2]:6d}ms p95={lats[int(0.95*len(lats))]:6d}ms "
        f"| abstain={abst}/{len(preds)} | cites={with_cites}/{len(preds)} | parse_ok={parse_ok}/{len(preds)} "
        f"| cite_dropped={dropped_cites} ({dropped_turns} turns)"
    )

print("\n=== TEST_STRATIFIED SESSION TYPES ===")
sample_preds = [json.loads(l) for l in open("results/G30_M0+A0_test_stratified_s13.pred.jsonl", encoding="utf-8")]
sess_ids = []
seen = set()
for p in sample_preds:
    if p["session_id"] not in seen:
        seen.add(p["session_id"])
        sess_ids.append(p["session_id"])
type_counts = Counter(s.split("-")[1] if "-" in s else "?" for s in sess_ids)
print("Unique sessions:", len(sess_ids), "By prefix:", dict(sorted(type_counts.items())))
