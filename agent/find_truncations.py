import json
from harness.common import read_jsonl, Corpus

sft = read_jsonl("data_sft_fixed.jsonl")
corpus = Corpus()

trunc_list = []
for idx, r in enumerate(sft):
    if r.get("type") == "T1":
        ans_obj = json.loads(r["messages"][-1]["content"])
        cites = ans_obj.get("citations")
        if cites and corpus.exists(cites[0]):
            ans = ans_obj["answer"].strip()
            # Check endings
            ends_bad = False
            if not (ans.endswith(".") or ans.endswith('"') or ans.endswith("'") or ans.endswith("]") or ans.endswith(")")):
                ends_bad = True
            for bad_token in ["to the Court", "[(2)", "[the [Federal", ": Provided", "CHAPTER IX OF", "PART X RULES", "PART XI", " [Illustration] [*] A", " Explanation 1.__ A", " Illustrations (a) A", " [Amendment notes: The"]:
                if ans.endswith(bad_token):
                    ends_bad = True
                    break
            if ends_bad:
                trunc_list.append((idx + 1, r["session_id"], cites[0], ans[-60:]))

print(f"Total confirmed truncated T1 records: {len(trunc_list)}")
for item in trunc_list:
    print(item)
