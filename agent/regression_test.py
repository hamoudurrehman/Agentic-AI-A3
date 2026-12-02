
import argparse
import hashlib
import json
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEV_FILE = ROOT / "harness" / "data" / "dev.jsonl"
SAMPLE_FILE = ROOT / "contrib" / "regression_30.jsonl"
BASELINE_FILE = ROOT / "results" / "regression_baseline.json"

FAMILIES = ["T1", "T2", "T3", "T4", "T5"]
SEED = 13
MEMORY = "M3"
ADAPTER = "A2"
GROUP = "G30"
THRESHOLD = 2.0


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def create_sample():
    sessions = load_jsonl(DEV_FILE)

    grouped = defaultdict(list)
    for session in sessions:
        grouped[session["type"]].append(session)

    rng = random.Random(SEED)
    selected = []

    for family in FAMILIES:
        candidates = grouped[family].copy()

        if len(candidates) < 6:
            raise RuntimeError(
                f"Only {len(candidates)} sessions available for {family}"
            )

        rng.shuffle(candidates)
        selected.extend(candidates[:6])

    # Keep the sample order deterministic.
    rng.shuffle(selected)

    with SAMPLE_FILE.open("w", encoding="utf-8") as f:
        for session in selected:
            f.write(json.dumps(session, ensure_ascii=False) + "\n")

    digest = hashlib.sha256(SAMPLE_FILE.read_bytes()).hexdigest()

    print("Regression sample created.")
    print("Sessions:", len(selected))
    print("Families:", {family: 6 for family in FAMILIES})
    print("Sample SHA256:", digest)

    return digest


def run_evaluation():
    if not SAMPLE_FILE.exists():
        raise FileNotFoundError("Regression sample is missing.")

    adapter_path = ROOT / "adapters" / "a2"
    if not adapter_path.exists():
        raise FileNotFoundError(
            f"A2 adapter not found: {adapter_path}\n"
            "Run this script in the Kaggle repository environment."
        )

    cmd = [
        sys.executable,
        "-m", "harness.evaluate",
        "--group", GROUP,
        "--memory", MEMORY,
        "--adapter", ADAPTER,
        "--adapter-path", str(adapter_path),
        "--split", "regression",
        "--questions", str(SAMPLE_FILE),
        "--seed", str(SEED),
        "--backend", "hf",
    ]

    print("\nRunning real Hugging Face evaluation:")
    print(" ".join(cmd), flush=True)

    subprocess.run(cmd, cwd=ROOT, check=True)

    result_file = (
        ROOT / "results" /
        f"{GROUP}_{MEMORY}+{ADAPTER}_regression_s{SEED}.json"
    )

    if not result_file.exists():
        raise FileNotFoundError(
            f"Evaluation result not found: {result_file}"
        )

    manifest = json.loads(result_file.read_text(encoding="utf-8"))

    if manifest.get("backend") == "mock":
        raise RuntimeError("Mock backend detected. Baseline rejected.")

    summary = manifest.get("summary", {})
    if "score" not in summary:
        raise RuntimeError(
            "No score found. Check whether the practice questions "
            "were scored correctly."
        )

    return manifest, float(summary["score"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reset-baseline",
        action="store_true",
        help="Replace the saved baseline with the current evaluation."
    )
    args = parser.parse_args()

    if not DEV_FILE.exists():
        raise FileNotFoundError(DEV_FILE)

    sample_hash = create_sample()

    manifest, current_score = run_evaluation()

    current = {
        "config": "M3+A2",
        "seed": SEED,
        "backend": manifest["backend"],
        "score": current_score,
        "sample_sha256": sample_hash,
        "run_id": manifest["run_id"],
    }

    if args.reset_baseline or not BASELINE_FILE.exists():
        BASELINE_FILE.write_text(
            json.dumps(current, indent=2),
            encoding="utf-8"
        )
        print("\nBASELINE SAVED")
        print(f"Baseline score: {current_score:.2f}")
        print("Run the script again after a code change to compare.")
        return

    baseline = json.loads(
        BASELINE_FILE.read_text(encoding="utf-8")
    )

    if baseline["sample_sha256"] != sample_hash:
        raise RuntimeError(
            "Sample mismatch. Cannot compare against this baseline."
        )

    if baseline["config"] != "M3+A2" or baseline["seed"] != SEED:
        raise RuntimeError("Baseline configuration mismatch.")

    old_score = float(baseline["score"])
    difference = current_score - old_score

    print("\n===== REGRESSION COMPARISON =====")
    print(f"Baseline score: {old_score:.2f}")
    print(f"Current score:  {current_score:.2f}")
    print(f"Difference:     {difference:+.2f}")

    if difference < -THRESHOLD:
        print("\nWARNING: SCORE DROPPED BY MORE THAN 2 POINTS.")
        print("Investigate the latest code changes.")
    else:
        print("\nPASS: No regression greater than 2 points detected.")


if __name__ == "__main__":
    main()
