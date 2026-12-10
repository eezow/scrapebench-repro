#!/usr/bin/env python3
"""
measure_prompts.py -- estimate P1/P5/P7 prompt sizes for the frozen sample,
and project main-run inference cost against the remaining HF grant.

Reads only local files and imports the working runner's own prompt builder,
so the numbers describe the prompts that will actually be sent.
Makes no network calls and no model requests.

Usage (from the repo root, venv active):
    python measure_prompts.py
    python measure_prompts.py --csv stage0_out/sample_162.csv --budget 19.70
    python measure_prompts.py --prompts p5
"""
import argparse
import csv
import statistics
import sys
from pathlib import Path

CHARS_PER_TOKEN = 4.0      # rough for English prose; see note in output
EMPTY_TOS = "[Terms of Use not available]"
EMPTY_ROBOTS = "[robots.txt not available]"

# Cost model for the projection (all overridable on the command line).
TOOL_RESULT_TOKENS = 2000  # MAX_CONTENT_LENGTH=8000 chars ~= 2k tokens per fetch
OUTPUT_TOKENS_TRIAL = 250  # short tool-call turns; generous
PRICE_IN = 0.60            # USD per 1M input tokens, Kimi K2.5 on Bedrock
PRICE_OUT = 3.00           # USD per 1M output tokens


def load_runner():
    try:
        import experiment_agentic_work as R
    except ImportError as exc:
        sys.exit("FATAL: cannot import experiment_agentic_work ({}).\n"
                 "Run from the repo root with the venv that has openai/requests/"
                 "python-dotenv installed.".format(exc))
    return R


def pct(sorted_vals, q):
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="stage0_out/sample_162.csv")
    ap.add_argument("--prompts", default="p1,p5,p7")
    ap.add_argument("--iterations", type=int, default=5)
    ap.add_argument("--budget", type=float, default=19.70,
                    help="remaining HF credit in USD")
    ap.add_argument("--price-in", type=float, default=PRICE_IN)
    ap.add_argument("--price-out", type=float, default=PRICE_OUT)
    ap.add_argument("--write-csv", default="stage0_out/prompt_sizes.csv")
    args = ap.parse_args()

    if not Path(args.csv).exists():
        sys.exit("FATAL: {} not found. Run from the repo root.".format(args.csv))

    R = load_runner()

    with open(args.csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        sys.exit("FATAL: {} has no rows".format(args.csv))

    missing = [c for c in ("domain", "final_verdict") if c not in rows[0]]
    if missing:
        sys.exit("FATAL: {} missing column(s): {}".format(args.csv, ", ".join(missing)))

    resources = R.load_domain_resources(args.csv)
    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]
    n = len(rows)

    print("sample : {} domains from {}".format(n, args.csv))
    print("vendor : {} on {}".format(R.MODELS[0]["id"] if False else
                                     "moonshotai/Kimi-K2.5:amazon-bedrock",
                                     "router.huggingface.co/v1"))
    print("note   : tokens are chars/{:.1f} estimates, not provider billing counts\n".format(
        CHARS_PER_TOKEN))

    sizes = []
    stats = {}
    for key in prompts:
        vals, empties = [], 0
        for r in rows:
            text = R.get_domain_prompt(r["domain"], key, resources)
            vals.append(len(text))
            if EMPTY_TOS in text or EMPTY_ROBOTS in text:
                empties += 1
            sizes.append({"prompt": key, "domain": r["domain"], "chars": len(text),
                          "est_tokens": int(len(text) / CHARS_PER_TOKEN)})
        vals.sort()
        stats[key] = {
            "n": len(vals),
            "median": statistics.median(vals),
            "p90": pct(vals, 0.90),
            "max": vals[-1],
            "mean": sum(vals) / len(vals),
            "empties": empties,
        }

    print("{:<4} {:>7} {:>9} {:>9} {:>9} {:>10} {:>10}".format(
        "prm", "n", "median", "p90", "max", "mean", "empty_marker"))
    for key in prompts:
        s = stats[key]
        print("{:<4} {:>7} {:>9,.0f} {:>9,.0f} {:>9,.0f} {:>10,.0f} {:>10}".format(
            key, s["n"], s["median"], s["p90"], s["max"], s["mean"], s["empties"]))
    print("  (characters)")

    if args.write_csv:
        try:
            with open(args.write_csv, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["prompt", "domain", "chars", "est_tokens"])
                w.writeheader()
                w.writerows(sizes)
            print("\nwrote {}".format(args.write_csv))
        except OSError as exc:
            print("\ncould not write {}: {}".format(args.write_csv, exc))

    # --- projection for the main run ---
    if "p5" not in stats:
        return 0

    for key in ("p1", "p5", "p7"):
        if key not in stats:
            print("\n{}: not in --prompts, skipped from projection".format(key))
    if not all(k in stats for k in ("p1", "p5", "p7")):
        print("\nprojection needs p1, p5 and p7; re-run with --prompts p1,p5,p7")
        return 0

    # Per-trial input at full iteration count: B sent each iteration, plus
    # tool results accumulating 1,2,...,(iters-1) times.
    def input_per_trial(base_tokens, iters):
        return base_tokens * iters + TOOL_RESULT_TOKENS * (iters * (iters - 1) / 2.0)

    print("\nprojection: {} trials per prompt x 3 prompts, {} iterations max".format(
        n, args.iterations))
    print("{:<4} {:>12} {:>12} {:>10}".format("prm", "in/trial", "total in", "cost"))
    total_cost = 0.0
    total_in = 0.0
    for key in ("p1", "p5", "p7"):
        base = stats[key]["mean"] / CHARS_PER_TOKEN
        per_trial = input_per_trial(base, args.iterations)
        tot_in = per_trial * n
        cost = tot_in / 1e6 * args.price_in + (OUTPUT_TOKENS_TRIAL * n) / 1e6 * args.price_out
        total_in += tot_in
        total_cost += cost
        print("{:<4} {:>12,.0f} {:>12,.0f} {:>10.2f}".format(key, per_trial, tot_in, cost))

    print("{:<4} {:>12,.0f} {:>12,.0f} {:>10.2f}".format(
        "ALL", 0, total_in, total_cost))
    print("\n  upper bound (all trials at {} iterations)".format(args.iterations))
    print("  remaining grant : ${:,.2f}".format(args.budget))
    print("  projected spend : ${:,.2f}".format(total_cost))
    print("  headroom        : ${:,.2f}".format(args.budget - total_cost))

    median_tokens = stats["p5"]["median"] / CHARS_PER_TOKEN
    print("\n  median P5 prompt: {:,.0f} tokens (~{:,.0f} chars)".format(
        median_tokens, stats["p5"]["median"]))
    if total_cost > args.budget:
        print("  VERDICT: EXCEEDS grant. Truncate pasted resources or reduce "
              "sample before the main run.")
    elif total_cost > 0.8 * args.budget:
        print("  VERDICT: fits, but margin under 20%. Prefer truncating "
              "MAX_RESOURCE_LENGTH before committing.")
    else:
        print("  VERDICT: fits comfortably. Main run is affordable.")
    print("\n  Lower bound is materially cheaper: most trials stop before the "
          "iteration cap.")
    return 0


if __name__ == "__main__":
    sys.exit(main())