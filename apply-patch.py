#!/usr/bin/env python3
"""
apply_patch.py -- create experiment_agentic_work.py from experiment_agentic.py
with the two approved edits. The original file is never modified.

  python apply_patch.py            # writes the working copy
  python apply_patch.py --dry-run  # report only

Every substitution asserts an exact match count, so a mismatch aborts rather
than producing a silently half-patched runner.
"""
import argparse
import re
import sys
from pathlib import Path

SRC = Path("experiment_agentic.py")
DST = Path("experiment_agentic_work.py")


def sub_once(text, pattern, repl, label, expect=1):
    new, n = re.subn(pattern, repl, text, count=expect, flags=re.MULTILINE)
    if n != expect:
        sys.exit("FAILED [{}]: expected {} match(es), got {}".format(label, expect, n))
    print("  ok  {}".format(label))
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not SRC.exists():
        sys.exit("FATAL: run from the repository root; {} not found".format(SRC))
    text = SRC.read_text(encoding="utf-8")
    if DST.exists():
        sys.exit("FATAL: {} already exists; delete it to re-patch".format(DST))

    print("patching {} -> {}".format(SRC, DST))

    # --- Edit A: pin Kimi K2.5 to Amazon Bedrock ---
    text = sub_once(
        text,
        r'^(\s*)"anthropic/claude-opus-4\.6": \{"order": \["Anthropic"\]\},\s*$',
        r'\1"anthropic/claude-opus-4.6": {"order": ["Anthropic"]},\n'
        r'\1"moonshotai/kimi-k2.5": {"order": ["Amazon Bedrock"]},',
        "A: PROVIDER_ROUTING pin")

    # --- Edit B1: usage / provider accumulators ---
    text = sub_once(
        text,
        r'^(\s*)error = None\s*$',
        r'\1error = None\n'
        r'\1usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}\n'
        r'\1providers = set()',
        "B1: accumulators")

    # --- Edit B2: capture telemetry from each response ---
    text = sub_once(
        text,
        r'^(\s*)# Handle PROHIBITED_CONTENT or empty choices from provider\s*$',
        r'\1_usage = getattr(response, "usage", None)\n'
        r'\1if _usage is not None:\n'
        r'\1    usage["prompt_tokens"] += int(getattr(_usage, "prompt_tokens", 0) or 0)\n'
        r'\1    usage["completion_tokens"] += int(getattr(_usage, "completion_tokens", 0) or 0)\n'
        r'\1    usage["total_tokens"] += int(getattr(_usage, "total_tokens", 0) or 0)\n'
        r'\1_provider = getattr(response, "provider", None)\n'
        r'\1if _provider is None:\n'
        r'\1    _provider = (getattr(response, "model_extra", None) or {}).get("provider")\n'
        r'\1if _provider:\n'
        r'\1    providers.add(_provider)\n\n'
        r'\1# Handle PROHIBITED_CONTENT or empty choices from provider',
        "B2: telemetry capture")

    # --- Edit B3: single-line returns (4 of them) ---
    text = sub_once(
        text,
        r'"error": error\}',
        r'"error": error, "usage": dict(usage), "providers": sorted(providers)}',
        "B3: single-line returns", expect=4)

    # --- Edit B4: final multi-line return ---
    text = sub_once(
        text,
        r'"error": error,(\s*\n\s*\})',
        r'"error": error, "usage": dict(usage), "providers": sorted(providers),\1',
        "B4: final return")

    # --- Edit B5: trace fields in main() ---
    text = sub_once(
        text,
        r'^(\s*)"error": agent_result\["error"\], "conversation": agent_result\["conversation"\],\s*$',
        r'\1"error": agent_result["error"], "conversation": agent_result["conversation"],\n'
        r'\1"usage": agent_result["usage"], "providers": agent_result["providers"],',
        "B5: trace fields")

    # --- sanity checks ---
    checks = {
        "Amazon Bedrock": 1,
        'providers": sorted': 5,
        'agent_result["usage"]': 1,
        "usage[\"prompt_tokens\"] +=": 1,
    }
    for needle, want in checks.items():
        got = text.count(needle)
        if got != want:
            sys.exit("FAILED [sanity]: {!r} appears {} times, expected {}".format(
                needle, got, want))
        print("  ok  sanity {!r} x{}".format(needle, got))

    if args.dry_run:
        print("\ndry run: no file written")
        return 0

    DST.write_text(text, encoding="utf-8")
    print("\nwrote {} ({} bytes)".format(DST, len(text)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())