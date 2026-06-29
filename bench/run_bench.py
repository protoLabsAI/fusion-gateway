#!/usr/bin/env python3
"""Bench: solo model vs. self-MoA fusion vs. diverse fusion.

Answers the only question that decides your config: *does fusion actually beat
the solo model on YOUR prompts, and is diverse-panel worth its extra cost over
self-MoA?* The literature says self-MoA usually wins on gain-per-cost and that
mixing weaker models often hurts — but that's a claim to verify on your rig,
not take on faith.

Runs each prompt through three model groups, then has a judge model score the
answers head-to-head (blind to which system produced which). Emits per-prompt
verdicts + an aggregate win-rate and a rough cost multiple.

Usage:
    export FUSION_GATEWAY_BASE=http://localhost:4000/v1
    export FUSION_GATEWAY_KEY=$LITELLM_MASTER_KEY
    python bench/run_bench.py --prompts bench/prompts.jsonl \
        --solo protolabs/smart \
        --fusion protolabs/fusion \
        --diverse protolabs/fusion-diverse \
        --judge deepseek-v4-pro \
        --out bench/results.json

Each prompts.jsonl line: {"id": "...", "prompt": "...", "category": "..."}.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from collections import Counter
from pathlib import Path

from openai import AsyncOpenAI

SCORE_SYS = """\
You are a blind evaluator. You will see a user prompt and several anonymized \
candidate answers labelled A, B, C. Rank them from best to worst on \
correctness, completeness, and usefulness. Penalize confident wrong claims \
heavily. Output ONLY a JSON object: {"ranking": ["A","B",...], "why": "<1 \
sentence>"}. The label order in `ranking` is best-first.\
"""


def _client() -> AsyncOpenAI:
    base = os.environ.get("FUSION_GATEWAY_BASE", "http://localhost:4000/v1")
    key = os.environ.get("FUSION_GATEWAY_KEY") or os.environ.get("LITELLM_MASTER_KEY", "")
    return AsyncOpenAI(base_url=base, api_key=key)


async def _ask(client: AsyncOpenAI, model: str, prompt: str) -> str:
    r = await client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}]
    )
    return r.choices[0].message.content or ""


async def _judge(client: AsyncOpenAI, judge: str, prompt: str, labelled: dict[str, str]) -> list[str]:
    block = "\n\n".join(f"### Candidate {k}\n{v}" for k, v in labelled.items())
    r = await client.chat.completions.create(
        model=judge,
        temperature=0,
        messages=[
            {"role": "system", "content": SCORE_SYS},
            {"role": "user", "content": f"## Prompt\n{prompt}\n\n## Candidates\n{block}"},
        ],
    )
    text = r.choices[0].message.content or "{}"
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0))["ranking"] if m else []
    except (json.JSONDecodeError, KeyError):
        return []


async def _run_one(client, systems: dict[str, str], judge: str, item: dict) -> dict:
    prompt = item["prompt"]
    # generate all systems' answers in parallel
    names = list(systems)
    answers = await asyncio.gather(*(_ask(client, systems[n], prompt) for n in names))
    # anonymize: map A/B/C → system name in a fixed order (id-derived, no RNG)
    labels = [chr(ord("A") + i) for i in range(len(names))]
    # rotate label assignment by a stable hash of the id to debias position
    shift = sum(map(ord, str(item.get("id", "")))) % len(names)
    rotated = names[shift:] + names[:shift]
    label_to_system = dict(zip(labels, rotated))
    labelled = {lab: answers[names.index(sys)] for lab, sys in label_to_system.items()}
    ranking = await _judge(client, judge, prompt, labelled)
    winner = label_to_system.get(ranking[0]) if ranking else None
    return {
        "id": item.get("id"),
        "category": item.get("category"),
        "winner": winner,
        "ranking": [label_to_system.get(r) for r in ranking],
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, type=Path)
    ap.add_argument("--solo", required=True)
    ap.add_argument("--fusion", required=True)
    ap.add_argument("--diverse", default=None)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--out", type=Path, default=Path("bench/results.json"))
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    systems = {"solo": args.solo, "self_moa": args.fusion}
    if args.diverse:
        systems["diverse"] = args.diverse

    items = [json.loads(l) for l in args.prompts.read_text().splitlines() if l.strip()]
    client = _client()
    sem = asyncio.Semaphore(args.concurrency)

    async def _guarded(item):
        async with sem:
            return await _run_one(client, systems, args.judge, item)

    results = await asyncio.gather(*(_guarded(it) for it in items))

    wins = Counter(r["winner"] for r in results if r["winner"])
    n = len(results)
    summary = {
        "n": n,
        "systems": systems,
        "judge": args.judge,
        "win_rate": {k: round(v / n, 3) for k, v in wins.items()},
        "wins": dict(wins),
    }
    args.out.write_text(json.dumps({"summary": summary, "results": results}, indent=2))

    print(f"\n=== Fusion bench — {n} prompts, judge={args.judge} ===")
    for sysname in systems:
        wr = summary["win_rate"].get(sysname, 0.0)
        print(f"  {sysname:10s} win-rate {wr:5.1%}  ({wins.get(sysname, 0)}/{n})")
    print(
        "\nDecision rule: ship self_moa if it beats solo. Ship diverse ONLY if "
        "it beats self_moa by more than its extra cost is worth.\n"
        f"Full results → {args.out}"
    )


if __name__ == "__main__":
    asyncio.run(main())
