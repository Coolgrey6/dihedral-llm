"""Reproducible side-by-side test for the Dihedral-E8 Arena.

Runs a fixed prompt set against the live Hugging Face Space
(https://you-are-ok-enough-dihedral-e8-arena.hf.space), which returns three answers per prompt:
  - base:  untouched Qwen2.5-1.5B-Instruct
  - ctrl:  parameter-matched standard adapter (1,383,452 trainable params)
  - e8:    Dihedral-E8 adapter (1,383,452 trainable params)

Each answer is scored automatically where the expected answer is known, and
all raw outputs are written to a CSV so anyone can audit them.

Usage:
    pip install gradio_client
    python scripts/arena_test_kit.py                 # full run, greedy decoding
    python scripts/arena_test_kit.py --limit 5       # quick smoke test
    python scripts/arena_test_kit.py --self-test     # check scoring logic, no network

Notes:
  - The Space runs on ZeroGPU, so long runs can hit the free quota. Use --sleep to pace calls.
  - Temperature 0 (greedy) is the default so results are repeatable.
  - Math prompts are hand-written here and are NOT from the GSM8K test set used in training.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from dataclasses import dataclass, asdict
from typing import Optional

SPACE_URL = "https://you-are-ok-enough-dihedral-e8-arena.hf.space"
ENDPOINT = "/compare_chat"


@dataclass
class Prompt:
    pid: str
    category: str           # "math" or "general"
    text: str
    expected: Optional[float] = None   # numeric answer (math, or numeric general questions)
    tolerance: float = 0.0             # absolute tolerance for numeric answers
    keywords: Optional[list[str]] = None  # any-of keyword check (general questions)


PROMPTS: list[Prompt] = [
    # ---- Math word problems with known answers ----
    Prompt("m01", "math", "A baker makes 12 trays of 8 muffins and sells 45 of them. How many muffins are left? Give the final number.", 51),
    Prompt("m02", "math", "Sam has 3 boxes with 14 pencils in each box. He gives away 9 pencils. How many pencils does he have now? Give the final number.", 33),
    Prompt("m03", "math", "A train travels 60 miles per hour for 2.5 hours. How many miles does it travel? Give the final number.", 150),
    Prompt("m04", "math", "Priya buys 4 shirts at $12 each and one hat for $7. She pays with a $100 bill. How much change does she get? Give the final number.", 45),
    Prompt("m05", "math", "A rectangle has length 15 and width 6. What is its area? Give the final number.", 90),
    Prompt("m06", "math", "There are 240 students. One quarter of them are absent. How many are present? Give the final number.", 180),
    Prompt("m07", "math", "Tom reads 25 pages a day. How many days will he need to finish a 300-page book? Give the final number.", 12),
    Prompt("m08", "math", "A shop sells apples at 3 for $2. How much do 12 apples cost, in dollars? Give the final number.", 8),
    Prompt("m09", "math", "A car uses 8 liters of fuel per 100 km. How many liters does it use on a 350 km trip? Give the final number.", 28),
    Prompt("m10", "math", "Lily has 50 stickers. She gives one fifth of them to her brother, then receives 12 more. How many stickers does she have now? Give the final number.", 52),
    Prompt("m11", "math", "A class has 30 students, and 18 of them are girls. What percent of the class are boys? Give the final number.", 40),
    Prompt("m12", "math", "Mia saves $15 each week. How much has she saved after 9 weeks, in dollars? Give the final number.", 135),
    Prompt("m13", "math", "A box holds 6 rows of 7 chairs. Five chairs are removed. How many chairs remain? Give the final number.", 37),
    Prompt("m14", "math", "Ben runs 3 km every morning for 14 days. How many kilometers does he run in total? Give the final number.", 42),
    Prompt("m15", "math", "A pizza is cut into 8 slices. Three friends each eat 2 slices. How many slices are left? Give the final number.", 2),
    Prompt("m16", "math", "A book costs $25 and is discounted by 20%. What is the new price in dollars? Give the final number.", 20),
    Prompt("m17", "math", "A water tank fills at 5 liters per minute. How many minutes does it take to fill 185 liters? Give the final number.", 37),
    Prompt("m18", "math", "Ana has twice as many apples as Ben. Ben has 7 apples. How many apples do they have together? Give the final number.", 21),
    Prompt("m19", "math", "A recipe needs 3 eggs for every 4 pancakes. How many eggs are needed for 20 pancakes? Give the final number.", 15),
    Prompt("m20", "math", "What is 17 times 23? Give the final number.", 391),

    # ---- General prompts (checked by keyword or number where possible) ----
    Prompt("g01", "general", "What is the capital of Australia?", keywords=["canberra"]),
    Prompt("g02", "general", "What is the largest planet in the solar system?", keywords=["jupiter"]),
    Prompt("g03", "general", "At sea level, what is the boiling point of water in degrees Celsius? Give the number.", 100, 0.5),
    Prompt("g04", "general", "What is 2 to the power of 10? Give the number.", 1024),
    Prompt("g05", "general", "Translate 'good morning' into Spanish.", keywords=["buenos d"]),
    Prompt("g06", "general", "What is the approximate value of the square root of pi? Give a number to two decimal places.", 1.77, 0.01),
    Prompt("g07", "general", "Which gas do plants absorb from the air for photosynthesis?", keywords=["carbon dioxide", "co2", "co₂"]),
    Prompt("g08", "general", "How many sides does a hexagon have? Give the number.", 6),
    Prompt("g09", "general", "Who wrote the play 'Romeo and Juliet'?", keywords=["shakespeare"]),
    Prompt("g10", "general", "Explain photosynthesis to a 10-year-old in three sentences."),  # unscored, for manual review
]


NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def extract_number(text: str) -> Optional[float]:
    """Return the final number in the text, preferring one after 'answer' or in \\boxed{}."""
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxed:
        nums = NUM_RE.findall(boxed[-1])
        if nums:
            return float(nums[-1].replace(",", ""))
    after = re.findall(r"answer[^0-9\-]{0,40}(-?\d+(?:,\d{3})*(?:\.\d+)?)", text, flags=re.IGNORECASE)
    if after:
        return float(after[-1].replace(",", ""))
    nums = NUM_RE.findall(text)
    if not nums:
        return None
    return float(nums[-1].replace(",", ""))


def score(prompt: Prompt, output: str) -> Optional[bool]:
    """True/False if the prompt has a known answer, None if it is unscored or the call failed."""
    if output is not None and str(output).startswith("ERROR"):
        return None  # a failed call is not a wrong answer
    if prompt.expected is not None:
        value = extract_number(output or "")
        if value is None:
            return False
        return abs(value - prompt.expected) <= prompt.tolerance + 1e-9
    if prompt.keywords:
        lowered = (output or "").lower()
        return any(k in lowered for k in prompt.keywords)
    return None


def call_space(prompt: str, max_tokens: int, temperature: float, timeout_s: int = 600) -> tuple[str, str, str]:
    """Call the Space's Gradio queue API directly (standard library only).

    POST /gradio_api/call/compare_chat -> event_id, then stream the result over SSE.
    """
    import json
    import os
    import urllib.request

    headers = {"Content-Type": "application/json"}
    # Anonymous calls share a very small ZeroGPU quota. Set HF_TOKEN (or log in via huggingface_hub) to use your own account's quota.
    token = os.environ.get("HF_TOKEN")
    if not token:
        token_path = os.path.expanduser("~/.cache/huggingface/token")
        if os.path.exists(token_path):
            with open(token_path, encoding="utf-8") as tf:
                token = tf.read().strip() or None
    if token:
        headers["Authorization"] = f"Bearer {token}"

    body = json.dumps({"data": [prompt, max_tokens, temperature]}).encode("utf-8")
    req = urllib.request.Request(f"{SPACE_URL}/gradio_api/call{ENDPOINT}", data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        event_id = json.load(resp)["event_id"]

    event = None
    get_req = urllib.request.Request(f"{SPACE_URL}/gradio_api/call{ENDPOINT}/{event_id}", headers=headers)
    with urllib.request.urlopen(get_req, timeout=timeout_s) as stream:
        for raw in stream:
            line = raw.decode("utf-8").rstrip("\n")
            if line.startswith("event:"):
                event = line[len("event:"):].strip()
            elif line.startswith("data:"):
                payload = line[len("data:"):].strip()
                if event == "complete":
                    base, ctrl, e8 = json.loads(payload)
                    return base, ctrl, e8
                if event == "error":
                    raise RuntimeError(f"Space returned an error: {payload}")
    raise RuntimeError("Space stream ended without a result")


def load_existing(out_path: str) -> dict[str, dict]:
    """Rows from a previous run, keyed by prompt id. Missing file -> empty dict."""
    import os
    if not os.path.exists(out_path):
        return {}
    with open(out_path, newline="", encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def run_live(limit: Optional[int], max_tokens: int, temperature: float, sleep_s: float, out_path: str,
             retry_errors: bool = False) -> None:
    prompts = PROMPTS[:limit] if limit else PROMPTS
    existing = load_existing(out_path) if retry_errors else {}

    def needs_run(p: Prompt) -> bool:
        if not retry_errors:
            return True
        old = existing.get(p.pid)
        if old is None:
            return True
        return any(str(old[f"{l}_output"]).startswith("ERROR") for l in ("base", "control", "e8"))

    todo = [p for p in prompts if needs_run(p)]
    if retry_errors:
        print(f"Retrying {len(todo)} prompt(s) that failed or are missing; keeping {len(prompts) - len(todo)} finished.")
    new_rows: dict[str, dict] = {}
    for i, p in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {p.pid} ({p.category})", flush=True)
        try:
            base, ctrl, e8 = call_space(p.text, max_tokens, temperature)
        except Exception as exc:  # keep going if one call fails (e.g. quota)
            print(f"  error: {exc}", flush=True)
            base = ctrl = e8 = f"ERROR: {exc}"
        row = {
            "id": p.pid,
            "category": p.category,
            "prompt": p.text,
            "expected": "" if p.expected is None else p.expected,
            "base_output": base,
            "control_output": ctrl,
            "e8_output": e8,
            "base_correct": "",
            "control_correct": "",
            "e8_correct": "",
        }
        for label, out in (("base", base), ("control", ctrl), ("e8", e8)):
            s = score(p, out)
            row[f"{label}_correct"] = "" if s is None else int(s)
        new_rows[p.pid] = row
        time.sleep(sleep_s)

    # Merge: keep previously finished rows, replace reruns, keep prompt order.
    rows = []
    for p in prompts:
        if p.pid in new_rows:
            rows.append(new_rows[p.pid])
        elif p.pid in existing:
            rows.append(existing[p.pid])
    if not rows:
        print("Nothing to write.")
        return

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summarize(rows)
    print(f"\nRaw outputs written to {out_path}")


def summarize(rows: list[dict]) -> None:
    scored = [r for r in rows if r["base_correct"] != ""]
    if not scored:
        print("No scored prompts.")
        return
    n = len(scored)
    print(f"\nScored prompts: {n}")
    for label, name in (("base", "Untouched base"), ("control", "Param-matched control"), ("e8", "Dihedral-E8 adapter")):
        correct = sum(int(r[f"{label}_correct"]) for r in scored)
        print(f"  {name:<24} {correct}/{n} ({100 * correct / n:.1f}%)")
    identical = sum(1 for r in rows if r["control_output"] == r["e8_output"])
    print(f"  Control and E8 outputs identical on {identical}/{len(rows)} prompts "
          f"(identical text means the two adapters behaved the same on that prompt)")


def self_test() -> None:
    """Check scoring logic with fixed strings (no network)."""
    m01 = PROMPTS[0]
    assert score(m01, "12*8=96, 96-45=51. The final answer is 51.") is True
    assert score(m01, "The answer is \\boxed{51}") is True
    assert score(m01, "I think it is 52.") is False
    assert score(m01, "") is False
    g01 = PROMPTS[20]
    assert score(g01, "The capital is Canberra.") is True
    assert score(g01, "The capital is Sydney.") is False
    g06 = next(p for p in PROMPTS if p.pid == "g06")
    assert score(g06, "The square root of pi is about 1.77.") is True
    assert score(g06, "About 2.00.") is False
    g10 = PROMPTS[-1]
    assert score(g10, "Plants use sunlight.") is None
    assert score(m01, "ERROR: Space returned an error: null") is None, "failed calls must not count as wrong"
    assert len({p.pid for p in PROMPTS}) == len(PROMPTS), "duplicate prompt ids"
    print(f"self-test passed ({len(PROMPTS)} prompts loaded)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None, help="only run the first N prompts")
    parser.add_argument("--max-tokens", type=int, default=384, help="long enough that answers are not cut off (Space max is 512)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--sleep", type=float, default=2.0, help="seconds between calls")
    parser.add_argument("--out", default="arena_results.csv")
    parser.add_argument("--retry-errors", action="store_true",
                        help="rerun only prompts that failed or are missing in --out; keep finished rows")
    parser.add_argument("--self-test", action="store_true", help="check scoring logic without network")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    run_live(args.limit, args.max_tokens, args.temperature, args.sleep, args.out, args.retry_errors)


if __name__ == "__main__":
    main()
