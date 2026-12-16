"""
Compare the full pipeline output (parse → verify → retry → prioritize)
against golden reference labels.

Uses subset matching: pipeline's predictions should be a subset of the golden's
(golden is the more capable model, so pipeline's correct predictions should
appear in the golden's output). This separates precision from recall.

Processes samples concurrently via asyncio.Semaphore for speed.
"""

import asyncio
import json
import logging
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from rakshak_edge.config import GOLDEN_DIR, NODE_MODELS
from rakshak_edge.pipeline import run_pipeline
from rakshak_edge.utils.logger import setup_logger

setup_logger()
logger = logging.getLogger(__name__)

_CONCURRENCY = 4
_SHOWN_DIFFS = 8  # console only; the JSON report keeps every disagreement

# Report key -> field holding that category in pipeline output and golden reference.
CATEGORIES = {"hazard": "hazards", "resource": "resources"}


def pct(part: int, whole: int) -> float:
    return round(100 * part / whole, 1) if whole else 0


@dataclass
class CategoryStats:
    """Match counts, per-type tallies and disagreements for one category."""

    exact: int = 0
    subset: int = 0
    tp: Counter[str] = field(default_factory=Counter)
    fp: Counter[str] = field(default_factory=Counter)
    fn: Counter[str] = field(default_factory=Counter)
    diffs: list[dict] = field(default_factory=list)

    def score(self, got: set[str], want: set[str], text: str, retries: int) -> str:
        """Tally one message. Returns ✓ (exact), ~ (subset of golden) or ✗."""
        self.tp.update(got & want)
        self.fp.update(got - want)
        self.fn.update(want - got)
        if got == want:
            self.exact += 1
        if got <= want:
            self.subset += 1
            return "✓" if got == want else "~"
        self.diffs.append(
            {
                "text": text[:80],
                "pipeline": sorted(got),
                "ref": sorted(want),
                "retries": retries,
            }
        )
        return "✗"

    def per_type(self) -> dict[str, dict]:
        rows = {}
        for t in sorted({*self.tp, *self.fp, *self.fn}):
            tp, fp, fn = self.tp[t], self.fp[t], self.fn[t]
            rows[t] = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": pct(tp, tp + fp),
                "recall": pct(tp, tp + fn),
            }
        return rows


def match_counts(counts: dict[str, int], total: int) -> dict:
    """Counts plus percentages, e.g. {"intent": 52, "intent_pct": 98.1, ...}."""
    block = {}
    for key, n in counts.items():
        block[key] = n
        block[f"{key}_pct"] = pct(n, total)
    return block


def print_diffs(label: str, diffs: list[dict]) -> None:
    if not diffs:
        return
    print(f"\n--- {label} disagreements ({len(diffs)}) ---")
    for d in diffs[:_SHOWN_DIFFS]:
        print(
            f"  pipeline={d['pipeline']} ref={d['ref']} (retries={d['retries']}) | {d['text']}"
        )
    if len(diffs) > _SHOWN_DIFFS:
        print(f"  ... and {len(diffs) - _SHOWN_DIFFS} more")


async def compare(golden_path: Path):
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    samples = golden["samples"]
    total = len(samples)

    logger.info("Comparing %s samples from %s", total, golden_path.name)
    logger.info(
        "Pipeline models: %s | Golden model: %s (concurrency=%s)",
        NODE_MODELS,
        golden["model"],
        _CONCURRENCY,
    )

    sem = asyncio.Semaphore(_CONCURRENCY)

    async def run_one(text: str) -> dict | None:
        """Final pipeline state, or None if the pipeline raised."""
        async with sem:
            try:
                return await run_pipeline(text)
            except Exception as e:
                logger.warning("Pipeline failed for message: %s — %s", text[:60], e)
                return None

    states = await asyncio.gather(*(run_one(s["input_text"]) for s in samples))

    # --- Aggregate ---
    errors = exhausted = intent_hits = 0
    intent_diffs = []
    retry_counts = []
    stats = {key: CategoryStats() for key in CATEGORIES}

    for idx, (sample, state) in enumerate(zip(samples, states), 1):
        text = sample["input_text"]
        ref = sample["reference"]
        if state is None:
            errors += 1
            print(f"[{idx}/{total}] ERR | {text[:60]}")
            continue

        retries = state["retry_count"]
        retry_counts.append(retries)
        # Errors left after the last verify mean the retries ran out.
        exhausted += bool(state.get("verification_errors"))
        pipe = state["output"].model_dump(mode="json", by_alias=True)  # ref's shape

        intent_ok = pipe["intent"] == ref["intent"]
        intent_hits += intent_ok
        if not intent_ok:
            intent_diffs.append(
                {
                    "text": text[:80],
                    "pipeline": pipe["intent"],
                    "ref": ref["intent"],
                    "retries": retries,
                }
            )

        marks = ["✓i" if intent_ok else "✗i"]
        for key, category in CATEGORIES.items():
            got = {item["type"] for item in pipe[category]}
            want = {item["type"] for item in ref.get(category, [])}
            marks.append(stats[key].score(got, want, text, retries) + key[0])
        print(f"[{idx}/{total}] {' '.join(marks)} retries={retries} | {text[:60]}")

    avg_retries = sum(retry_counts) / len(retry_counts) if retry_counts else 0
    with_retries = sum(1 for n in retry_counts if n > 0)
    # Intent is a single label, so its subset match is its exact match.
    exact = {"intent": intent_hits} | {k: s.exact for k, s in stats.items()}
    subset = {"intent": intent_hits} | {k: s.subset for k, s in stats.items()}

    print(f"\n=== RESULTS ({total} messages) ===")
    print("              Exact          Subset")
    for key in exact:
        exact_n, subset_n = exact[key], subset[key]
        print(
            f"{key.capitalize() + ':':12s} {exact_n:>2}/{total} ({pct(exact_n, total):5.1f}%)"
            f"  {subset_n:>2}/{total} ({pct(subset_n, total):5.1f}%)"
        )
    print(
        f"Avg retries: {avg_retries:.1f} | With retries: {with_retries}"
        f" | Exhausted: {exhausted} | Errors: {errors}"
    )

    for key, s in stats.items():
        if rows := s.per_type():
            print(f"\n--- {key.capitalize()} per-category ---")
            print(
                f"  {'Type':25s} {'TP':>3} {'FP':>3} {'FN':>3} {'Prec':>5} {'Rec':>5}"
            )
            for t, r in rows.items():
                print(
                    f"  {t:25s} {r['tp']:>3} {r['fp']:>3} {r['fn']:>3}"
                    f" {r['precision']:>4.0f}% {r['recall']:>4.0f}%"
                )

    print_diffs("Intent", intent_diffs)
    for key, s in stats.items():
        print_diffs(key.capitalize(), s.diffs)

    report = {
        "pipeline_models": NODE_MODELS,
        "golden_model": golden.get("model", "unknown"),
        "total": total,
        "errors": errors,
        "exact_match": match_counts(exact, total),
        "subset_match": match_counts(subset, total),
        **{f"{k}_category": s.per_type() for k, s in stats.items()},
        "avg_retries": round(avg_retries, 2),
        "messages_with_retries": with_retries,
        "retries_exhausted": exhausted,
        "intent_disagreements": intent_diffs,
        **{f"{k}_disagreements": s.diffs for k, s in stats.items()},
    }

    output_path = golden_path.with_suffix(".comparison.json")
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nFull report: {output_path}")


if __name__ == "__main__":
    path = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else GOLDEN_DIR / "golden_synthetic.json"
    )
    asyncio.run(compare(path))
