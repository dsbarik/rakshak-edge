"""
Annotate synthetic disaster SMS messages using a cloud LLM.

Loads synthetic_messages_*.json, sends each through the cloud annotation
pipeline (same prompt as the triage pipeline), and saves the result as a
golden dataset for comparison.

Processes samples concurrently via asyncio.Semaphore for speed.

Usage:
    uv run python scripts/annotate_synthetic.py [--limit N] [--model claude-opus-5-5] [--concurrency 4]
"""

import asyncio
import json
import logging
import time
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from langchain_anthropic import ChatAnthropic

from rakshak_edge.prompts import TRIAGE_SYSTEM_PROMPT
from rakshak_edge.schema import ParsedMessage
from rakshak_edge.utils.logger import setup_logger

setup_logger()
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
GOLDEN_DIR = ROOT_DIR / "data" / "golden"

DEFAULT_CONCURRENCY = 4

# ── Prompt template (same system prompt as the triage pipeline) ─────

ANNOTATION_CHAIN = ChatPromptTemplate.from_messages(
    [
        ("system", TRIAGE_SYSTEM_PROMPT),
        ("user", "Message: {message}"),
    ]
)


# ── File services ────────────────────────────────────────────────────


def find_latest_synthetic(directory: Path = GOLDEN_DIR) -> Path:
    """Find the latest synthetic_messages_*.json in the golden dir."""
    candidates = sorted(directory.glob("synthetic_messages_*.json"))
    if not candidates:
        raise FileNotFoundError(
            "No synthetic_messages_*.json found in golden/. Run generate_synthetic.py first."
        )
    return candidates[-1]


def load_samples(path: Path) -> list[dict]:
    """Load synthetic message samples from a JSON file."""
    with open(path) as f:
        data = json.load(f)
    return data["samples"]


# ── Annotation functions ─────────────────────────────────────────────


async def annotate_one(
    llm: ChatAnthropic, message: str, sem: asyncio.Semaphore
) -> dict:
    """Annotate a single message. Returns the structured annotation dict."""
    async with sem:
        chain = ANNOTATION_CHAIN | llm.with_structured_output(
            ParsedMessage, method="json_schema"
        )
        response: ParsedMessage = await chain.ainvoke({"message": message})
    return response.model_dump(mode="json", by_alias=True)


async def annotate_batch(
    llm: ChatAnthropic,
    samples: list[dict],
    concurrency: int = DEFAULT_CONCURRENCY,
) -> tuple[list[dict], list[dict]]:
    """Annotate a batch of messages concurrently. Returns (results, errors)."""
    sem = asyncio.Semaphore(concurrency)
    gathered: list[tuple[int, dict | None]] = [None] * len(samples)
    errors: list[dict] = []
    start = time.time()

    async def annotate_one_with_index(sample: dict, idx: int) -> None:
        text = sample["input_text"]
        hints = sample.get("reference_hints", {})
        try:
            logger.info("[%d/%d] %s", idx, len(samples), text[:80])
            annotation = await annotate_one(llm, text, sem)
            gathered[idx - 1] = (
                idx,
                {
                    "input_text": text,
                    "reference": annotation,
                    "reference_hints": hints,
                },
            )
        except Exception as e:
            logger.error("[%d/%d] Failed: %s", idx, len(samples), e)
            gathered[idx - 1] = None
            errors.append({"index": idx - 1, "message": text, "error": str(e)})

    tasks = [annotate_one_with_index(s, i) for i, s in enumerate(samples, 1)]
    await asyncio.gather(*tasks)

    # Reconstruct in input order
    results = [entry for entry in gathered if entry is not None]
    results.sort(key=lambda x: x[0])
    results = [r for _, r in results]

    elapsed = time.time() - start
    logger.info(
        "Finished: %d annotated, %d errors in %.1fs", len(results), len(errors), elapsed
    )
    return results, errors


# ── Golden dataset formatting & IO ───────────────────────────────────


def to_golden_json(
    results: list[dict], errors: list[dict], model: str = "claude-opus-5-5"
) -> dict:
    """Convert annotation results into golden dataset format (pure)."""
    return {
        "model": model,
        "split": "synthetic_validation",
        "count": len(results),
        "errors": len(errors),
        "source": "Synthetic messages from scripts/generate_synthetic.py",
        "samples": results,
    }


def save_golden(data: dict, directory: Path = GOLDEN_DIR) -> Path:
    """Write golden dataset JSON to disk. Returns the path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"golden_synthetic_{data['count']}.json"
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info("Saved %d annotated samples to %s", data["count"], path)
    return path


# ── LLM factory (delegates to project's shared get_llm) ─────────────


def create_llm(model: str) -> ChatAnthropic:
    """Create a ChatAnthropic instance via the project's shared get_llm().

    Server-side refusal fallback: if the model declines a message, the API
    re-runs it on a fallback model instead of failing the annotation.
    """
    from rakshak_edge.llm import get_llm

    return get_llm(
        model=model,
        betas=["server-side-fallback-2026-07-01"],
        model_kwargs={"fallbacks": "default"},
    )


# ── Entry point ─────────────────────────────────────────────────────


async def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Annotate synthetic messages concurrently"
    )
    parser.add_argument(
        "--limit", type=int, help="Number of messages to annotate (default: all)"
    )
    parser.add_argument(
        "--model",
        default="claude-opus-5-5",
        help="Claude model (default: claude-opus-5-5)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help="Concurrent API calls (default: 4)",
    )
    args = parser.parse_args()

    llm = create_llm(args.model)
    synthetic_path = find_latest_synthetic()
    samples = load_samples(synthetic_path)

    if args.limit:
        samples = samples[: args.limit]

    print(f"Starting annotation of {len(samples)} messages with {args.model}...")
    print(
        f"Concurrency: {args.concurrency} — this will be ~{args.concurrency}x faster than sequential."
    )

    results, errors = await annotate_batch(llm, samples, concurrency=args.concurrency)
    golden = to_golden_json(results, errors, model=args.model)
    path = save_golden(golden)
    print(f"Done: {len(results)} annotated, {len(errors)} errors → {path}")


if __name__ == "__main__":
    asyncio.run(main())
