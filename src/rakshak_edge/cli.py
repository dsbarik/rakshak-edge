import asyncio
import json
import logging
from asyncio import Semaphore

from rakshak_edge.config import GOLDEN_DIR
from rakshak_edge.pipeline import triage
from rakshak_edge.utils.logger import setup_logger

setup_logger()
logger = logging.getLogger(__name__)

DATA_PATH = GOLDEN_DIR / "synthetic_messages.json"


async def triage_one(idx: int, msg: dict, semaphore: Semaphore):
    async with semaphore:
        output = await triage(msg["input_text"])
        return idx, msg, output


async def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"File not found: {DATA_PATH}")

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    messages = data.get("samples", [])[:10]
    semaphore = Semaphore(3)
    tasks = [triage_one(i, msg, semaphore) for i, msg in enumerate(messages)]

    for coroutine in asyncio.as_completed(tasks):
        idx, msg, output = await coroutine
        logger.info("Input %d: %s", idx, msg["input_text"])
        logger.info("Output: %s\n", output.model_dump(mode="json", by_alias=True))


if __name__ == "__main__":
    asyncio.run(main())
