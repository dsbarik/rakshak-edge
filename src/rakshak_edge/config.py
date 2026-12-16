from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
CONFIG_DIR = ROOT_DIR / "configs"
CONFIG_PATH = CONFIG_DIR / "base.yaml"
GOLDEN_DIR = ROOT_DIR / "data" / "golden"


def load_config() -> dict:
    with open(CONFIG_PATH, "r") as file:
        return yaml.safe_load(file)


settings = load_config()

# Config keys are read only here, so renaming one breaks in one place.
MAX_RETRIES: int = settings["nodes"]["max_retries"]
PARSE_NODE: dict = settings["nodes"]["parse_node"]
VERIFY_NODE: dict = settings["nodes"]["verify_node"]
NODE_MODELS = {"parse_node": PARSE_NODE["model"], "verify_node": VERIFY_NODE["model"]}
