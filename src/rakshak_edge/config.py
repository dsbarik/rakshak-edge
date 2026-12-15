from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
CONFIG_DIR = ROOT_DIR / "configs"
CONFIG_PATH = CONFIG_DIR / "base.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH, "r") as file:
        return yaml.safe_load(file)


settings = load_config()
