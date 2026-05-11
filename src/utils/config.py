from pathlib import Path
from typing import Any, Dict
import yaml


def load_config(path: str = 'configs/project.yaml') -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]
