from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Settings:
    raw: dict[str, Any]

    @property
    def paths(self) -> dict[str, Any]:
        return self.raw.get("paths", {})

    @property
    def ingestion(self) -> dict[str, Any]:
        return self.raw.get("ingestion", {})

    @property
    def chunking(self) -> dict[str, Any]:
        return self.raw.get("chunking", {})

    @property
    def embedding(self) -> dict[str, Any]:
        return self.raw.get("embedding", {})

    @property
    def retrieval(self) -> dict[str, Any]:
        return self.raw.get("retrieval", {})

    @property
    def generation(self) -> dict[str, Any]:
        return self.raw.get("generation", {})


def load_settings(path: str | Path = "config/settings.yaml") -> Settings:
    settings_path = Path(path)
    with settings_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return Settings(raw=data)
