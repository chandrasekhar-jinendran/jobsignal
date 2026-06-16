"""Environment-driven settings. No key needed — stub mode covers local dev."""

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str | None = field(
        default_factory=lambda: os.environ.get("ANTHROPIC_API_KEY") or None
    )
    gemini_api_key: str | None = field(
        default_factory=lambda: (
            os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or None
        )
    )
    # Empty → each provider's sensible default (see make_llm).
    model: str = field(
        default_factory=lambda: os.environ.get("JOBSIGNAL_MODEL", "")
    )
    # "gemini", "claude", "stub", or "" (auto: gemini key → claude key → stub).
    provider_override: str = field(
        default_factory=lambda: os.environ.get("JOBSIGNAL_PROVIDER", "").lower()
    )
    # "chroma", "simple", or "" (auto: chroma if importable, else simple)
    store_backend: str = field(
        default_factory=lambda: os.environ.get("JOBSIGNAL_STORE", "")
    )
    data_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("JOBSIGNAL_DATA_DIR", "data")
        ).resolve()
    )
    max_answer_tokens: int = field(
        default_factory=lambda: int(os.environ.get("JOBSIGNAL_MAX_TOKENS", "4096"))
    )
    top_k: int = field(default_factory=lambda: int(os.environ.get("JOBSIGNAL_TOP_K", "6")))

    @property
    def provider(self) -> str:
        """Resolve which answer backend to use."""
        if self.provider_override:
            return self.provider_override
        if self.gemini_api_key:
            return "gemini"
        if self.anthropic_api_key:
            return "claude"
        return "stub"

    @property
    def live_mode(self) -> bool:
        return self.provider in ("gemini", "claude")


def get_settings() -> Settings:
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    return s
