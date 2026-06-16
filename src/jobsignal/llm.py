"""Answer generation: Claude when ANTHROPIC_API_KEY is set, else a
deterministic stub (same pattern as the drowsiness-music-assistant project —
the pipeline is fully exercisable before wiring credentials)."""

from __future__ import annotations

import re
from collections import Counter

from .store import Hit

SYSTEM_PROMPT = (
    "You are JobSignal, an analyst for job postings. Answer the user's "
    "question using ONLY the provided posting excerpts. Quote or name the "
    "posting titles you draw from. If the excerpts don't contain the answer, "
    "say so plainly. Be concise and concrete: name tools, skills, and "
    "requirements exactly as the postings phrase them."
)

_STOPWORDS = frozenset(
    """a an and are as at be by for from has have in is it of on or that the
    this to we with will you your our their they i must should can across
    work team years experience strong who what when where role job
    requirements responsibilities including ability knowledge""".split()
)


def _context_block(hits: list[Hit]) -> str:
    parts = []
    for h in hits:
        head = h.metadata.get("title", "untitled")
        if h.metadata.get("company"):
            head += f" — {h.metadata['company']}"
        parts.append(f"<excerpt posting=\"{head}\">\n{h.text}\n</excerpt>")
    return "\n\n".join(parts)


class ClaudeClient:
    def __init__(self, api_key: str, model: str, max_tokens: int):
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model
        self._max_tokens = max_tokens
        self.mode = "claude"

    def answer(self, question: str, hits: list[Hit]) -> str:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Job posting excerpts:\n\n{_context_block(hits)}\n\n"
                        f"Question: {question}"
                    ),
                }
            ],
        )
        if response.stop_reason == "refusal":
            return "The model declined to answer this question."
        return "\n".join(b.text for b in response.content if b.type == "text")


class GeminiClient:
    def __init__(self, api_key: str, model: str, max_tokens: int):
        from google import genai

        self._genai = genai
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._max_tokens = max_tokens
        self.mode = "gemini"

    def answer(self, question: str, hits: list[Hit]) -> str:
        from google.genai import types

        response = self._client.models.generate_content(
            model=self._model,
            contents=(
                f"Job posting excerpts:\n\n{_context_block(hits)}\n\n"
                f"Question: {question}"
            ),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                max_output_tokens=self._max_tokens,
            ),
        )
        return response.text or "The model returned an empty answer."


class StubClient:
    """No API calls. Summarises the retrieved chunks deterministically:
    which postings matched and which skill-like terms recur across them."""

    mode = "stub"

    def answer(self, question: str, hits: list[Hit]) -> str:
        if not hits:
            return (
                "No relevant excerpts found. Add some job postings first, "
                "then ask again."
            )
        titles = sorted({h.metadata.get("title", "untitled") for h in hits})
        words = Counter(
            w
            for h in hits
            for w in (t.strip(".") for t in re.findall(r"[a-zA-Z+#.]{3,}", h.text.lower()))
            if len(w) >= 3 and w not in _STOPWORDS
        )
        top_terms = ", ".join(w for w, _ in words.most_common(10))
        return (
            "[stub mode — set ANTHROPIC_API_KEY for real answers]\n\n"
            f"Question: {question}\n\n"
            f"Matched {len(hits)} excerpt(s) from: {'; '.join(titles)}.\n"
            f"Recurring terms across the matched excerpts: {top_terms}."
        )


_DEFAULT_MODELS = {"gemini": "gemini-2.5-flash", "claude": "claude-opus-4-8"}


def make_llm(settings):
    """Pick the answer backend from resolved settings.provider."""
    provider = settings.provider
    model = settings.model or _DEFAULT_MODELS.get(provider, "")
    if provider == "gemini":
        return GeminiClient(settings.gemini_api_key, model, settings.max_answer_tokens)
    if provider == "claude":
        return ClaudeClient(settings.anthropic_api_key, model, settings.max_answer_tokens)
    return StubClient()
