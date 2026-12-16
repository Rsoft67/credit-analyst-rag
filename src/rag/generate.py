"""Answer generation with mandatory citations and an explicit "not found" path.

Rules enforced in code, not only in the prompt:
* if retrieval returns nothing, or the best reranker score is below a threshold,
  the system refuses without calling the LLM (saves cost, avoids made-up answers);
* the LLM must cite passages as [1], [2]...; citations pointing to passages that do
  not exist are removed, and an answer with no valid citation is turned into a refusal.

Providers are called over plain HTTP (httpx) so the project has no SDK lock-in.
`none` returns the top passages verbatim: useful as a demo without any API key.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field

import httpx

from .config import Settings
from .ingest import Chunk

NOT_FOUND = "NOT_FOUND"
REFUSAL_TEXT = "Je ne trouve pas cette information dans les documents disponibles."

SYSTEM_PROMPT = f"""Tu es un assistant pour analystes crédit. Tu réponds UNIQUEMENT à partir des extraits fournis.
Règles :
- Chaque phrase factuelle se termine par la ou les sources entre crochets, par ex. [2] ou [1][3].
- Recopie les chiffres exactement comme dans l'extrait, avec leur unité et leur période (ex. "2 341 M€ au 31/12/2024").
- Si les extraits ne permettent pas de répondre, réponds exactement : {NOT_FOUND}
- N'utilise aucune connaissance extérieure.
- Ne fais pas de calcul que l'extrait ne donne pas, sauf s'il est demandé : montre-le alors.
- Réponds en français, de façon concise (5 phrases maximum)."""


@dataclass
class Answer:
    text: str
    refused: bool
    citations: list[int]                 # indices into the passages list (0-based)
    usage: dict = field(default_factory=dict)
    latency_ms: int = 0
    reason: str = ""


def format_passages(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{i + 1}] ({c.header()})\n{c.text}" for i, c in enumerate(chunks))


def _check_citations(text: str, n: int) -> tuple[str, list[int]]:
    cited: list[int] = []

    def repl(m: re.Match) -> str:
        k = int(m.group(1))
        if 1 <= k <= n:
            if k - 1 not in cited:
                cited.append(k - 1)
            return m.group(0)
        return ""                      # drop invented references

    return re.sub(r"\[(\d{1,2})\]", repl, text).strip(), cited


class Generator:
    def __init__(self, settings: Settings):
        self.s = settings
        self.provider = settings.llm_provider.lower()
        self.client = httpx.Client(timeout=60)

    def answer(self, question: str, chunks: list[Chunk], best_rerank: float | None) -> Answer:
        t0 = time.time()
        if not chunks:
            return Answer(REFUSAL_TEXT, True, [], reason="no_passage")
        if best_rerank is not None and best_rerank < self.s.min_rerank_score:
            return Answer(REFUSAL_TEXT, True, [], reason="low_relevance")

        if self.provider == "none":
            text = "Passages les plus pertinents :\n" + "\n".join(
                f"- {c.header()} [{i + 1}]" for i, c in enumerate(chunks[:3]))
            return Answer(text, False, list(range(min(3, len(chunks)))), latency_ms=int((time.time() - t0) * 1000),
                          reason="extractive")

        user = f"Extraits :\n\n{format_passages(chunks)}\n\nQuestion : {question}"
        raw, usage = self._call(SYSTEM_PROMPT, user)
        latency = int((time.time() - t0) * 1000)
        if NOT_FOUND in raw:
            return Answer(REFUSAL_TEXT, True, [], usage, latency, reason="llm_not_found")
        text, cited = _check_citations(raw, len(chunks))
        if not cited:
            return Answer(REFUSAL_TEXT, True, [], usage, latency, reason="no_valid_citation")
        return Answer(text, False, cited, usage, latency)

    # ------------------------------------------------------------- providers
    def _call(self, system: str, user: str) -> tuple[str, dict]:
        p, model = self.provider, self.s.llm_model
        if p == "anthropic":
            r = self.client.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
                json={"model": model, "max_tokens": 600, "temperature": 0, "system": system,
                      "messages": [{"role": "user", "content": user}]})
            r.raise_for_status()
            d = r.json()
            text = "".join(b.get("text", "") for b in d["content"])
            u = d.get("usage", {})
            return text, self._usage(u.get("input_tokens", 0), u.get("output_tokens", 0))
        if p == "openai":
            r = self.client.post(
                os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1") + "/chat/completions",
                headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
                json={"model": model, "temperature": 0, "max_tokens": 600,
                      "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            r.raise_for_status()
            d = r.json()
            u = d.get("usage", {})
            return d["choices"][0]["message"]["content"], self._usage(u.get("prompt_tokens", 0),
                                                                      u.get("completion_tokens", 0))
        if p == "ollama":
            r = self.client.post(f"{self.s.ollama_url}/api/chat", json={
                "model": model, "stream": False, "options": {"temperature": 0},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            r.raise_for_status()
            d = r.json()
            return d["message"]["content"], self._usage(d.get("prompt_eval_count", 0), d.get("eval_count", 0))
        raise ValueError(f"Unknown LLM_PROVIDER: {p}")

    def _usage(self, tin: int, tout: int) -> dict:
        cost = tin / 1e6 * self.s.llm_price_in_per_mtok + tout / 1e6 * self.s.llm_price_out_per_mtok
        return {"input_tokens": tin, "output_tokens": tout, "cost_usd": round(cost, 6)}
