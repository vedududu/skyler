"""LLM Router — abstracts local vs. cloud model calls behind one interface
(SPEC.md section 2/3). The Orchestrator asks for a backend by provider name
and otherwise doesn't care which one it's talking to.
"""
from __future__ import annotations

from app.config import get_settings
from app.llm.base import LLMBackend, Usage
from app.llm.cloud import AnthropicBackend, OpenAIBackend
from app.llm.local import LocalLLMBackend

PROVIDER_LOCAL = "local"
PROVIDER_CLAUDE = "claude"
PROVIDER_GPT = "gpt"


class LLMRouter:
    def __init__(self) -> None:
        self._backends: dict[str, LLMBackend] = {
            PROVIDER_LOCAL: LocalLLMBackend(),
            PROVIDER_CLAUDE: AnthropicBackend(),
            PROVIDER_GPT: OpenAIBackend(),
        }

    def backend_for(self, provider: str) -> LLMBackend:
        try:
            return self._backends[provider]
        except KeyError:
            raise ValueError(f"Unknown LLM provider: {provider}") from None

    def estimate_cost_usd(self, provider: str, estimated_prompt_tokens: int, estimated_completion_tokens: int = 300) -> float:
        """Rough pre-call estimate shown in the approval prompt (SPEC.md 3.2 step 3)."""
        return self._cost(provider, Usage(estimated_prompt_tokens, estimated_completion_tokens))

    def actual_cost_usd(self, provider: str, usage: Usage) -> float:
        """Exact usage-based cost, recorded against the budget tracker after the call."""
        return self._cost(provider, usage)

    def _cost(self, provider: str, usage: Usage) -> float:
        settings = get_settings()
        prices = {
            PROVIDER_CLAUDE: settings.anthropic_price_per_1k,
            PROVIDER_GPT: settings.openai_price_per_1k,
        }.get(provider)
        if prices is None:
            return 0.0  # local inference has no per-token $ cost
        prompt_price, completion_price = prices
        return (usage.prompt_tokens / 1000) * prompt_price + (usage.completion_tokens / 1000) * completion_price
