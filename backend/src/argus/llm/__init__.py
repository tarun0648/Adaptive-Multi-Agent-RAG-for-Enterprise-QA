"""Language model provider abstraction.

Phase 1 defines the contract and a fake implementation. The real NVIDIA NIM
provider lands in Phase 4.
"""

from argus.llm.base import CompletionResult, LLMMessage, LLMProvider, TokenUsage
from argus.llm.fake import FakeLLMExhaustedError, FakeLLMProvider, RecordedCall

__all__ = [
    "CompletionResult",
    "FakeLLMExhaustedError",
    "FakeLLMProvider",
    "LLMMessage",
    "LLMProvider",
    "RecordedCall",
    "TokenUsage",
]
