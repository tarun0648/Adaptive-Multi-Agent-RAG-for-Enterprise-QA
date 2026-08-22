"""Token counting, using the retriever's own tokenizer.

Chunk sizes are measured in tokens rather than characters, and specifically in
the tokens of the **embedding model that will encode the chunk**. That is the
only measure that means anything: bge-small truncates at 512 tokens, so a chunk
budgeted in characters is a chunk that sometimes gets silently cut off, losing
exactly the tail of the passage a citation might point at.

Using a different tokenizer (tiktoken, say) would be measuring in the wrong
units. The count would look precise and be wrong by 10-30% depending on the text,
in the direction of overflowing the model.
"""

from __future__ import annotations

from functools import lru_cache

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from argus.errors import ConfigurationError


@lru_cache(maxsize=4)
def load_tokenizer(model_name: str) -> PreTrainedTokenizerBase:
    """Load and cache the tokenizer for an embedding model.

    Cached because construction reads and compiles a vocabulary file, which is
    slow enough to matter when chunking thousands of blocks.

    Raises:
        ConfigurationError: if the tokenizer cannot be loaded.
    """
    try:
        return AutoTokenizer.from_pretrained(model_name)
    except Exception as exc:  # transformers raises many unrelated types
        raise ConfigurationError(
            f"Could not load the tokenizer for embedding model {model_name!r}: {exc}",
            details={"model": model_name},
        ) from exc


class TokenCounter:
    """Counts tokens the way the embedding model will."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._tokenizer = load_tokenizer(model_name)

    def count(self, text: str) -> int:
        """Number of tokens ``text`` occupies, excluding special tokens.

        Special tokens are excluded because the caller is budgeting *content*;
        the two [CLS]/[SEP] tokens the model adds are accounted for once in the
        chunk size, not per measurement.
        """
        if not text:
            return 0
        return len(self._tokenizer.encode(text, add_special_tokens=False))

    def truncate(self, text: str, max_tokens: int) -> str:
        """Cut ``text`` to at most ``max_tokens`` tokens.

        A last resort, used only when a single sentence exceeds an entire chunk
        budget. Splitting mid-sentence is bad for retrieval, so the chunker
        exhausts every structural boundary before reaching for this.
        """
        token_ids = self._tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) <= max_tokens:
            return text
        decoded = self._tokenizer.decode(token_ids[:max_tokens], skip_special_tokens=True)
        return str(decoded)
