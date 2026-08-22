"""Structure-aware recursive chunking.

The rule the whole module serves: **never split mid-sentence when a structural
boundary would do**. A chunk that ends halfway through "employees are entitled
to" is worse than useless -- it embeds badly, and if it is ever cited a reader
sees a truncated claim.

So the splitter descends through boundaries in order of how much meaning they
carry, and only uses the next one when the previous cannot fit the budget:

    section (heading)  ->  block (paragraph / list item)  ->  sentence  ->  token

The last level is a genuine failure mode, not a design choice: a single sentence
longer than an entire chunk budget can only be cut arbitrarily. It is counted and
surfaced as a warning so a pathological document is visible rather than silent.

Two chunk levels are produced. **Children** are ``chunk_size_tokens`` and are what
gets embedded and searched. **Parents** are larger groupings of the same text,
stored but never embedded, so retrieval can find a precise passage and then widen
to its context. Parent text is exactly the concatenation of its children's source
text, which is what makes the no-data-loss property checkable.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from argus.config import RetrievalSettings
from argus.ingestion.parsers.base import BlockKind, ParsedBlock
from argus.ingestion.tokenizer import TokenCounter

# Sentence boundaries. Deliberately simple: a terminator followed by whitespace
# and a capital or digit, with the common abbreviations excluded so "e.g." and
# "Dr. Patel" do not become boundaries. A full NLP sentence splitter would be
# more accurate and would add a model dependency to the ingest path for a gain
# that mostly does not change which chunk a sentence lands in.
_ABBREVIATIONS = (
    "e.g.",
    "i.e.",
    "etc.",
    "vs.",
    "approx.",
    "cf.",
    "no.",
    "fig.",
    "dr.",
    "mr.",
    "mrs.",
    "ms.",
    "prof.",
    "inc.",
    "ltd.",
    "co.",
    "jr.",
    "sr.",
)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])[\s\n]+(?=[A-Z0-9\"'(\[])")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, keeping abbreviations intact."""
    if not text.strip():
        return []
    pieces = _SENTENCE_BOUNDARY.split(text)
    sentences: list[str] = []
    for piece in pieces:
        candidate = piece.strip()
        if not candidate:
            continue
        # Re-join when the previous fragment ended in a known abbreviation, which
        # the regex cannot see because it only looks one character back.
        if sentences and sentences[-1].lower().endswith(_ABBREVIATIONS):
            sentences[-1] = f"{sentences[-1]} {candidate}"
        else:
            sentences.append(candidate)
    return sentences


class Chunk(BaseModel):
    """One unit of text, ready to be stored and (if a child) embedded."""

    ordinal: int
    text: str
    token_count: int
    page_number: int | None = None
    heading: str | None = None
    is_parent: bool = False
    # Index into the same chunk list. Resolved to a database id by the pipeline
    # once the rows exist.
    parent_ordinal: int | None = None

    @property
    def embedding_text(self) -> str:
        """What actually gets encoded.

        A chunk reading "Twenty-five days per calendar year" matches almost
        nothing on its own; the same text under "Annual Leave Entitlement"
        matches the question a person would actually ask. So the section heading
        is prepended before embedding.

        The first chunk of a section already contains the heading, because the
        heading block is part of the source text and dropping it would break the
        no-data-loss property. Only later chunks in the same section -- which
        have drifted away from their title -- need it added.
        """
        if self.heading and not self.text.startswith(self.heading):
            return f"{self.heading}\n\n{self.text}"
        return self.text


class ChunkingResult(BaseModel):
    """Chunks plus what went wrong producing them."""

    chunks: list[Chunk] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    # Number of times a single sentence had to be cut mid-sentence. Non-zero
    # means the document has pathological structure worth looking at.
    hard_splits: int = 0

    @property
    def children(self) -> list[Chunk]:
        """The chunks that get embedded and searched."""
        return [chunk for chunk in self.chunks if not chunk.is_parent]

    @property
    def parents(self) -> list[Chunk]:
        """The larger context chunks, stored but not embedded."""
        return [chunk for chunk in self.chunks if chunk.is_parent]


class _Accumulator:
    """Builds one chunk's worth of sentences under a token budget."""

    def __init__(self, counter: TokenCounter, budget: int) -> None:
        self.counter = counter
        self.budget = budget
        self.sentences: list[str] = []
        self.tokens = 0

    def fits(self, sentence: str, cost: int) -> bool:
        """Whether ``sentence`` still fits in the budget."""
        return self.tokens + cost <= self.budget or not self.sentences

    def add(self, sentence: str, cost: int) -> None:
        """Append a sentence and its token cost."""
        self.sentences.append(sentence)
        self.tokens += cost

    def take_overlap(self, overlap_tokens: int) -> tuple[list[str], int]:
        """Trailing sentences worth roughly ``overlap_tokens``, for the next chunk.

        Overlap is carried as whole sentences rather than a token slice, so the
        repeated region is readable on both sides of the boundary.
        """
        if overlap_tokens <= 0:
            return [], 0
        carried: list[str] = []
        total = 0
        for sentence in reversed(self.sentences):
            cost = self.counter.count(sentence)
            if total + cost > overlap_tokens and carried:
                break
            carried.insert(0, sentence)
            total += cost
        # Never carry the entire chunk forward: that would loop forever on a
        # chunk made of one long sentence.
        if len(carried) == len(self.sentences):
            carried = carried[1:]
            total = sum(self.counter.count(s) for s in carried)
        return carried, total


def chunk_blocks(
    blocks: list[ParsedBlock],
    *,
    settings: RetrievalSettings,
    counter: TokenCounter,
) -> ChunkingResult:
    """Turn parsed blocks into parent and child chunks."""
    result = ChunkingResult()
    if not blocks:
        return result

    for section in _sections(blocks):
        _chunk_section(section, settings=settings, counter=counter, result=result)
    return result


def _sections(blocks: list[ParsedBlock]) -> list[list[ParsedBlock]]:
    """Group blocks into sections, each starting at a heading.

    A heading stays with the text it introduces. Splitting between a heading and
    its first paragraph produces a chunk that is just a title -- semantically
    empty and a permanent near-miss in every search.
    """
    sections: list[list[ParsedBlock]] = []
    current: list[ParsedBlock] = []
    for block in blocks:
        if block.kind is BlockKind.HEADING and current:
            sections.append(current)
            current = [block]
        else:
            current.append(block)
    if current:
        sections.append(current)
    return sections


def _chunk_section(
    section: list[ParsedBlock],
    *,
    settings: RetrievalSettings,
    counter: TokenCounter,
    result: ChunkingResult,
) -> None:
    """Chunk one section, emitting a parent and its children."""
    heading = next((b.heading for b in section if b.heading), None)
    parent_ordinal = len(result.chunks)
    parent_placeholder = Chunk(
        ordinal=parent_ordinal,
        text="",
        token_count=0,
        heading=heading,
        page_number=section[0].page_number,
        is_parent=True,
    )
    result.chunks.append(parent_placeholder)

    # A section whose only content is its own heading has nothing to say. Emitting
    # it produces a chunk that is semantically empty and a permanent near-miss in
    # every search, so the section is dropped instead.
    if all(block.kind is BlockKind.HEADING for block in section):
        result.chunks.remove(parent_placeholder)
        _renumber(result)
        return

    accumulator = _Accumulator(counter, settings.chunk_size_tokens)
    page_of_chunk: int | None = section[0].page_number
    child_texts: list[str] = []

    def emit() -> None:
        if not accumulator.sentences:
            return
        text = " ".join(accumulator.sentences).strip()
        if not text:
            return
        result.chunks.append(
            Chunk(
                ordinal=len(result.chunks),
                text=text,
                token_count=counter.count(text),
                page_number=page_of_chunk,
                heading=heading,
                parent_ordinal=parent_ordinal,
            )
        )
        child_texts.append(text)

    for block in section:
        # A chunk is attributed to the page where it starts, which is what a
        # citation should point a reader at.
        if accumulator.sentences == [] and block.page_number is not None:
            page_of_chunk = block.page_number

        for sentence in _sentences_for(block, settings, counter, result):
            cost = counter.count(sentence)
            if accumulator.fits(sentence, cost):
                accumulator.add(sentence, cost)
                continue

            emit()
            carried, carried_tokens = accumulator.take_overlap(settings.chunk_overlap_tokens)
            accumulator = _Accumulator(counter, settings.chunk_size_tokens)
            for carried_sentence in carried:
                accumulator.add(carried_sentence, counter.count(carried_sentence))
            _ = carried_tokens
            if block.page_number is not None:
                page_of_chunk = block.page_number
            accumulator.add(sentence, cost)

    emit()

    parent_text = "\n\n".join(child_texts).strip()
    if not parent_text:
        # An empty section (a heading with nothing under it) leaves no children,
        # so the placeholder parent is removed rather than stored empty.
        result.chunks.remove(parent_placeholder)
        _renumber(result)
        return

    parent_body = counter.truncate(parent_text, settings.parent_chunk_size_tokens)
    parent_placeholder.text = parent_body
    parent_placeholder.token_count = counter.count(parent_body)


def _sentences_for(
    block: ParsedBlock,
    settings: RetrievalSettings,
    counter: TokenCounter,
    result: ChunkingResult,
) -> list[str]:
    """Break a block into pieces that each fit inside one chunk."""
    if block.kind is BlockKind.CODE:
        # Code has no sentences. Kept whole where possible; truncated rather than
        # split on a regex that would mangle it.
        if counter.count(block.text) <= settings.chunk_size_tokens:
            return [block.text]
        result.hard_splits += 1
        result.warnings.append("code block exceeded the chunk budget and was truncated")
        return [counter.truncate(block.text, settings.chunk_size_tokens)]

    pieces: list[str] = []
    for sentence in split_sentences(block.text) or [block.text]:
        if counter.count(sentence) <= settings.chunk_size_tokens:
            pieces.append(sentence)
            continue
        # A single sentence longer than the whole budget. Nothing structural is
        # left to split on.
        result.hard_splits += 1
        result.warnings.append(
            f"sentence of {counter.count(sentence)} tokens exceeded the "
            f"{settings.chunk_size_tokens}-token budget and was split mid-sentence"
        )
        pieces.extend(_hard_split(sentence, settings.chunk_size_tokens, counter))
    return pieces


def _hard_split(sentence: str, budget: int, counter: TokenCounter) -> list[str]:
    """Split on whitespace as the last resort before splitting on tokens."""
    words = sentence.split()
    pieces: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join([*current, word])
        if counter.count(candidate) > budget and current:
            pieces.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        pieces.append(" ".join(current))
    return pieces or [counter.truncate(sentence, budget)]


def _renumber(result: ChunkingResult) -> None:
    """Reassign ordinals after a removal, keeping parent references correct."""
    remap = {chunk.ordinal: index for index, chunk in enumerate(result.chunks)}
    for index, chunk in enumerate(result.chunks):
        if chunk.parent_ordinal is not None:
            chunk.parent_ordinal = remap.get(chunk.parent_ordinal)
        chunk.ordinal = index
