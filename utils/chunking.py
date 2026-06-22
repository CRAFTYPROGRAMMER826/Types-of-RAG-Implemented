# utils/chunking.py
#
# SINGLE RESPONSIBILITY: Split documents into appropriately-sized pieces.
# This file knows nothing about embeddings, LLMs, or RAG strategies.
# Input: raw text. Output: list of strings (chunks).
#
# CONTRACT WITH embeddings.py:
#   all-MiniLM-L6-v2 has a 256 token limit (~180 words).
#   chunk_by_words() defaults to size=150 to stay safely under this.
#   If you switch embedding models, adjust the defaults here.

import re


def chunk_by_words(text: str,
                   chunk_size: int = 150,
                   overlap: int = 30) -> list[str]:
    """
    Split text into chunks of N words, with M words of overlap between chunks.

    Default strategy. Works for most RAG types.
    Use this for: Standard RAG, Conversational RAG, HyDE, Fusion, CRAG

    Why overlap?
        Chunk 1: "...neural networks learn by adjusting weights"
        Chunk 2: "adjusting weights is done through backpropagation..."
        Without overlap, "adjusting weights" context appears in both chunks,
        so a query about "how weights change" can find either chunk.
        Without overlap, that context might fall exactly on a boundary and
        be split in half, appearing fully in neither chunk.

    Args:
        chunk_size: max words per chunk
        overlap:    words shared between consecutive chunks
    """
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk.strip())
        
        if end == len(words):
            break
        
        start += chunk_size - overlap

    return [c for c in chunks if len(c.strip()) > 20]  # drop tiny fragments


def chunk_by_sentence(text: str,
                      max_sentences: int = 5,
                      overlap_sentences: int = 1) -> list[str]:
    """
    Split text at sentence boundaries, grouping N sentences per chunk.

    Why sentences instead of words?
        Sentence boundaries are semantically clean.
        "Dogs are mammals. They have four legs." is one complete thought group.
        Splitting mid-sentence produces incomplete context.

    Use for: Self-RAG, Corrective RAG — where the LLM grades individual chunks,
             it helps to have clean, complete sentences rather than cut-off words.
    """
    # Split on . ! ? followed by whitespace or end of string
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

    chunks = []
    start = 0

    while start < len(sentences):
        end = min(start + max_sentences, len(sentences))
        chunk = " ".join(sentences[start:end])
        chunks.append(chunk)
        
        if end == len(sentences):
            break
        
        start += max_sentences - overlap_sentences

    return chunks


def chunk_by_paragraph(text: str) -> list[str]:
    """
    Split text on blank lines (paragraph breaks).

    Use for: Hierarchical RAG (coarse level), Modular RAG
    Paragraphs are natural units of thought in well-structured documents.
    Works poorly on unformatted text with no paragraph breaks.
    """
    paragraphs = re.split(r'\n\s*\n', text)
    return [p.strip() for p in paragraphs if len(p.strip()) > 30]


def chunk_hierarchical(text: str,
                       coarse_size: int = 500,
                       fine_size: int = 100,
                       fine_overlap: int = 20) -> list[dict]:
    """
    Two-level chunking: each coarse chunk contains multiple fine chunks.

    Use for: Hierarchical RAG — search at coarse level first (fast, broad),
             then retrieve fine-grained chunks within the best coarse chunk.

    Returns:
        List of dicts: {
            "coarse_text": the parent chunk,
            "fine_chunks": [list of smaller sub-chunks],
            "coarse_index": int
        }

    Example:
        Text → 3 coarse chunks (500 words each)
             → Each coarse chunk → 5 fine chunks (100 words each)
        Total: 3 coarse + 15 fine = 18 chunks stored, searched in 2 passes.
    """
    words = text.split()
    result = []
    coarse_start = 0
    coarse_idx = 0

    while coarse_start < len(words):
        coarse_end = min(coarse_start + coarse_size, len(words))
        coarse_text = " ".join(words[coarse_start:coarse_end])

        # Now fine-chunk WITHIN this coarse chunk
        fine_chunks = chunk_by_words(coarse_text, fine_size, fine_overlap)

        result.append({
            "coarse_text": coarse_text,
            "fine_chunks": fine_chunks,
            "coarse_index": coarse_idx
        })

        coarse_start += coarse_size
        coarse_idx += 1

    return result


def add_metadata(chunks: list[str],
                 source: str = "unknown",
                 extra: dict = None) -> list[dict]:
    """
    Wrap a list of plain text chunks into dicts with metadata.

    Metadata is stored alongside text in the vector store.
    When you retrieve a chunk, you know WHERE it came from.
    In production this includes: filename, page number, URL, timestamp, author.

    Returns:
        [
            {
                "text": "The chunk text...",
                "chunk_index": 0,
                "source": "ml_basics.txt",
                "word_count": 143
            },
            ...
        ]
    """
    extra = extra or {}
    return [
        {
            "text": chunk,
            "chunk_index": i,
            "source": source,
            "word_count": len(chunk.split()),
            **extra
        }
        for i, chunk in enumerate(chunks)
    ]