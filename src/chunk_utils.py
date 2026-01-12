# file: simple_chunker.py

import re
from typing import List

def split_into_sentences(text: str) -> List[str]:
    # Very rough sentence splitter
    return re.split(r'(?<=[.!?])\s+', text.strip())

def chunk_text(text: str, max_sentences: int = 4, overlap_sentences: int = 1) -> List[str]:
    """
    Make chunks of up to max_sentences sentences,
    with overlap_sentences sentences of overlap between chunks.
    """
    sentences = [s for s in split_into_sentences(text) if s.strip()]
    chunks = []
    i = 0

    if max_sentences <= 0:
        return chunks

    # Clamp overlap so it's less than max_sentences
    overlap = max(0, min(overlap_sentences, max_sentences - 1))

    while i < len(sentences):
        # Take the main window
        window = sentences[i : i + max_sentences]
        if not window:
            break
        chunks.append(" ".join(window))

        # Move forward with overlap
        if overlap == 0:
            i += max_sentences
        else:
            i += max_sentences - overlap

    return chunks

if __name__ == "__main__":
    sample = (
        "Sentence one. Sentence two. Sentence three. "
        "Sentence four. Sentence five. Sentence six."
    )
    for i, ch in enumerate(chunk_text(sample, max_sentences=3, overlap_sentences=1)):
        print(f"Chunk {i}:", ch)
