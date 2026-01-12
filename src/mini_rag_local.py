from sentence_transformers import SentenceTransformer
from transformers import pipeline
import faiss
import numpy as np
from chunk_utils import chunk_text
import glob
import os
DOCS_DIR = "../docs"

def load_all_docs(docs_dir=DOCS_DIR):
    filepaths = glob.glob(os.path.join(docs_dir, "*.txt"))
    texts = []
    sources = []
    for path in filepaths:
        with open(path, "r", encoding="utf-8") as f:
            texts.append(f.read())
            sources.append(os.path.basename(path))
    return texts, sources




texts, sources = load_all_docs()

chunks = []
chunk_sources = []

for text, src in zip(texts, sources):
    doc_chunks = chunk_text(text, max_sentences=4, overlap_sentences=1)
    for ch in doc_chunks:
        chunks.append(ch)
        chunk_sources.append(src)

print(f"Loaded {len(chunks)} chunks from {len(sources)} documents.")

# 2. Build embedding model and FAISS index
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = embed_model.encode(chunks, convert_to_numpy=True).astype("float32")
dim = embeddings.shape[1]

index = faiss.IndexFlatL2(dim)
index.add(embeddings)

# 3. Load a small generator model
generator = pipeline(
    "text-generation",
    model="Qwen/Qwen2.5-3B-Instruct",      # or another small text-gen model
    device_map="auto"  # or "cpu"
)

def retrieve(query: str, k: int = 3):
    q_vec = embed_model.encode([query], convert_to_numpy=True).astype("float32")
    D, I = index.search(q_vec, k)

    retrieved = []
    for idx in I[0]:
        chunk = chunks[idx]
        src = chunk_sources[idx]
        retrieved.append((chunk, src))  # exactly 2 items

    # Debug: see the structure once
    print("\n[DEBUG] Retrieved:", retrieved, "\n")
    return retrieved


def answer_question(query: str, k: int = 3, max_new_tokens: int = 120):
    retrieved = retrieve(query, k=k)

    context_parts = []
    for i, (chunk, src) in enumerate(retrieved, start=1):
        context_parts.append(f"[Source: {src} | Chunk {i}] {chunk}")

    context = "\n\n".join(context_parts)

    prompt = (
        "You are a tutor. Use ONLY the context to answer.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer in 2–3 sentences."
    )

    result = generator(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    out = result[0]["generated_text"]
    return context, out





def rag_with_context(query: str):
    """Wrapper function for Gradio UI"""
    return answer_question(query)


if __name__ == "__main__":
    while True:
        q = input("\nAsk a question about your notes (or 'quit'): ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        ctx, ans = answer_question(q)
        
        print("\n--- Retrieved context ---")
        print(ctx)
        print("\n--- Model answer ---")
        print(ans)
        print("\n" + "=" * 60)

        # Log for later evaluation
        with open("../rag_runs_log.txt", "a", encoding="utf-8") as log:
            log.write(f"QUESTION:\n{q}\n\n")
            log.write(f"CONTEXT:\n{ctx}\n\n")
            log.write(f"ANSWER:\n{ans}\n\n")
            log.write("=" * 80 + "\n\n")


