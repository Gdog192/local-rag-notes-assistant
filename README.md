# Local RAG Notes Assistant

A local Retrieval-Augmented Generation (RAG) system that answers questions about your personal notes using semantic search and a local language model.

## Overview

This project implements a small-scale RAG system that:
1. Embeds your text notes using sentence transformers
2. Indexes them in FAISS for fast similarity search
3. Retrieves relevant context for questions
4. Generates answers using a local language model (Qwen2.5-3B-Instruct)
5. Provides a Gradio web interface for interactive Q&A

## Architecture

- **Embeddings**: SentenceTransformers (`all-MiniLM-L6-v2`) - converts text chunks into 384-dimensional vectors
- **Vector Database**: FAISS (IndexFlatL2) - fast similarity search over embeddings
- **Retrieval**: Top-k most similar chunks based on cosine similarity
- **Generator**: Qwen/Qwen2.5-3B-Instruct (3B parameter model) - generates answers from retrieved context
- **UI**: Gradio - web interface with question input and answer display

## Requirements

- Python 3.8+
- PyTorch
- transformers
- sentence-transformers
- faiss-cpu (or faiss-gpu for GPU acceleration)
- gradio

## Installation

```bash
pip install -r requirements.txt
```

**Note**: The generator model (~6GB) will be downloaded automatically on first run.

## Usage

### 1. Prepare Your Notes

Place your `.txt` files in the `docs/` directory. The system will automatically load all `.txt` files.

### 2. Build the Index (Optional - runs automatically)

The embedding index is built when you run the script. On first run, this may take a few minutes depending on the amount of text.

### 3. Command Line Interface

Run the local RAG system:

```bash
python src/mini_rag_local.py
```

Type questions about your notes. Type 'quit' or 'exit' to stop.

### 4. Web Interface (Gradio)

Launch the Gradio UI:

```bash
python src/mini_rag_gradio.py
```

Open the local URL (typically `http://127.0.0.1:7860`) in your browser to use the interactive interface.

### 5. Zero-Shot Topic Classification (Optional)

Classify text into custom categories:

```bash
python src/zero_shot_topics.py
```

## Project Structure

```
local-rag-notes-assistant/
├── src/
│   ├── mini_rag_local.py       # Main RAG implementation (CLI)
│   ├── mini_rag_gradio.py      # Gradio web interface
│   ├── chunk_utils.py          # Text chunking utilities
│   └── zero_shot_topics.py     # Zero-shot classification demo
├── docs/                        # Your .txt notes files
│   ├── neural_nets.txt
│   ├── notes_RAG.txt
│   └── exam_tips.txt
├── README.md
└── requirements.txt
```

## How It Works

1. **Chunking**: Documents are split into overlapping chunks (4 sentences per chunk, 1 sentence overlap)
2. **Embedding**: Each chunk is converted to a vector using the sentence transformer model
3. **Indexing**: Embeddings are stored in a FAISS index for fast retrieval
4. **Query Processing**: 
   - User question is embedded
   - Top-k most similar chunks are retrieved (default k=3)
   - Retrieved context is formatted with source information
5. **Generation**: 
   - Context + question is sent to the language model
   - Model generates an answer grounded in the retrieved context
6. **Display**: Answer is shown along with the retrieved context (for transparency)

## Limitations

- **Small Model**: Qwen2.5-3B-Instruct is relatively small, so answers may be basic or repetitive
- **No Fine-tuning**: The generator is used as-is, not fine-tuned on your data
- **Local Only**: All processing happens locally (privacy-friendly but requires GPU/CPU resources)
- **Context Window**: Limited by the model's context window (~8K tokens for Qwen2.5-3B)
- **Retrieval Quality**: Depends on embedding quality and chunk size

## Key Concepts

- **RAG (Retrieval-Augmented Generation)**: Combines retrieval (finding relevant info) with generation (creating answers)
- **Semantic Search**: Uses embeddings to find text with similar meaning, not just keyword matching
- **Vector Database**: FAISS enables fast similarity search over millions of vectors
- **Chunking**: Breaking long documents into smaller pieces for better retrieval
- **Grounding**: Answers are based on retrieved context, reducing hallucination

## Example Usage

**Question**: "How do neural networks learn?"

**Retrieved Context**:
```
[Source: neural_nets.txt | Chunk 1] Neural networks learn by adjusting weights...
[Source: neural_nets.txt | Chunk 2] The backpropagation algorithm computes gradients...
```

**Generated Answer**: "Neural networks learn by adjusting their weights through a process called backpropagation..."

## Extensions

Potential improvements:
- Use a larger/better generator model
- Implement reranking of retrieved chunks
- Add support for more document types (PDF, Markdown, etc.)
- Fine-tune the generator on your specific domain
- Add conversation history/memory
- Implement metadata filtering (e.g., filter by date, source)
- Use GPU-accelerated FAISS for faster retrieval
