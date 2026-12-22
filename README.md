# Gothic Bot

Gothic Bot is a Python project for collecting knowledge from the Polish
Gothic Wiki and preparing it for semantic search. It downloads wiki articles,
parses their MediaWiki markup into structured JSON, creates text chunks and
embeddings, and stores the resulting vectors in Qdrant. The repository also
contains optional chat examples powered by either a local Ollama model or the
Gemini API.

## Architecture

The project has two separate stages: a script-based knowledge-base
preparation pipeline and a chat application that uses the resulting Qdrant
collection. There is no separate API server for chat; the terminal or
Streamlit interface connects directly to Qdrant and the selected model
provider.

### Knowledge-base preparation

`scripts/fetch_and_parse.py` retrieves the article list and MediaWiki content
from the Gothic Wiki API. `scripts/parser.py` converts each article into
structured data, including its title, infobox, categories, languages,
sections, and subsections. Each parsed article is written as a JSON file to
`data/parsed_json/`. Next, `scripts/embed_and_store.py` uses the
`process_article` function from `scripts/chunker.py` to create chunks with
metadata (such as the article title and section), while respecting the
model's token limit. `BAAI/bge-m3` encodes each chunk as a vector, which is
stored in the `gothicpedia` Qdrant collection together with the text and
metadata.

```mermaid
flowchart LR
    A[Gothic Wiki API] --> B[fetch_and_parse.py]
    B --> C[parser.py]
    C --> D[data/parsed_json/*.json]
    D --> E[chunker.py: chunks and metadata]
    E --> F[BAAI/bge-m3: dense vectors]
    F --> G[(Qdrant: gothicpedia)]
```

The optional `scripts/embed_and_store_hybrid.py` processes the same articles
and chunks, but stores both dense and sparse vectors in the separate
`gothicpedia_hybrid` collection. Both scripts recreate their respective
collection, so running either one again rebuilds that collection from
scratch.

### Runtime architecture

In terminal or Streamlit mode, the application loads the embedding model
and a Qdrant client. For each question, the model creates a query vector and
Qdrant retrieves matching chunks. The application adds their text to the
LLM instructions and sends the prompt, together with the conversation
history, to Ollama or Gemini. The response is returned to the user through
the selected interface. The standard chat uses the `gothicpedia` collection
with dense search; the code also includes a dense+sparse retrieval variant
with RRF fusion for the hybrid collection.

```mermaid
flowchart LR
    U[User] --> I[Terminal or Streamlit]
    I --> Q[Question and conversation history]
    Q --> E[BAAI/bge-m3: query vector]
    E --> R[(Qdrant: chunk retrieval)]
    R --> C[Context: chunk text and metadata]
    C --> P[Prompt with question and history]
    P --> L[Local Ollama or Gemini API]
    L --> I
```

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/) for Python environment and dependency
  management
- Docker, or another way to run a local Qdrant instance
- Internet access:
  - the data collection scripts access the Gothic Wiki API;
  - `BAAI/bge-m3` is downloaded from Hugging Face on first use.

Ollama and a Gemini API key are only required for their respective optional
chat examples. Neither is required to download the wiki data or build the
Qdrant collection.

## Installation

Clone the repository and install its locked dependencies:

```bash
git clone https://github.com/kkamilkasperek/gothic-chat.git
cd gothic-chat
uv sync
```

All commands below should be run from the repository root.

## Build the full local database

### 1. Start Qdrant

Start a local Qdrant server on the port expected by the project:

```bash
docker run --name gothic-qdrant \
  -p 6333:6333 \
  -v "$(pwd)/qdrant_storage:/qdrant/storage" \
  qdrant/qdrant
```

Keep this container running while building or querying the database. If the
container already exists, start it with:

```bash
docker start gothic-qdrant
```

### 2. Download and parse all wiki articles

Run the following script to fetch every article from the main namespace of
the Polish Gothic Wiki and save the parsed result as JSON:

```bash
uv run python scripts/fetch_and_parse.py
```

The generated files are written to `data/parsed_json/`. The script can take a
while and depends on the availability of the wiki API.

### 3. Generate embeddings and initialize Qdrant

Once the parsed JSON files have been generated, create embeddings and upload
all chunks to Qdrant:

```bash
uv run python scripts/embed_and_store.py
```

This command:

1. creates (or recreates) the `gothicpedia` collection;
2. downloads and loads the `BAAI/bge-m3` embedding model if necessary;
3. processes every file in `data/parsed_json/`;
4. uploads the resulting 1024-dimensional vectors and their text metadata.

**Important:** the script deletes the existing `gothicpedia` collection before
recreating it. Running it again is therefore a full rebuild, not an incremental
update.

To also create a separate collection containing both dense and sparse BGE-M3
vectors, run:

```bash
uv run python scripts/embed_and_store_hybrid.py
```

This script creates or recreates `gothicpedia_hybrid`. It stores each chunk's
1024-dimensional dense vector and sparse lexical weights alongside the same
text metadata. It does not modify the dense-only `gothicpedia` collection.
Running it again rebuilds `gothicpedia_hybrid` from scratch.

The complete database initialization is:

```bash
uv sync
# In another terminal:
docker run --name gothic-qdrant -p 6333:6333 \
  -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant
uv run python scripts/fetch_and_parse.py
uv run python scripts/embed_and_store.py
uv run python scripts/embed_and_store_hybrid.py
```

If `gothic-qdrant` already exists, use `docker start gothic-qdrant` instead of
the `docker run` command.

## Optional raw article export

`fetch_and_parse.py` is the recommended data preparation path for the vector
database. To additionally save wiki markup converted to plain text files,
run:

```bash
uv run python scripts/fetch_all_articles.py
```

The files are written to `data/raw_articles/`. This output is not required by
the embedding pipeline.

## Optional local chat example

Install [Ollama](https://ollama.com/), make sure its local service is running,
and download the model used by the bot:

```bash
ollama pull qwen3.5:4b
uv run python bot/chat_with_retrieval.py
```

The RAG chat retrieves up to 10 relevant chunks from the `gothicpedia` Qdrant
collection before each answer. The Qdrant URL and collection can be overridden
with `QDRANT_URL` and `QDRANT_COLLECTION`.

To start the Streamlit web interface:

```bash
uv run streamlit run bot/chat_with_streamlit.py
```

It provides a ChatGPT-like conversation view with a message input and chat
bubbles.

## Optional Gemini chat example

Set a Gemini API key and run the terminal version:

```bash
export GEMINI_API_KEY="your-api-key"
uv run python bot/chat_with_retrieval_gemini.py
```

The Gemini variant uses `gemini-3.5-flash-lite`, keeps the complete conversation
history, and does not require Ollama. To start its Streamlit interface:

```bash
uv run streamlit run bot/chat_with_streamlit_gemini.py
```

## Evaluate LLM answers

`bot/evaluate.py` runs each non-empty question from
`data/evals/questions_for_llm.jsonl` first without retrieval and then with
Qdrant retrieval and third configuration RAG + reranker. All runs use the same selected model. Choose either local
Ollama or Gemini:

```bash
uv run python bot/evaluate.py --provider local
uv run python bot/evaluate.py --provider gemini
```

Ollama must be running for `local`; set `GEMINI_API_KEY` for `gemini`. Both
providers use the Gothic knowledge collection in Qdrant. The evaluator also
loads `BAAI/bge-m3` to compare each generated answer with `expected_answer`
using cosine similarity.

Use `--model`, `--input`, or `--output` to set the model or file paths.
Each output record keeps its input fields and adds `answer_without_rag`,
`similarity_without_rag`, `satisfactory_without_rag`, `answer_with_rag`,
`similarity_with_rag`, and `satisfactory_with_rag`. Satisfaction is determined
only by `must_contain`: every list entry must match, while `|` separates
accepted alternatives. Matching ignores case and Polish diacritics and uses
substring matching.

To evaluate the hybrid BGE-M3 collection with dense+sparse RRF retrieval, use
the dedicated evaluator:

```bash
uv run python -m bot.evaluate_hybrid --provider local
uv run python -m bot.evaluate_hybrid --provider gemini
```

It compares answers without RAG against answers with dense+sparse RAG only,
using the same input dataset and answer metrics. Its default output is
`data/evals/questions_for_llm_hybrid_results.jsonl`; use `--input`, `--output`,
or `--model` to override the defaults.

To print the average similarity and the number and percentage of correct
answers for both modes, run:

```bash
uv run python scripts/evaluation_stats.py
```

## Development commands

Run the test suite:

```bash
uv run pytest
```

Run the linter:

```bash
uv run ruff check .
```

## Project layout

| Path | Purpose |
| --- | --- |
| `scripts/fetch_and_parse.py` | Downloads and parses all wiki articles |
| `scripts/fetch_all_articles.py` | Exports article text files |
| `scripts/parser.py` | Converts MediaWiki markup into structured data |
| `scripts/chunker.py` | Splits parsed articles into embedding-sized chunks |
| `scripts/embed_and_store.py` | Embeds chunks and uploads them to Qdrant |
| `scripts/embed_and_store_hybrid.py` | Embeds chunks as dense and sparse vectors and uploads them to Qdrant |
| `bot/test_llm.py` | Optional Ollama terminal chat without retrieval |
| `bot/chat_with_retrieval.py` | Ollama terminal chat with Qdrant retrieval |
| `bot/chat_with_streamlit.py` | Streamlit web chat with Qdrant retrieval |
| `bot/chat_with_retrieval_gemini.py` | Gemini terminal chat with Qdrant retrieval |
| `bot/chat_with_streamlit_gemini.py` | Gemini Streamlit web chat with Qdrant retrieval |
| `bot/evaluate.py` | Evaluate the performance on test questions |
| `bot/evaluate_hybrid.py` | Evaluate the performance on test questions with hybrid RAG (dense + sparse) |
| `tests/` | Unit tests |
| `data/parsed_json/` | Generated parsed articles |
