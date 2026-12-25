# Government Scheme RAG Assistant

A document-grounded question-answering application for Indian government schemes.
It retrieves relevant passages from local PDF guidelines, sends the passages to an
OpenAI-compatible chat model, and answers only from the supplied sources.

The included documents cover:

- PM SVANidhi
- PM Surya Ghar: Muft Bijli Yojana
- PM Awas Yojana-Urban 2.0
- PM Vishwakarma

The application provides a browser interface, a FastAPI `/ask` endpoint, hybrid
dense/BM25 retrieval, optional cross-encoder reranking, and source citations.

## Architecture

```text
PDF files
  -> ingest.py
  -> text chunks + embeddings
  -> index/chunks.json
  -> index/vectors.npy

Question
  -> dense retrieval and optional BM25 retrieval
  -> reciprocal rank fusion
  -> optional cross-encoder reranking
  -> retrieved PDF passages
  -> OpenAI-compatible chat model
  -> answer + source citations
```

Key components:

| File | Purpose |
| --- | --- |
| `app.py` | FastAPI web application and `/ask` API |
| `ingest.py` | Extracts PDF text, creates chunks, and builds embeddings |
| `rag.py` | Retrieval and answer generation |
| `evaluate.py` | Runs the question/evaluation dataset |
| `questions.jsonl` | Gold answers, PDF sources, pages, splits, and refusal cases |
| `static/index.html` | Browser chat interface |
| `data/` | Source PDF documents |
| `index/` | Generated chunks and embedding vectors |
| `results/` | Evaluation output JSON files |

## Requirements

- Python 3.11 or newer
- An OpenAI-compatible LLM API
- Internet access for downloading model weights and LLM API calls
- A PDF-capable environment (PyPDF is installed from `requirements.txt`)

GPU acceleration is optional. The application falls back to CPU if a compatible
GPU or CUDA driver is unavailable.

## Local Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create a `.env` file in the project root:

```dotenv
LLM_BASE_URL=https://your-openai-compatible-api/v1
LLM_API_KEY=your_api_key
LLM_MODEL=your_model_name
```

Do not commit `.env` or API keys. `.env` is excluded by `.gitignore`.

## Build the PDF Index

Fixed-size chunks are the recommended indexing mode:

```bash
python ingest.py --chunker fixed
```

Paragraph chunking is also available:

```bash
python ingest.py --chunker paragraph
```

The fixed chunker splits page text into 800-character pieces with 150-character
overlap. The output is:

- `index/chunks.json`
- `index/vectors.npy`

Rebuild the index whenever the PDFs or chunking mode change.

## Run the Web Application

```bash
uvicorn app:app --host 0.0.0.0 --port 7860 --reload
```

Open:

```text
http://localhost:7860
```

The application uses hybrid retrieval and cross-encoder reranking by default.

## API

### Ask a question

```http
POST /ask
Content-Type: application/json

{
  "question": "What is the maximum loan amount under the 1st tranche of PM SVANidhi?"
}
```

Example:

```bash
curl -X POST http://localhost:7860/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the maximum loan amount under the 1st tranche of PM SVANidhi?"}'
```

The response contains the generated answer, source chunks, source filenames,
and viewer page numbers.

Questions outside the supplied documents should return:

```text
I don't know based on these documents.
```

## Command-Line Query

Ask a question directly through the RAG pipeline:

```bash
python rag.py "What is the maximum loan amount under the 1st tranche of PM SVANidhi?"
```

## Evaluate Retrieval and Answers

Run a development or test split:

```bash
python evaluate.py --name final_test --mode hybrid --rerank --split test
```

Available retrieval modes:

```text
dense   Dense embedding similarity
hybrid  Dense retrieval + BM25 with reciprocal rank fusion
```

Reranking can be enabled with `--rerank`.

Evaluation outputs are written to:

```text
results/<name>.json
```

Each run reports:

- `hit`: whether the gold PDF page appeared in retrieved sources
- `rr`: reciprocal rank of the gold source
- `correct`: LLM-graded answer correctness
- `refused`: whether an unanswerable question was refused
- `seconds`: average response time
- `tokens`: average token usage

## Recorded Test Result

The fixed-size index was rebuilt with 679 chunks. The hybrid retrieval,
reranking, test-split run produced:

| Metric | Result |
| --- | --- |
| Source hit | 0.917 |
| Reciprocal rank | 0.607 |
| Answer correctness | 1.000 |
| Refusal rate | 1.000 |
| Average response time | 3.515 seconds |
| Average token usage | 1143.267 |

Results are saved in `results/final_test.json`.

## Docker

Build the image:

```bash
docker build -t rag-assistant .
```

Run it, providing the LLM configuration at runtime:

```bash
docker run --rm -p 7860:7860 \
  -e LLM_BASE_URL="https://your-openai-compatible-api/v1" \
  -e LLM_API_KEY="your_api_key" \
  -e LLM_MODEL="your_model_name" \
  rag-assistant
```

The container listens on port `7860` by default. Set `PORT` to use another port.

## Adding or Updating Documents

1. Place PDF files in `data/`.
2. Rebuild the index with `python ingest.py --chunker fixed`.
3. Update `questions.jsonl` with exact source filenames and 1-based PDF viewer
   page numbers.
4. Run evaluation to verify retrieval and answer quality.

## Notes

- Page numbers in `questions.jsonl` refer to viewer pages, not PDF internal labels.
- Government guideline PDFs can change. Verify facts against the exact PDFs in
  `data/` before publishing answers.
- Use current, valid API credentials. Never put credentials in source control.
