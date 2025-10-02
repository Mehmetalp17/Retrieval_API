# Financial Dictionary RAG System

A Retrieval-Augmented Generation (RAG) system that enables semantic search over Turkish financial dictionary content. The system extracts terms and definitions from PDF documents, creates vector embeddings, and provides a FastAPI-based search interface.

## Overview

This project processes financial dictionary PDFs (specifically Turkish content) and creates a searchable knowledge base using:
- PDF text extraction and parsing
- Vector embeddings with multilingual sentence transformers
- FAISS vector similarity search
- FastAPI REST API for querying

The system is optimized for Turkish financial terminology and includes intelligent query expansion, text normalization, and relevance scoring.

## Features

- **PDF Processing**: Extracts terms and definitions from structured financial dictionary PDFs
- **Semantic Search**: Uses multilingual E5 embeddings for meaning-based search
- **Query Intelligence**: Expands short queries and handles Turkish/English terms
- **Text Normalization**: Cleans and normalizes Turkish text with proper Unicode handling
- **Relevance Scoring**: Advanced reranking with term matching and definition quality scoring
- **REST API**: FastAPI-based interface with automatic documentation
- **Health Monitoring**: Built-in health check endpoints

## Requirements

- Python 3.8+
- 4GB+ RAM (for embedding model and FAISS index)
- PDF file containing structured financial dictionary content

## Installation

1. **Clone and navigate to the project**:
```bash
git clone <repository-url>
cd Retrieval_API
```

2. **Create and activate virtual environment**:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

## Configuration

The system uses `config.py` for parsing settings. Default configuration works for Turkish financial dictionaries, but you can modify:

- `MAX_WORDS_IN_TERM`: Maximum words in a term header (default: 8)
- `MIN_TERM_LENGTH`: Minimum characters for term recognition (default: 4) 
- `MIN_DEFINITION_LENGTH`: Minimum characters for valid definitions (default: 25)
- `SECTION_EXCLUDE_TERMS`: Terms to exclude as section headers
- `PAGE_PATTERNS`: Regex patterns for header/footer removal

## Running the Project

### Step 1: Parse PDF Dictionary

First, extract terms and definitions from your PDF:

```bash
python3 pdf_parser.py --pdf finans_sozluk.pdf --out data/sozluk_data.json
```

Options:
- `--pdf`: Path to input PDF file (required)
- `--out`: Output JSON file path (default: financial_dictionary.json)
- `--verbose`: Enable detailed logging

This creates a JSON file with extracted term-definition pairs.

### Step 2: Start the API Server

Launch the FastAPI server:

```bash
python3 main.py
```

The server starts on `http://localhost:8000` and will:
- Load the parsed dictionary data
- Build/load the FAISS vector index (first run takes longer)
- Provide API endpoints for search

### Step 3: Access the API

- **API Documentation**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

## Usage Examples

### Health Check
```bash
curl http://localhost:8000/health
```

Response:
```json
{
  "status": "healthy",
  "data_available": true,
  "index_available": true
}
```

### Search Query
```bash
curl -X POST "http://localhost:8000/get_context" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "likidite nedir?",
    "top_k": 3
  }'
```

Response:
```json
{
  "retrieved_context": [
    {
      "term": "LIKIDITE",
      "definition": "büyük dahi olsa tek bir kişinin alım ya da satım Likidite & Piyasa Dolandı- rıcılıiı emrinin, mevcut piyasa fiyatıüzerindeönemli bir etki Borsalara yanlıi bilinen bir söylem doğuramaması, almak isteyenin..."
    }
  ]
}
```

### Python Client Example
```python
import requests

# Search for financial terms
response = requests.post(
    "http://localhost:8000/get_context",
    json={
        "question": "repo işlemi nasıl çalışır",
        "top_k": 5
    }
)

results = response.json()
for item in results["retrieved_context"]:
    print(f"Term: {item['term']}")
    print(f"Definition: {item['definition']}")
    print("-" * 50)
```

### Query Parameters

- `question` (required): Search query in Turkish or English
- `top_k` (optional): Number of results to return (1-20, default: 3)

The system handles various query types:
- Direct terms: "repo", "fon"
- Questions: "yatırım fonu nedir?"
- Descriptions: "faiz oranı hesaplama"

## Project Structure

```
Retrieval_API/
├── main.py              # FastAPI application and API endpoints
├── pdf_parser.py        # PDF processing and term extraction
├── vector_store.py      # FAISS vector search implementation
├── config.py           # Parsing configuration and settings
├── requirements.txt    # Python dependencies
├── data/
│   └── sozluk_data.json # Extracted dictionary data
├── faiss_index.bin     # FAISS vector index (generated)
```

## Technical Details

- **Embedding Model**: `intfloat/multilingual-e5-base` for Turkish/English support
- **Vector Store**: FAISS with inner product similarity
- **Text Processing**: Unicode normalization, Turkish character handling
- **API Framework**: FastAPI with automatic OpenAPI documentation
- **PDF Processing**: pdfplumber for accurate text extraction

The system automatically handles Turkish diacritics, normalizes text encoding, and applies domain-specific optimizations for financial terminology.
