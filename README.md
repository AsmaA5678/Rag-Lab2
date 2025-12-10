# RAG Ollama Lab – IPCC Climate Q&A

A Retrieval-Augmented Generation (RAG) application for querying IPCC AR6 climate reports using local LLMs.

## Features

- Local LLM using Ollama (Llama 3.1)
- Vector embeddings with nomic-embed-text
- Chroma vector database
- FastAPI backend
- Streamlit web interface
- IPCC AR6 official reports as knowledge base

## Prerequisites

- Python 3.10+
- Ollama installed
- 8GB+ RAM recommended
- 10GB+ disk space

## Setup

### 1. Install Ollama

**Linux/macOS:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Windows:** Download from https://ollama.com/download

### 2. Start Ollama and Pull Models

```bash
# Start Ollama (keep terminal open)
ollama serve

# In a new terminal:
ollama pull llama3.1
ollama pull nomic-embed-text
ollama ls  # verify
```

### 3. Create Python Environment

```bash
# Create project and virtual environment
mkdir rag-ollama-ipcc
cd rag-ollama-ipcc
python -m venv .venv

# Activate
source .venv/bin/activate  # Linux/macOS
# OR
.venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

### 4. Download IPCC PDFs

```bash
mkdir data

# Download official IPCC reports
curl -o data/IPCC_AR6_WGI_SPM.pdf "https://www.ipcc.ch/report/ar6/wg1/downloads/report/IPCC_AR6_WGI_SPM.pdf"
curl -o data/IPCC_AR6_SYR_SPM.pdf "https://www.ipcc.ch/report/ar6/syr/downloads/report/IPCC_AR6_SYR_SPM.pdf"
```

## Run

### Step 1: Ingest PDFs

```bash
python ingest.py
```

This extracts and chunks the PDF content into `chunks/` folder.

### Step 2: Create Embeddings

```bash
python embeddings.py
```

This creates vector embeddings and stores them in `vectordb/` folder.

### Step 3: Start Backend API

```bash
uvicorn app:app --reload --port 8000
```

API will be available at http://localhost:8000

### Step 4: Start Frontend

In a new terminal (with virtual environment activated):

```bash
streamlit run ui_streamlit.py
```

Frontend will open at http://localhost:8501

## Usage

1. Open the Streamlit interface at http://localhost:8501
2. Enter a question about climate science
3. Click "Ask" to get an answer with sources

### Example Questions

- What are the main causes of climate change?
- What is the current global temperature increase?
- What are the projected impacts of 2°C warming?
- What mitigation strategies does the IPCC recommend?

## Project Structure

```
rag-ollama-ipcc/
├── data/                      # IPCC PDF files
├── chunks/                    # Processed text chunks (JSON)
├── vectordb/                  # Chroma vector database
├── ingest.py                  # PDF extraction and chunking
├── embeddings.py              # Create embeddings and vector DB
├── app.py                     # FastAPI backend
├── ui_streamlit.py            # Streamlit frontend
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## API Endpoints

- `GET /` - API info
- `POST /ask` - Ask a question
  - Request: `{"question": "your question"}`
  - Response: `{"answer": "...", "sources": [...]}`

## Troubleshooting

### Ollama not running
```bash
ollama serve
```

### Models not found
```bash
ollama pull llama3.1
ollama pull nomic-embed-text
```

### API connection error
Make sure FastAPI is running:
```bash
uvicorn app:app --reload --port 8000
```

### Import errors
```bash
pip install -r requirements.txt
```

## Design Choices

- **Chunk Size**: 1000 characters with 200 overlap for context preservation
- **Embedding Model**: nomic-embed-text (optimized for retrieval)
- **Retriever**: k=4 (top 4 most relevant chunks)
- **LLM**: Llama 3.1 (good balance of performance and resource usage)
- **Vector DB**: Chroma (easy setup, good performance)

## License

Educational project based on IPCC public reports.