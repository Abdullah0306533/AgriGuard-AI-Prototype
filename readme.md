# AgriGuard-AI Prototype

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688)
![Docker](https://img.shields.io/badge/Docker-Planned-2496ED)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-purple)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-Retrieval-orange)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black)
![License](https://img.shields.io/badge/License-TBD-lightgrey)

## Overview

**AgriGuard-AI Prototype** is an AI-powered wheat disease diagnosis system that combines computer vision with Retrieval-Augmented Generation (RAG).

The system accepts a wheat crop image, uses a local vision model to detect the likely disease or plant condition, retrieves relevant disease knowledge from a ChromaDB vector database, and generates farmer-friendly recommendations using a Large Language Model.

This repository is a prototype focused on wheat disease diagnosis, treatment guidance, preventive measures, and evidence-based agricultural support.

## Features

- Wheat disease diagnosis from uploaded images
- Image-based disease detection using LLaVA through Ollama
- Retrieval-Augmented Generation using a local knowledge base
- Semantic search with ChromaDB and HuggingFace embeddings
- AI-generated disease explanations and treatment recommendations
- Preventive measures and farmer-friendly advisory responses
- REST API built with FastAPI
- Swagger/OpenAPI documentation
- Streaming response endpoints
- PDF ingestion pipeline using PyMuPDF and PaddleOCR
- Modular Python project structure

## System Architecture

The current prototype follows a computer vision plus RAG workflow:

```text
Image
  |
  v
Image Detection
  |
  v
Disease Name
  |
  v
Retriever (LlamaIndex)
  |
  v
ChromaDB
  |
  v
Relevant Context
  |
  v
Mistral (LLM)
  |
  v
Final Recommendation
```

### Pipeline Description

1. A user uploads a wheat crop image through the FastAPI API.
2. LLaVA analyzes the image and returns the likely disease or visible plant condition.
3. The disease name and optional user question are used to construct a RAG prompt.
4. LlamaIndex retrieves relevant context from the ChromaDB vector store.
5. Mistral generates a final response using the retrieved knowledge.
6. The API returns a structured recommendation to the user.

## Project Structure

```text
AgriGuard-AI Prototype/
├── api/
├── app/
├── services/
├── database/
├── schema/
├── utils/
├── data/
├── requirements.txt
├── Dockerfile
└── readme.md
```

| Path | Responsibility |
| --- | --- |
| `api/` | Defines FastAPI routes for diagnosis, text-based questions, image plus text diagnosis, and streaming responses. |
| `app/` | Contains the FastAPI application entry point and global LlamaIndex/Ollama configuration. |
| `services/` | Contains the core business logic: image detection, RAG orchestration, query execution, PDF extraction, and ingestion. |
| `database/` | Contains ChromaDB persistence helpers for storing processed document embeddings. |
| `schema/` | Reserved for request and response models as the API contract matures. |
| `utils/` | Contains utility helpers, including document processing state tracking. |
| `data/` | Stores raw PDF documents and processed ChromaDB vector data. |
| `requirements.txt` | Lists Python dependencies required to run the prototype. |
| `Dockerfile` | Planned container build definition for deployment. |

## Technologies Used

| Technology | Purpose |
| --- | --- |
| Python 3.11+ | Main programming language |
| FastAPI | REST API framework and Swagger documentation |
| ChromaDB | Persistent vector database for semantic retrieval |
| LlamaIndex | Retriever/query abstraction over the vector store |
| Ollama | Local model runtime for LLaVA and Mistral |
| Mistral | Text generation model for final recommendations |
| LLaVA | Vision-language model currently used for image detection |
| HuggingFace Embeddings | Embedding model for semantic search |
| PaddleOCR | OCR fallback for scanned or low-text PDF pages |
| PyMuPDF | PDF text extraction and page rendering |
| Docker | Planned containerized deployment |
| GitHub | Source control and project hosting |

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/AgriGuard-AI-Prototype.git
cd AgriGuard-AI-Prototype
```

### 2. Create a Virtual Environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Requirements

```bash
pip install -r requirements.txt
```

### 4. Install Ollama

Install Ollama from the official website:

```text
https://ollama.com
```

After installation, verify that Ollama is available:

```bash
ollama --version
```

### 5. Pull Required Models

```bash
ollama pull mistral
ollama pull llava
```

### 6. Run FastAPI

```bash
uvicorn app.main:app --reload
```

The API will run locally at:

```text
http://127.0.0.1:8000
```

### 7. Open Swagger UI

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

Base path:

```text
/api
```

### 1. Diagnose from Image

```http
POST /api/diagnose
```

Accepts an uploaded wheat image and returns an AI-generated diagnosis.

#### Request

Content type: `multipart/form-data`

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `image` | File | Yes | Wheat crop image. Supported types: JPEG, PNG, WebP. |

#### Example

```bash
curl -X POST "http://127.0.0.1:8000/api/diagnose" \
  -F "image=@leaf.jpg;type=image/jpeg"
```

#### Response Example

```json
{
  "result": "The image analysis suggests leaf rust. Based on the retrieved knowledge, monitor disease severity, use resistant varieties where available, and consult local agricultural guidance for fungicide timing."
}
```

### 2. Diagnose from Disease Details

```http
POST /api/diagnose/by_name
```

Accepts a disease name or user question and returns a RAG-based recommendation.

#### Request

Content type: `application/x-www-form-urlencoded`

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `details` | String | Yes | Disease name, symptoms, or question. |

#### Example

```bash
curl -X POST "http://127.0.0.1:8000/api/diagnose/by_name" \
  -F "details=How should I manage leaf rust in wheat?"
```

#### Response Example

```json
{
  "result": "Leaf rust management should include regular monitoring, resistant varieties when available, and timely treatment based on field severity and local extension guidance."
}
```

### 3. Diagnose from Image and Details

```http
POST /api/diagnose/by_name_image
```

Combines an uploaded image with additional user-provided details.

#### Request

Content type: `multipart/form-data`

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `image` | File | Yes | Wheat crop image. |
| `details` | String | Yes | Additional disease details or question. |

#### Example

```bash
curl -X POST "http://127.0.0.1:8000/api/diagnose/by_name_image" \
  -F "image=@leaf.jpg;type=image/jpeg" \
  -F "details=The leaves have orange rust-like spots. What should I do?"
```

#### Response Example

```json
{
  "result": "The image and user details suggest a rust disease. The retrieved knowledge recommends close field monitoring, disease severity assessment, and treatment decisions based on local agronomic guidance."
}
```

### 4. Streaming Image Diagnosis

```http
POST /api/diagnose/stream
```

Streams the generated diagnosis response as plain text.

#### Example

```bash
curl -N -X POST "http://127.0.0.1:8000/api/diagnose/stream" \
  -F "image=@leaf.jpg;type=image/jpeg"
```

#### Response Example

```text
Based on the retrieved knowledge, the crop condition may require monitoring...
```

### 5. Streaming Image and Details Diagnosis

```http
POST /api/diagnose/by_name_image/stream
```

Streams a diagnosis response using both image detection and user-provided details.

#### Example

```bash
curl -N -X POST "http://127.0.0.1:8000/api/diagnose/by_name_image/stream" \
  -F "image=@leaf.jpg;type=image/jpeg" \
  -F "details=Explain treatment options."
```

### 6. Streaming Disease Details Diagnosis

```http
POST /api/diagnose/by_name/stream
```

Streams a text-only RAG answer.

#### Example

```bash
curl -N -X POST "http://127.0.0.1:8000/api/diagnose/by_name/stream" \
  -F "details=What are preventive measures for wheat rust?"
```

## Data Ingestion

The project includes a PDF ingestion script that reads wheat disease reference documents, extracts text, applies OCR when needed, and stores embeddings in ChromaDB.

```bash
python -m services.injest
```

Raw PDFs are expected under:

```text
data/raw/wheat/
```

Processed vector data is stored under:

```text
data/processed/
```

## Future Improvements

The following items are planned or candidates for future production hardening:

| Improvement | Status |
| --- | --- |
| Plant.id API integration for stronger disease classification | Planned |
| Streaming response UX and production hardening | Partially implemented / Planned |
| Docker deployment workflow | Planned |
| AWS or Oracle Cloud deployment | Planned |
| Authentication and role-based access | Planned |
| Frontend dashboard for farmers and agronomists | Planned |
| Multi-language support for farmer-friendly responses | Planned |
| Mobile application | Planned |
| Better dedicated wheat disease classification model | Planned |
| Structured response models and stronger API validation | Planned |
| Model latency optimization and caching strategy | Planned |

## Contributing

Contributions are welcome. To contribute:

1. Fork the repository.
2. Create a feature branch.
3. Make focused, well-tested changes.
4. Open a pull request with a clear description of the problem and solution.

Please keep changes aligned with the current architecture and avoid introducing new frameworks without discussion.

## License

License information has not been finalized yet.

This project currently uses a **TBD** license status. Add an open-source license before public production use.

## Author

**Abdullah Butt**

AI Engineer and Python Developer building applied AI systems for agriculture, retrieval-augmented generation, and intelligent decision support.
