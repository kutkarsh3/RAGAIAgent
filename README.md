# RAG AI Agent – Document Question Answering System

## Overview

RAGAIAgent is a Python-based Retrieval-Augmented Generation (RAG) application that allows users to ask questions about information contained in PDF documents.

The application retrieves relevant information from uploaded or configured documents using vector similarity search and uses a Large Language Model (LLM) to generate context-aware responses.

The project combines LangChain, Groq, Hugging Face Embeddings and ChromaDB to build an AI-powered document question-answering system.

## Key Features

- **PDF Document Processing:** Extracts text from PDF documents.
- **Text Chunking:** Splits large documents into smaller, manageable chunks for efficient retrieval.
- **Text Embeddings:** Converts document chunks into numerical vector representations using Hugging Face Embeddings.
- **Vector Database:** Stores and retrieves document embeddings using ChromaDB.
- **Semantic Search:** Retrieves relevant document sections based on the meaning of user queries.
- **LLM Integration:** Uses Groq-hosted Large Language Models to generate responses based on retrieved context.
- **Context-Aware Responses:** Provides answers grounded in information retrieved from the documents.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | LLM application development and orchestration |
| Groq | LLM inference |
| Hugging Face | Text embedding generation |
| ChromaDB | Vector database |
| PyPDFLoader | PDF document loading |
| RecursiveCharacterTextSplitter | Text chunking |

## RAG Architecture

The application follows a Retrieval-Augmented Generation workflow.

### 1. Document Ingestion
- Loads PDF documents using PyPDFLoader.
- Extracts text from the documents.
- Splits the extracted text into smaller chunks using RecursiveCharacterTextSplitter.

### 2. Embedding Generation
- Converts text chunks into vector embeddings using Hugging Face Embeddings.
- Captures the semantic meaning of the document content.

### 3. Vector Storage
- Stores the generated embeddings in ChromaDB.
- Maintains document content and associated metadata for retrieval.

### 4. Query Processing
- Accepts a question from the user.
- Converts the question into an embedding.
- Performs semantic similarity search against ChromaDB.
- Retrieves the most relevant document chunks.

### 5. Response Generation
- Passes the retrieved context and user question to the Groq LLM.
- Generates a natural-language response based on the retrieved information.

## Architecture Flow

PDF Documents → Text Extraction → Text Chunking → Embedding Generation → ChromaDB Vector Storage

User Query → Query Embedding → Similarity Search → Relevant Context Retrieval → Groq LLM → AI-Generated Response

## Project Structure

```text
RAGAIAgent/
│
├── documents/
│   ├── AI.pdf
│   └── BNSSG_CCG_Annual_Leave_and_Other_Leave_Policy_2019.pdf
│
├── AIRun.py
├── requirements.txt
├── README.md
└── .gitignore


*Note: The ChromaDB database is generated locally and should not be committed to GitHub.*

## Installation and Setup

### Prerequisites
- Python 3.10 or later (subject to package compatibility)
- Git
- Groq API Key

### 1. Clone the Repository

```bash
git clone https://github.com/kutkarsh3/RAGAIAgent.git

cd RAGAIAgent
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
```

Activate the environment:

**Mac/Linux:**
```bash
source .venv/bin/activate
```

**Windows:**
```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root directory:

```env
GROQ_API_KEY=your_groq_api_key
```

Never upload your actual API key or `.env` file to GitHub.

### 5. Run the Application

```bash
python AIRun.py
```

## Future Enhancements

- Support for multiple document formats such as DOCX and TXT.
- Conversational memory for maintaining previous interactions.
- Source citations and document references in generated answers.
- Web-based user interface using Streamlit.
- Advanced agent capabilities using LangGraph.
- Improved document retrieval through metadata filtering and reranking.

## Learning Objectives

This project demonstrates practical implementation of:

- Retrieval-Augmented Generation (RAG).
- Large Language Model integration.
- Vector databases and semantic search.
- Embeddings and similarity search.
- LangChain-based AI application development.
- Document processing and knowledge retrieval.
- Python-based AI application architecture.

## Author
**Kumar Utkarsh**
GitHub: https://github.com/kutkarsh3
