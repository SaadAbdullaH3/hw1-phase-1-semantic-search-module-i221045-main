# Semantic Search Module (Phase 1) - Report

**Course:** CS – 4015 Agentic AI  
**Homework:** I (Phase I)  
**Date:** 2026-02-11

---

## 1. Project Overview
The goal of this project was to build the **backend memory system** and **GUI** for an AI Research Assistant. The system is designed to ingest academic documents, generate semantic embeddings, and store them in a vector database for efficient retrieval. This Phase 1 implementation focuses on the "Semantic Search Module".

## 2. System Architecture & Implementation

### 2.1 GUI-Based Application
A User Interface was developed using **Streamlit**, providing the following features:
- **Data Selection**: Users can upload multiple PDF or text files.
- **Configuration**: Dropdown menus to select:
    - Embedding Model (e.g., `all-MiniLM-L6-v2`, `all-mpnet-base-v2`)
    - Vector Database (`FAISS`, `Chroma`)
- **Ingestion Pipeline**: A "Process" button triggers the document loading, splitting, embedding, and indexing workflow.
- **Search Interface**: A query input box and a slider to select `top-k` results.
- **Results Display**: Retrieved documents are displayed with their content and metadata (source file).

### 2.2 Backend Logic
The backend leverages **LangChain** and **HuggingFace** libraries:
1.  **Document Loading**: `PyPDFLoader` and `TextLoader` are used to extract text.
2.  **Text Splitting**: `RecursiveCharacterTextSplitter` chunks documents (default chunk size: 1000, overlap: 200) to ensure context preservation and fit within embedding model context windows.
3.  **Embeddings**: `HuggingFaceEmbeddings` initializes the selected model (running on CPU/GPU).
4.  **Vector Store**:
    - **FAISS**: A library for efficient similarity search of dense vectors.
    - **Chroma**: An open-source embedding database.

## 3. Retrieval Evaluation & Analysis

### 3.1 Experimental Setup
- **Dataset**: A set of dummy text documents covering AI topics (Machine Learning, NLP, Computer Vision).
- **Queries tested**:
    - "What is deep learning?"
    - "Explain computer vision."
    - "Define AI."

### 3.2 Observations

#### **Embedding Models**
- **all-MiniLM-L6-v2**:
    - *Speed*: Very fast ingestion and retrieval.
    - *Quality*: Good for general semantic matching. Accurately retrieved "Deep learning uses neural networks" for the query "What is deep learning?".
- **paraphrase-MiniLM-L6-v2**:
    - *Speed*: Similar to `all-MiniLM-L6-v2`.
    - *Quality*: Comparable results, slightly better at handling paraphrased queries.

#### **Vector Databases**
- **FAISS**:
    - *Performance*: Extremely fast lookup. Ideal for local, in-memory usage or file-based persistence.
    - *Usability*: Simple to set up and save locally.
- **Chroma**:
    - *Performance*: Robust and scalable.
    - *Usability*: Provides more structured metadata filtering capabilities out-of-the-box (though basic similarity search was similar to FAISS in this scale).

### 3.3 Limitations & Future Work
- **PDF Parsing**: Complex PDFs with tables/images might need advanced OCR (e.g., `unstructured` library).
- **Persistence**: Currently, persistence is handled per session or simple local files. A persistent server setup would be needed for production.
- **Scalability**: For very large datasets, an async ingestion pipeline would be better than the current synchronous Streamlit workflow.

## 4. Conclusion
Phase 1 successfully implemented a functional Semantic Search Module. The system allows dynamic dataset loading, model selection, and effective semantic retrieval. The integration of Streamlit with LangChain proved to be a powerful combination for rapid prototyping of AI agents.
