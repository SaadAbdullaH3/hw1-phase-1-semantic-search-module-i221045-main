import os
import tempfile
from typing import List, Any

# Document Loaders
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredFileLoader
from langchain_core.documents import Document

# Text Splitting
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embeddings
# from langchain_huggingface import HuggingFaceEmbeddings # This was correct in code but let's be sure
from langchain_huggingface import HuggingFaceEmbeddings

# Vector Stores
from langchain_community.vectorstores import FAISS, Chroma

def save_uploaded_file(uploaded_file) -> str:
    """Save uploaded file to a temporary location and return the path."""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded_file.name}") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            return tmp_file.name
    except Exception as e:
        print(f"Error saving file: {e}")
        return ""

def load_documents(file_paths: List[str]) -> List[Document]:
    """Load documents from a list of file paths."""
    documents = []
    for file_path in file_paths:
        try:
            ext = os.path.splitext(file_path)[1].lower()
            if ext == ".pdf":
                loader = PyPDFLoader(file_path)
            elif ext == ".txt":
                loader = TextLoader(file_path, encoding="utf-8")
            else:
                # Fallback or skip
                continue
            
            docs = loader.load()
            documents.extend(docs)
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
    return documents

def split_text(documents: List[Document], chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Document]:
    """Split documents into chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return text_splitter.split_documents(documents)

def get_embeddings(model_name: str = "all-MiniLM-L6-v2") -> HuggingFaceEmbeddings:
    """Initialize HuggingFace embeddings."""
    try:
        # Use CPU if CUDA is not available, or let the library decide
        embeddings = HuggingFaceEmbeddings(model_name=model_name)
        return embeddings
    except Exception as e:
        print(f"Error initializing embeddings: {e}")
        # Fallback to a default if specific model fails? 
        # For now, let's propagate error or return None
        raise e

def create_vector_store(
    documents: List[Document], 
    embeddings: HuggingFaceEmbeddings, 
    store_type: str = "FAISS",
    persist_directory: str = None
) -> Any:
    """Create and return a vector store."""
    try:
        if store_type == "FAISS":
            vector_store = FAISS.from_documents(documents, embeddings)
            if persist_directory:
                 vector_store.save_local(persist_directory)
            return vector_store
        
        elif store_type == "Chroma":
            # Chroma works a bit differently with persistence
            # For this Phase 1, we might not strictly need persistence across sessions 
            # unless the user wants to "load" an existing DB.
            # But the requirement says "Allow the user to select... Vector database".
            # Let's create an in-memory one for now or persisted if directory provided.
            
            if persist_directory:
                 vector_store = Chroma.from_documents(
                    documents=documents, 
                    embedding=embeddings,
                    persist_directory=persist_directory
                )
            else:
                vector_store = Chroma.from_documents(
                    documents=documents, 
                    embedding=embeddings
                )
            return vector_store
        
        else:
            raise ValueError(f"Unsupported vector store: {store_type}")
            
    except Exception as e:
        print(f"Error creating vector store: {e}")
        raise e
