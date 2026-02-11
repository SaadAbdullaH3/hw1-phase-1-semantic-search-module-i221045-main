import os

# Create directories if they don't exist
os.makedirs("data", exist_ok=True)
os.makedirs("Vector_Store", exist_ok=True)

DATA_DIR = "data"
VECTOR_STORE_DIR = "Vector_Store"

EMBEDDING_MODELS = [
    "all-MiniLM-L6-v2",
    "all-mpnet-base-v2",
    "paraphrase-MiniLM-L6-v2"
]

VECTOR_STORES = [
    "FAISS",
    "Chroma"
]
