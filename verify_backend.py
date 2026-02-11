import os
import shutil
from app import utils, config

def create_dummy_data():
    os.makedirs(config.DATA_DIR, exist_ok=True)
    
    docs = {
        "doc1.txt": "Artificial Intelligence is the simulation of human intelligence processes by machines.",
        "doc2.txt": "Machine earning is a subset of AI that involves training algorithms to learn from data.",
        "doc3.txt": "Deep learning uses neural networks with many layers to analyze various factors of data.",
        "doc4.txt": "Natural Language Processing (NLP) gives computers the ability to understand text and spoken words.",
        "doc5.txt": "Computer vision is a field of AI that enables computers to derive meaningful information from visual inputs."
    }
    
    for filename, content in docs.items():
        with open(os.path.join(config.DATA_DIR, filename), "w", encoding="utf-8") as f:
            f.write(content)
            
    return [os.path.join(config.DATA_DIR, f) for f in docs.keys()]

def test_backend():
    print("1. Creating dummy data...")
    file_paths = create_dummy_data()
    print(f"   Created {len(file_paths)} files.")
    
    print("2. Loading documents...")
    docs = utils.load_documents(file_paths)
    print(f"   Loaded {len(docs)} documents.")
    
    print("3. Splitting text...")
    chunks = utils.split_text(docs)
    print(f"   Split into {len(chunks)} chunks.")
    
    print("4. Initializing embeddings (using all-MiniLM-L6-v2)...")
    embeddings = utils.get_embeddings("all-MiniLM-L6-v2")
    
    # Test FAISS
    print("5. Testing FAISS Vector Store...")
    try:
        faiss_store = utils.create_vector_store(chunks, embeddings, store_type="FAISS")
        results = faiss_store.similarity_search("neural networks", k=1)
        print(f"   FAISS Search Result: {results[0].page_content}")
        assert "Deep learning" in results[0].page_content
        print("   FAISS Test Passed ✅")
    except Exception as e:
        print(f"   FAISS Test Failed ❌: {e}")

    # Test Chroma
    print("6. Testing Chroma Vector Store...")
    try:
        chroma_store = utils.create_vector_store(chunks, embeddings, store_type="Chroma")
        results = chroma_store.similarity_search("visual inputs", k=1)
        print(f"   Chroma Search Result: {results[0].page_content}")
        assert "Computer vision" in results[0].page_content
        print("   Chroma Test Passed ✅")
    except Exception as e:
        print(f"   Chroma Test Failed ❌: {e}")

    print("\nBackend Verification Complete.")

if __name__ == "__main__":
    test_backend()
