import streamlit as st
import os
import shutil
from typing import List

# Internal imports
import config
import utils

# Page Configuration
st.set_page_config(
    page_title="AI Research Assistant - Phase 1",
    page_icon="🤖",
    layout="wide"
)

def main():
    st.title("📚 Semantic Search Module (Phase 1)")
    st.markdown("---")

    # --- Sidebar: Configuration & Ingestion ---
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # 1. Data Selection
        st.subheader("1. Data Selection")
        uploaded_files = st.file_uploader(
            "Upload Documents (PDF/TXT)", 
            type=["pdf", "txt"], 
            accept_multiple_files=True
        )
        
        if uploaded_files:
            st.info(f"{len(uploaded_files)} files selected.")
            total_size_mb = sum([file.size for file in uploaded_files]) / (1024 * 1024)
            st.caption(f"Total Size: {total_size_mb:.2f} MB")

        # 2. Model & Vector Store
        st.subheader("2. Settings")
        selected_model = st.selectbox("Embedding Model", config.EMBEDDING_MODELS)
        selected_store = st.selectbox("Vector Database", config.VECTOR_STORES)
        
        # Process Button
        if st.button("🚀 Process & Ingest Documents"):
            if not uploaded_files:
                st.warning("Please upload documents first!")
            else:
                with st.spinner("Processing documents..."):
                    # 1. Save uploaded files to temp
                    temp_paths = []
                    for uploaded_file in uploaded_files:
                        # Save to disk first (LangChain loaders usually need file paths)
                        # We can save to 'data' dir temporarily
                        file_path = os.path.join(config.DATA_DIR, uploaded_file.name)
                        with open(file_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        temp_paths.append(file_path)
                    
                    # 2. Load Documents
                    st.text("Loading documents...")
                    docs = utils.load_documents(temp_paths)
                    st.write(f"Loaded {len(docs)} document objects.")
                    
                    if not docs:
                        st.error("No text could be extracted.")
                        st.stop()
                        
                    # 3. Split Text
                    st.text("Splitting text...")
                    chunks = utils.split_text(docs)
                    st.write(f"Created {len(chunks)} text chunks.")
                    
                    # 4. Initialize Embeddings
                    st.text(f"Initializing {selected_model}...")
                    try:
                        embeddings = utils.get_embeddings(selected_model)
                    except Exception as e:
                        st.error(f"Failed to load embedding model: {e}")
                        st.stop()

                    # 5. Create Vector Store
                    st.text(f"Creating {selected_store} Vector Store...")
                    try:
                        # Ensure we have a clean directory for persistence if needed
                        persist_dir = os.path.join(config.VECTOR_STORE_DIR, f"{selected_store}_{selected_model}")
                        
                        # Chroma needs a directory, FAISS can just save file
                        # For simplicity, we create a fresh one each time or handle appropriately
                        if os.path.exists(persist_dir):
                            shutil.rmtree(persist_dir)
                        os.makedirs(persist_dir, exist_ok=True)
                        
                        vector_store = utils.create_vector_store(
                            chunks, 
                            embeddings, 
                            store_type=selected_store,
                            persist_directory=persist_dir
                        )
                        
                        # Store in session state
                        st.session_state['vector_store'] = vector_store
                        st.session_state['store_type'] = selected_store
                        st.session_state['model_name'] = selected_model
                        
                        st.success("✅ Ingestion Complete!")
                        
                    except Exception as e:
                        st.error(f"Failed to create vector store: {e}")

    # --- Main Area: Semantic Search ---
    st.header("🔍 Semantic Retrieval")
    
    if 'vector_store' not in st.session_state:
        st.info("👈 Please configure and process documents in the sidebar to start searching.")
    else:
        # Search Interface
        col1, col2 = st.columns([3, 1])
        with col1:
            query = st.text_input("Enter your query:", placeholder="e.g., What are the main findings?")
        with col2:
            k = st.slider("Top-k Results", min_value=1, max_value=10, value=3)
            
        if query:
            with st.spinner("Searching..."):
                try:
                    vector_store = st.session_state['vector_store']
                    store_type = st.session_state['store_type']
                    
                    # Perform search
                    # Different Vector Stores might have slightly different APIs in LangChain, 
                    # but similarity_search is standard.
                    results = vector_store.similarity_search(query, k=k)
                    
                    st.subheader(f"Top {k} Results")
                    for i, doc in enumerate(results):
                        with st.expander(f"Result {i+1} (Source: {doc.metadata.get('source', 'Unknown')})"):
                            st.markdown(f"**Content:**\n{doc.page_content}")
                            st.json(doc.metadata)
                            
                except Exception as e:
                    st.error(f"Error during search: {e}")

if __name__ == "__main__":
    main()
