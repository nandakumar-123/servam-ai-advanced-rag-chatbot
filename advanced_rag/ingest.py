"""
Native Ingestion Pipeline using LlamaIndex only.
- Bypasses LangChain completely.
- Optimized for 4GB RAM by processing one file at a time.
"""

import os
from dotenv import load_dotenv
import chromadb
from llama_index.core import VectorStoreIndex, StorageContext, Document as LlamaDocument
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.node_parser import SentenceSplitter

from parsers.doc_router import DocRouter
from utils.helpers import get_all_files

def main():
    load_dotenv()
    
    # Config from .env
    data_folder = os.getenv("DATA_FOLDER", "./data")
    chroma_path = os.getenv("CHROMA_DB_PATH", "./chroma_db")
    chunk_size = int(os.getenv("CHUNK_SIZE", 512))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", 50))
    embed_model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    print(f"🚀 Starting Native LlamaIndex Ingestion Pipeline...")
    
    # 1. Initialize Components
    embed_model = HuggingFaceEmbedding(model_name=embed_model_name)
    
    db = chromadb.PersistentClient(path=chroma_path)
    chroma_collection = db.get_or_create_collection("rag_collection")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    doc_router = DocRouter()
    node_parser = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    
    files = get_all_files(data_folder, [".pdf"])
    
    if not files:
        print("⚠️ No PDF documents found in data folder.")
        return

    all_docs = []
    
    # 2. Process Files one by one
    for file_path in files:
        print(f"📄 Processing: {os.path.basename(file_path)}...")
        # DocRouter already returns list of LlamaIndex Document objects
        docs = doc_router.process_pdf(file_path)
        all_docs.extend(docs)

    # 3. Build Vector Index
    print(f"🧠 Indexing {len(all_docs)} elements into ChromaDB...")
    index = VectorStoreIndex.from_documents(
        all_docs, 
        storage_context=storage_context, 
        embed_model=embed_model,
        transformations=[node_parser],
        show_progress=True
    )
    
    print("\n✅ Ingestion Successful!")
    print("-" * 30)
    print(f"Total files: {len(files)}")
    print(f"Total elements: {len(all_docs)}")
    print("-" * 30)
    print(f"Next step: streamlit run advanced_rag/app.py")

if __name__ == "__main__":
    main()
