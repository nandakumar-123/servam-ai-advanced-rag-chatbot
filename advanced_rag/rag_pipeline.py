"""
Core RAG Pipeline providing chat interface using LlamaIndex natively.
- Personalized for Servam AI.
- Stricter context enforcement (ONLY answers from provided PDFs).
- Optimized for 4GB RAM.
"""

import os
from typing import List, Tuple
from dotenv import load_dotenv
import chromadb

# LlamaIndex Imports
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.cerebras import Cerebras
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.chat_engine import CondensePlusContextChatEngine

from utils.web_search_util import ServamSearch

class RAGChatbot:
    _embed_model = None

    def __init__(self):
        load_dotenv()
        self.chroma_path = os.getenv("CHROMA_DB_PATH", "advanced_rag/chroma_db")
        self.embed_model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self.cerebras_api_key = os.getenv("CEREBRAS_API_KEY")
        self.cerebras_model = os.getenv("CEREBRAS_MODEL", "llama3.1-8b")
        self.top_k = int(os.getenv("TOP_K_RESULTS", 3))
        self.company_name = os.getenv("COMPANY_NAME", "Servam AI")
        self.web_search = ServamSearch()

        # 1. Initialize Embedding
        if RAGChatbot._embed_model is None:
            RAGChatbot._embed_model = HuggingFaceEmbedding(model_name=self.embed_model_name)
        
        # 2. Connect to ChromaDB
        db = chromadb.PersistentClient(path=self.chroma_path)
        chroma_collection = db.get_or_create_collection("rag_collection")
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        
        # 3. Load Index
        self.index = VectorStoreIndex.from_vector_store(
            vector_store, 
            embed_model=RAGChatbot._embed_model
        )

        # 4. Initialize LLM (Cerebras)
        self.llm = Cerebras(
            model=self.cerebras_model,
            api_key=self.cerebras_api_key
        )

        # 5. Setup Memory & Chat Engine
        self.memory = ChatMemoryBuffer.from_defaults(token_limit=1500)
        
        # Personalized System Prompt for Servam AI
        self.chat_engine = self.index.as_chat_engine(
            chat_mode="condense_plus_context",
            memory=self.memory,
            llm=self.llm,
            context_prompt=(
                f"You are the **{self.company_name} Official AI Assistant**. Your soul purpose is to provide information about {self.company_name} based on official records.\n"
                "\n"
                "STRICT SECURITY RULES:\n"
                "1. Answer ONLY from the provided context. If it's not there, say you don't know.\n"
                f"2. You are FORBIDDEN from discussing general law, AI history, or anything related to 'al_law' or 'Table 2' from older datasets.\n"
                "3. If the user asks about a topic not in the {self.company_name} documents, politely refuse.\n"
                "4. When context contains [TABLE]: present it as a clean Markdown table.\n"
                "\n"
                "OFFICIAL {self.company_name} CONTEXT:\n"
                "---------------------\n"
                "{context_str}\n"
                "---------------------\n"
            ),
            similarity_top_k=self.top_k
        )

    def chat(self, user_input: str, use_web_search: bool = False) -> Tuple[str, List[str]]:
        """
        Processes query and returns (answer, sources).
        Ensures STRICT relevance to Servam AI.
        """
        if use_web_search:
            print(f"🌐 Fetching live web data for: {user_input}...")
            web_results = self.web_search.search(user_input)
            web_context = self.web_search.format_results_for_prompt(web_results)
            
            # Inject web context into the engine's next message context
            # We add it as a prefix to the query for the chat engine to see
            enhanced_input = f"{user_input}\n\n[WEB SEARCH RECORDS FOR SERVAM AI]:\n{web_context}"
            response = self.chat_engine.chat(enhanced_input)
        else:
            response = self.chat_engine.chat(user_input)
        
        sources = []
        for node in response.source_nodes:
            meta = node.metadata
            src = f"{meta.get('source', 'Internal Record')} (Page {meta.get('page_number', 'N/A')})"
            sources.append(src)
            
        return response.response, list(set(sources))
