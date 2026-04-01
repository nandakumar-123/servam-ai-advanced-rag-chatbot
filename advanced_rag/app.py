"""
Streamlit UI for the Servam AI Assistant.
- Company branding.
- Optimized for 4GB RAM.
"""

import os
import streamlit as st
from dotenv import load_dotenv
from rag_pipeline import RAGChatbot

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Servam AI Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Professional Light Theme)
st.markdown("""
    <style>
    .main { background-color: #ffffff; color: #1e293b !important; }
    .stChatInput { border-radius: 20px; border: 1px solid #e2e8f0; background-color: #f8fafc; }
    .sidebar .sidebar-content { background-image: linear-gradient(#f8fafc, #ffffff); border-right: 1px solid #e2e8f0; }
    .stBadge { background: linear-gradient(90deg, #3b82f6, #2563eb); color: white; border-radius: 6px; padding: 3px 10px; font-size: 11px; font-weight: 600; }
    .stChatMessage { background-color: #f1f5f9; border-radius: 12px; border: 1px solid #e2e8f0; color: #1e293b !important; }
    .stChatMessage p { color: #1e293b !important; font-size: 16px; }
    .stButton>button { background: linear-gradient(135deg, #3b82f6, #1d4ed8); color: white !important; border: none; border-radius: 8px; transition: 0.3s; width: 100%; }
    .stButton>button:hover { transform: translateY(-1px); box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3); }
    /* Fixing default Streamlit text colors for light mode */
    h1, h2, h3, h4, .stMarkdown, .stCaption { color: #1e293b !important; }
    </style>
""", unsafe_allow_html=True)

# Low-memory optimization: Cache the RAGChatbot instance
@st.cache_resource
def get_official_servam_bot():
    try:
        # Check if chroma_db exists
        chroma_path = os.getenv("CHROMA_DB_PATH", "advanced_rag/chroma_db")
        if not os.path.exists(chroma_path):
            return None
        return RAGChatbot()
    except Exception as e:
        st.error(f"Failed to initialize Servam AI Assistant: {e}")
        return None

# Sidebar Content
with st.sidebar:
    st.image("https://via.placeholder.com/150x50/3b82f6/ffffff?text=SERVAM+AI", width="stretch")
    st.title("🛡️ Servam AI Knowledge Hub")
    st.caption("Official Company Knowledge Assistant")
    st.divider()

    # Status Check
    chroma_path = os.getenv("CHROMA_DB_PATH", "advanced_rag/chroma_db")
    if os.path.exists(chroma_path):
        st.success("✅ Records Verified")
    else:
        st.warning("⚠️ Knowledge base not initialized.")

    # Branding & Settings
    st.markdown(f"**🏢 Company**: `{os.getenv('COMPANY_NAME', 'Servam AI')}`")
    st.markdown(f"**🤖 AI Model**: `Cerebras ({os.getenv('CEREBRAS_MODEL', 'Llama3')})`")
    
    st.markdown("### 📊 Features")
    st.markdown("<span class='stBadge'>Strict Context Only</span>", unsafe_allow_html=True)
    st.markdown("<span class='stBadge'>Table Formatting</span>", unsafe_allow_html=True)
    st.markdown("<span class='stBadge'>Low-RAM Mode</span>", unsafe_allow_html=True)
    
    st.divider()
    use_web_search = st.toggle("🌐 Enable Web Search", value=False, help="Search the live web for Servam AI updates (Servam restricted)")

    st.divider()

    if st.button("🗑️ Reset Chat", width="stretch"):
        st.session_state.messages = []
        bot = get_official_servam_bot()
        if bot:
            bot.memory.reset()
        st.rerun()

    with st.expander("📁 Data Management"):
        st.write("1. Place company PDFs in `advanced_rag/data/`.")
        st.write("2. Run `python advanced_rag/ingest.py`.")
        st.write("3. Restart this assistant.")

# Main Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show past messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["role"] == "assistant":
            with st.expander("📎 Official Records Cited"):
                for src in message["sources"]:
                    st.write(f"- {src}")

# Main Logic
bot = get_official_servam_bot()

if bot is None:
    st.info("👋 Welcome to **Servam AI Assistant**. Please initialize the knowledge base by running `python advanced_rag/ingest.py` to start.")
else:
    query = st.chat_input("Ask a question about Servam AI records...")

    if query:
        with st.chat_message("user"):
            st.markdown(query)
        st.session_state.messages.append({"role": "user", "content": query})

        with st.chat_message("assistant"):
            with st.spinner("🔍 Consulting official records..." if not use_web_search else "🔍 Searching web + records..."):
                try:
                    answer, sources = bot.chat(query, use_web_search=use_web_search)
                    st.markdown(answer)
                    if sources:
                        with st.expander("📎 Official Records Cited"):
                            for src in sources:
                                st.write(f"- {src}")
                    
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })
                except Exception as e:
                    st.warning(f"Connection issue: {e}")

# Footer
st.markdown(
    "<br><hr><center><small>© 2026 Servam AI | Official Internal Assistant | Model: " + os.getenv("CEREBRAS_MODEL", "Llama3") + "</small></center>", 
    unsafe_allow_html=True
)
