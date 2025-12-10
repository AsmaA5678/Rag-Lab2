# ui_streamlit.py
import streamlit as st
import requests

st.set_page_config(
    page_title="RAG IPCC Climate Q&A",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 RAG Demo — IPCC AR6 Climate Reports")
st.markdown("Ask questions about climate science based on official IPCC AR6 reports")

# API endpoint
API_URL = "http://localhost:8000/ask"

# Input section
st.markdown("---")
question = st.text_input(
    "Ask a question about the IPCC reports:",
    placeholder="e.g., What are the main causes of climate change?"
)

col1, col2 = st.columns([1, 5])
with col1:
    ask_button = st.button("🔍 Ask", type="primary")

if ask_button and question:
    with st.spinner("Searching IPCC documents and generating answer..."):
        try:
            # Make API request
            response = requests.post(
                API_URL,
                json={"question": question},
                timeout=60
            )
            
            if response.ok:
                data = response.json()
                
                # Display answer
                st.markdown("---")
                st.subheader("📝 Answer")
                st.markdown(data["answer"])
                
                # Display sources
                st.markdown("---")
                st.subheader("📚 Sources")
                
                sources = data.get("sources", [])
                if sources:
                    for i, source in enumerate(sources, 1):
                        with st.expander(f"Source {i} - {source['metadata'].get('source', 'Unknown')}"):
                            st.markdown(f"**Page:** {source['metadata'].get('page', 'N/A')}")
                            st.text(source["content"])
                else:
                    st.info("No sources returned")
            else:
                st.error(f"API Error: {response.status_code}")
                st.text(response.text)
                
        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot connect to API. Make sure the FastAPI backend is running!")
            st.code("uvicorn app:app --reload --port 8000")
        except Exception as e:
            st.error(f"Error: {str(e)}")

elif ask_button:
    st.warning("Please enter a question first!")

# Sidebar with info
with st.sidebar:
    st.header("About")
    st.markdown("""
    This RAG (Retrieval-Augmented Generation) application uses:
    
    - **LLM**: Llama 3.1 (via Ollama)
    - **Embeddings**: nomic-embed-text
    - **Vector DB**: Chroma
    - **Framework**: LangChain
    - **Data**: IPCC AR6 Reports
    
    ---
    
    **Sample Questions:**
    - What are the main causes of climate change?
    - What is the current global temperature increase?
    - What are the projected impacts of 2°C warming?
    - What mitigation strategies does the IPCC recommend?
    """)
    
    st.markdown("---")
    st.markdown("**Status**")
    
    # Check API status
    try:
        response = requests.get("http://localhost:8000/", timeout=2)
        if response.ok:
            st.success("✓ API Connected")
        else:
            st.error("✗ API Error")
    except:
        st.error("✗ API Not Running")