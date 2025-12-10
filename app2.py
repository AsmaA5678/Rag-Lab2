# app.py
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain_core.prompts import PromptTemplate


app = FastAPI(title="RAG IPCC Climate API")

# Initialize embeddings
print("Loading vector database...")
embedding_fn = OllamaEmbeddings(model="nomic-embed-text:latest")

# Load vector database
vectordb = Chroma(
    persist_directory="vectordb",
    embedding_function=embedding_fn
)

# Create retriever
retriever = vectordb.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

# Initialize LLM
print("Initializing language model...")
llm = ChatOllama(model="llama3.1", temperature=0.0)

# Create prompt template
prompt = PromptTemplate.from_template(
    """Use the following context to answer the question. 
If the answer is not in the context, say "I don't know based on the provided documents."

Context:
{context}

Question: {question}

Answer:"""
)

# Create RAG chain
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True,
    chain_type_kwargs={"prompt": prompt}
)

print("✓ RAG system ready!")

# Request model
class QueryIn(BaseModel):
    question: str

# API endpoint
@app.post("/ask")
def ask(q: QueryIn):
    """Ask a question about IPCC climate reports."""
    print(f"\nQuery: {q.question}")
    
    # Run RAG chain
    result = qa({"query": q.question})
    
    # Extract sources
    sources = []
    for doc in result.get("source_documents", []):
        sources.append({
            "content": doc.page_content[:200] + "...",
            "metadata": doc.metadata
        })
    
    return {
        "answer": result["result"],
        "sources": sources
    }

@app.get("/")
def root():
    return {
        "message": "RAG IPCC Climate API",
        "endpoints": {
            "/ask": "POST - Ask questions about IPCC reports",
            "/docs": "GET - API documentation"
        }
    }