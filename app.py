# app.py
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate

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
prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that answers questions about climate science based on IPCC reports. Use only the provided context to answer questions. If the answer is not in the context, say 'I don't know based on the provided documents.'"),
    ("user", """Context:
{context}

Question: {question}""")
])

print("✓ RAG system ready!")

# Request model
class QueryIn(BaseModel):
    question: str

# API endpoint
@app.post("/ask")
def ask(q: QueryIn):
    """Ask a question about IPCC climate reports."""
    print(f"\nQuery: {q.question}")
    
    # Retrieve relevant documents
    docs = retriever.get_relevant_documents(q.question)
    
    # Combine context from retrieved documents
    context = "\n\n".join([doc.page_content for doc in docs])
    
    # Format prompt
    messages = prompt_template.format_messages(
        context=context,
        question=q.question
    )
    
    # Get LLM response
    response = llm.invoke(messages)
    
    # Extract sources
    sources = []
    for doc in docs:
        sources.append({
            "content": doc.page_content[:200] + "...",
            "metadata": doc.metadata
        })
    
    return {
        "answer": response.content,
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