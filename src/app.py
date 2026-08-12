from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 1. Define Request & Response Schemas
class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str

# 2. Global variables to hold loaded models
retriever = None
rag_chain = None
db = None
THRESHOLD = 1.2

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# 3. Modern Lifespan Handler (Replaces @app.on_event("startup"))
@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever, rag_chain, db
    
    print("Loading Embeddings and FAISS Index...")
    embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.load_local('faiss_index', embedder, allow_dangerous_deserialization=True)
    retriever = db.as_retriever(search_kwargs={"k": 3})

    print("Loading LLM Pipeline...")
    llm = HuggingFacePipeline.from_model_id(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        task="text-generation",
        pipeline_kwargs={
            "max_new_tokens": 64,
            "temperature": 0.01,
            "return_full_text": False
        }
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the question directly using ONLY the provided context. Do NOT repeat the question, do NOT output extra symbols, question marks, or preamble. If the answer is not present, reply 'I dont know'."),
        ("user", "Context:\n{context}\n\nQuestion: {input}\n\nAnswer:")
    ])

    # LCEL Pipeline
    rag_chain = (
        {
            "context": retriever | format_docs,
            "input": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    print("Application Ready!")
    
    yield  # Runs the application while active

# 4. Initialize FastAPI App with Lifespan
app = FastAPI(
    title="RAG Query Service",
    description="FastAPI service for querying local FAISS vector database using Qwen",
    version="1.0",
    lifespan=lifespan
)

# 5. Define API Endpoints
@app.get("/")
def read_root():
    return {"message": "RAG API is running successfully!"}

@app.post("/query", response_model=QueryResponse)
def handle_query(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # Distance Threshold Check
    result = db.similarity_search_with_score(request.question, k=1)
    if not result or result[0][1] > THRESHOLD:
        return QueryResponse(answer="I dont know")

    # Run Pipeline
    raw_answer = rag_chain.invoke(request.question)
    
    # Post-processing to return clean text line
    clean_answer = raw_answer.strip().lstrip("?").strip()
    lines = [line.strip() for line in clean_answer.split('\n') if line.strip() and line.strip() != "?"]
    final_answer = lines[0] if lines else "I dont know"

    return QueryResponse(answer=final_answer)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)