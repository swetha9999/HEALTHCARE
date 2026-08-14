from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import asyncio

# 1. Request & Response Models
class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str

# 2. Global Pipeline References
retriever = None
rag_chain = None
db = None

# FAISS L2 distance range is typically between 1.0 and 2.5.
# Setting THRESHOLD = 2.5 avoids prematurely filtering out valid contexts.
THRESHOLD = 2.5  

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# 3. Modern FastAPI Lifespan Handler
@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever, rag_chain, db

    print("Loading Embeddings and FAISS Index...")
    embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.load_local('faiss_index', embedder, allow_dangerous_deserialization=True)
    retriever = db.as_retriever(search_kwargs={"k": 3})

    print("Loading LLM Pipeline...")
    QWEN_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

    # Explicit local loading to prevent remote authentication errors
    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        QWEN_MODEL_ID
    )

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=128,
        do_sample=False,  # Deterministic generation
        return_full_text=False
    )

    llm = HuggingFacePipeline(pipeline=pipe)

    # Qwen ChatML system prompt structure tuned for local 0.5B models
    qwen_template = (
        "<|im_start|>system\n"
        "You are a helpful assistant. Use the provided context to answer the question directly and concisely. "
        "If the answer cannot be found in the context, reply 'I dont know'.\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Context:\n{context}\n\nQuestion: {input}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    prompt = PromptTemplate(
        template=qwen_template,
        input_variables=["context", "input"]
    )

    # LCEL Pipeline Definition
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

    yield

# 4. Initialize FastAPI App
app = FastAPI(
    title="RAG Query Service",
    description="FastAPI service for querying local FAISS vector database using Qwen",
    version="1.0",
    lifespan=lifespan
)

# 5. API Routes
@app.get("/")
def read_root():
    return {"message": "RAG API is running successfully!"}

@app.post("/query", response_model=QueryResponse)
async def handle_query(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # Step A: Perform Distance Threshold Check off the main thread
    result = await asyncio.to_thread(db.similarity_search_with_score, request.question, k=1)
    
    if result:
        top_doc, distance = result[0]
        print(f"\n[DEBUG] Question: {request.question!r}")
        print(f"[DEBUG] FAISS Distance Score: {distance:.4f} (Threshold Limit: {THRESHOLD})")
    else:
        print("[DEBUG] No matching document found in FAISS index.")
        return QueryResponse(answer="I dont know")

    # If the closest context is too far vector-wise, reject
    if distance > THRESHOLD:
        print(f"[DEBUG] Distance score exceeds threshold ({THRESHOLD}). Returning 'I dont know'.")
        return QueryResponse(answer="I dont know")

    # Step B: Fetch and log retrieved docs for inspection
    docs = await asyncio.to_thread(retriever.invoke, request.question)
    retrieved_context = format_docs(docs)
    
    print("\n--- [DEBUG] RETRIEVED FAISS CONTEXT ---")
    print(retrieved_context if retrieved_context else "[EMPTY CONTEXT]")
    print("---------------------------------------\n")

    if not retrieved_context.strip():
        return QueryResponse(answer="I dont know")

    # Step C: Invoke Model Chain
    raw_answer = await asyncio.to_thread(rag_chain.invoke, request.question)
    print(f"[DEBUG] Raw Model Response: {raw_answer!r}")

    # Step D: Post-process text cleanup
    clean_answer = raw_answer.strip().lstrip("?").strip()
    lines = [line.strip() for line in clean_answer.split('\n') if line.strip() and line.strip() != "?"]
    final_answer = lines[0] if lines else "I dont know"

    return QueryResponse(answer=final_answer)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)