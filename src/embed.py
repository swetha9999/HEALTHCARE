from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from load import load_and_chunk_pdf
def build_vector_db():
    chunks=load_and_chunk_pdf()
    embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_db = FAISS.from_documents(chunks,embedder)
    vector_db.save_local("faiss_index")
    return vector_db
if __name__ =="__main__":
    db = build_vector_db()
