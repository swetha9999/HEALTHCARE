from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from pathlib import Path

def load_and_chunk_pdf(folder=None):
    base_dir = Path(__file__).resolve().parent.parent  # points to HEALTH_CARE
    data_dir = base_dir / "data" if folder is None else Path(folder)
    all_docs = []

    for file in os.listdir(data_dir):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(data_dir, file))
            all_docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(all_docs)
    return chunks

if __name__ == "__main__":
    chunks = load_and_chunk_pdf()
    print(f"Total chunks: {len(chunks)}")
    print(chunks[0].page_content[:200])
