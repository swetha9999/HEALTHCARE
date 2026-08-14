from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain.chains import RetrievalQA
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

def query_vector_db(question: str):
    # Load FAISS index
    embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.load_local("faiss_index", embedder, allow_dangerous_deserialization=True)
    retriever = db.as_retriever(search_kwargs={"k": 3})

    # Load model locally (no Hugging Face token needed)
    model_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    pipe = pipeline("text2text-generation", model=model, tokenizer=tokenizer, max_new_tokens=128)
    llm = HuggingFacePipeline(pipeline=pipe)

    # Prompt template
    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template="""You are a confident assistant.
        Always provide the most relevant and direct answer
        based strictly on the retrieved context: {context}

        Question: {question}
        Answer:"""
    )

    # RetrievalQA chain
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt_template}
    )

    return qa.run(question)

if __name__ == "__main__":
    q = input("Ask your question: ")
    answer = query_vector_db(q)
    print("\nAnswer:", answer)
