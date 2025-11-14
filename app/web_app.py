# app/web_app.py
import gradio as gr
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import OpenAI
import os
import tempfile

# -----------------------------
# Functions
# -----------------------------
def read_pdfs(uploaded_files):
    """
    Extract text from uploaded PDF files.
    """
    all_texts = []
    for file in uploaded_files:
        reader = PdfReader(file.name)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        all_texts.append(text)
    return all_texts

def create_vector_store_from_pdfs(uploaded_files):
    texts = read_pdfs(uploaded_files)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = []
    for text in texts:
        chunks.extend(splitter.split_text(text))
    
    embeddings = OpenAIEmbeddings(openai_api_key=os.environ.get("OPENAI_API_KEY"))
    vector_store = FAISS.from_texts(chunks, embeddings)
    return vector_store

def rag_answer(vector_store, query):
    relevant_docs = vector_store.similarity_search(query, k=3)
    context = "\n".join([doc.page_content for doc in relevant_docs])
    
    llm = OpenAI(temperature=0, openai_api_key=os.environ.get("OPENAI_API_KEY"))
    response = llm(f"Answer the question based on the following context:\n{context}\n\nQuestion: {query}")
    return response

# -----------------------------
# Gradio Interface
# -----------------------------
def run_rag(uploaded_files, query):
    vector_store = create_vector_store_from_pdfs(uploaded_files)
    answer = rag_answer(vector_store, query)
    return answer

iface = gr.Interface(
    fn=run_rag,
    inputs=[
        gr.File(file_types=[".pdf"], file_types_allow_multiple=True, label="Upload PDFs"),
        gr.Textbox(label="Ask a question")
    ],
    outputs=gr.Textbox(label="Answer"),
    title="PDF RAG Chatbot",
    description="Upload PDF files and ask questions. Answers are generated using GPT-3.5."
)

if __name__ == "__main__":
    iface.launch()
