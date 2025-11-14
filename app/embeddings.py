# app/embeddings.py
import os
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS

def create_vector_store(chunks, save_path="vector_store/faiss_index"):
    """
    Create FAISS vector store from chunks and save to disk.
    """
    embeddings = OpenAIEmbeddings(openai_api_key=os.environ.get("OPENAI_API_KEY"))
    vector_store = FAISS.from_texts(chunks, embeddings)
    
    # Save FAISS store
    os.makedirs("vector_store", exist_ok=True)
    vector_store.save_local(save_path)
    print(f"Vector store saved to {save_path}")
    return vector_store

def load_vector_store(save_path="vector_store/faiss_index"):
    """
    Load FAISS vector store from disk.
    """
    embeddings = OpenAIEmbeddings(openai_api_key=os.environ.get("OPENAI_API_KEY"))
    vector_store = FAISS.load_local(save_path, embeddings)
    print(f"Vector store loaded from {save_path}")
    return vector_store
