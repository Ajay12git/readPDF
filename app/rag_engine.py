# app/rag_engine.py
import os
from langchain.llms import OpenAI

def answer_query(vector_store, query, k=3):
    """
    Retrieve top-k relevant chunks and ask LLM for answer.
    """
    relevant_docs = vector_store.similarity_search(query, k=k)
    context = "\n".join([doc.page_content for doc in relevant_docs])
    
    llm = OpenAI(temperature=0, openai_api_key=os.environ.get("OPENAI_API_KEY"))
    response = llm(f"Answer the question based on the following context:\n{context}\n\nQuestion: {query}")
    return response
