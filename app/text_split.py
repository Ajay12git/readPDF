# app/text_split.py
from langchain.text_splitter import RecursiveCharacterTextSplitter

def split_texts(texts, chunk_size=500, chunk_overlap=50):
    """
    Split large texts into smaller chunks for embeddings.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    all_chunks = []
    for text in texts:
        chunks = splitter.split_text(text)
        all_chunks.extend(chunks)
    print(f"Split texts into {len(all_chunks)} chunks.")
    return all_chunks
