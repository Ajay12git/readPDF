# app/pdf_loader.py
import os
from PyPDF2 import PdfReader

def load_pdfs(pdf_folder="docs"):
    """
    Load all PDFs from the folder and return as list of text strings.
    """
    texts = []
    for file_name in os.listdir(pdf_folder):
        if file_name.endswith(".pdf"):
            pdf_path = os.path.join(pdf_folder, file_name)
            reader = PdfReader(pdf_path)
            pdf_text = ""
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    pdf_text += text + "\n"
            texts.append(pdf_text)
    print(f"Loaded {len(texts)} PDF documents.")
    return texts
