
import os
from pypdf import PdfReader

def load_pdf(file_path):
    reader = PdfReader(file_path)
    pages = []

    for page_num, page in enumerate(reader.pages):
        text = page.extract_text()

        if text:
            pages.append({
                "text": text,
                "page": page_num + 1,
                "source": os.path.basename(file_path)
            })

    return pages
