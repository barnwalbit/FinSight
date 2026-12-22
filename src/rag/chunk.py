from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_documents(pages):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = []

    for page in pages:
        texts = splitter.split_text(page["text"])

        for text in texts:
            chunks.append({
                "text": text,
                "page": page["page"],
                "source": page["source"]
            })

    return chunks
