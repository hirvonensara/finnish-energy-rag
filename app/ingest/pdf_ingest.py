from pathlib import Path
import pdfplumber
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_pdfs(pdf_dir: str) -> List[Dict[str, object]]:
    pages: List[Dict[str, object]] = []

    for pdf_path in Path(pdf_dir).glob("*.pdf"):
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text()
                if text and len(text.strip()) > 50:
                    pages.append({
                        "text": text,
                        "source": pdf_path.name,
                        "page": page_num,
                    })

    return pages

def chunk_pages(pages: List[Dict[str, object]], chunk_size: int, chunk_overlap: int) -> List[Dict[str, object]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks: List[Dict[str, object]] = []

    for page in pages:
        splits = splitter.split_text(page["text"])
        for i, chunk in enumerate(splits):
            chunks.append({
                "text": chunk,
                "source": page["source"],
                "page": page["page"],
                "chunk_id": f"{page['source']}_p{page['page']}_c{i}"
            })
    return chunks


def load_and_chunk_pdfs(
    pdf_dir: str,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
)  -> List[Dict[str, object]]:
    """
    Convenience function: load PDFs and immediately chunk them.
    """
    pages = load_pdfs(pdf_dir)
    return chunk_pages(pages, chunk_size, chunk_overlap)


if __name__ == "__main__":
    chunks = load_and_chunk_pdfs("data/raw")
    print(f"Created {len(chunks)} chunks")
    print(chunks[0]["source"], chunks[0]["page"])
    print(str(chunks[0]["text"])[:500])
