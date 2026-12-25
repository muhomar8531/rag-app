import argparse, json, re
from pathlib import Path
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "BAAI/bge-small-en-v1.5"

def fixed_chunks(text, size=800, overlap=150):
    step = size - overlap
    return [text[i:i + size] for i in range(0, max(len(text) - overlap, 1), step)]

def paragraph_chunks(text, size=800):
    chunks, current = [], ""
    # split at blank lines or after a line that ends a sentence
    for part in re.split(r"\n\s*\n|(?<=[.:;])\s*\n", text):
        if current and len(current) + len(part) > size:
            chunks.append(current)
            current = ""
        current += part + "\n"
    chunks.append(current)
    # cut any oversized paragraph
    return [c for chunk in chunks for c in fixed_chunks(chunk, size, 0)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunker", choices=["fixed", "paragraph"], default="fixed")
    args = ap.parse_args()
    split = fixed_chunks if args.chunker == "fixed" else paragraph_chunks

    chunks = []
    for pdf in sorted(Path("data").glob("*.pdf")):
    #     for page_no, page in enumerate(PdfReader(pdf).pages, start=1):
    #         text = page.extract_text() or ""
    #         for piece in split(text):
    #             if piece.strip():
    #                 chunks.append({"source": pdf.name, "page": page_no, "text": piece.strip()})
        for page_no, page in enumerate(PdfReader(pdf).pages, start=1):
            text = page.extract_text() or ""
            text = re.sub(r"[ \t]+", " ", text)
            for piece in split(text):
                if piece.strip() and "/gid" not in piece:
                    chunks.append({"source": pdf.name, "page": page_no, "text": piece.strip()})
    if not chunks:
        raise SystemExit("No text found. Check the PDFs in data/.")

    model = SentenceTransformer(EMBED_MODEL)
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True,
                           show_progress_bar=True)
    Path("index").mkdir(exist_ok=True)
    np.save("index/vectors.npy", vectors)
    Path("index/chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    print(f"Indexed {len(chunks)} chunks")

if __name__ == "__main__":
    main()