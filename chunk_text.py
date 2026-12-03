import os
import json
from pathlib import Path

# =========================================
# 1. Folder paths
# =========================================

INPUT_FOLDER = "extracted_text"
OUTPUT_FOLDER = "chunks"


# =========================================
# 2. Chunking function
# =========================================

def create_chunks(text, chunk_size=500, overlap=50):
    """Split text into overlapping word-based chunks."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))
        start += chunk_size - overlap

    return chunks


# =========================================
# 3. Process all JSON files
# =========================================

def process_documents(
    input_dir: str = INPUT_FOLDER,
    output_dir: str = OUTPUT_FOLDER,
    chunk_size: int = 500,
    overlap: int = 50,
):
    """Read extracted page JSONs, split into chunks, and save to output_dir."""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    json_files = sorted(
        f for f in input_path.iterdir()
        if f.is_file() and f.suffix.lower() == ".json"
    ) if input_path.exists() else []

    expected_outputs = {f"{f.stem}_chunks.json" for f in json_files}
    for existing in output_path.glob("*_chunks.json"):
        if existing.name not in expected_outputs:
            existing.unlink()

    total_chunks = 0
    total_pages = 0

    print("Starting text chunking...\n")

    for file_path in json_files:
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        pdf_name = data["filename"]
        document_chunks = []

        print(f"Processing: {pdf_name}")

        for page in data["pages"]:
            page_number = page["page_number"]
            text = page["text"]

            if not text.strip():
                continue

            chunks = create_chunks(
                text,
                chunk_size=chunk_size,
                overlap=overlap,
            )

            for index, chunk in enumerate(chunks, start=1):
                document_chunks.append({
                    "chunk_id": f"{pdf_name}_page{page_number}_chunk{index}",
                    "filename": pdf_name,
                    "page_number": page_number,
                    "chunk_text": chunk,
                })

        output_data = {
            "filename": pdf_name,
            "total_chunks": len(document_chunks),
            "chunks": document_chunks,
        }

        output_file = output_path / f"{file_path.stem}_chunks.json"
        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(output_data, file, ensure_ascii=False, indent=4)

        total_chunks += len(document_chunks)
        total_pages += len(data["pages"])

        print(f"  Pages: {len(data['pages'])}")
        print(f"  Chunks: {len(document_chunks)}")
        print("  Status: Completed\n")

    print("=" * 45)
    print("TEXT CHUNKING SUMMARY")
    print("=" * 45)
    print("Total PDF files:", len(json_files))
    print("Total pages:", total_pages)
    print("Total chunks:", total_chunks)
    print("\nAll documents chunked successfully!")

    return {
        "total_files": len(json_files),
        "total_pages": total_pages,
        "total_chunks": total_chunks,
    }


# =========================================
# 4. Run program
# =========================================

if __name__ == "__main__":
    process_documents()
