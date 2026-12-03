"""
Main entry point for Vector_Database ingestion pipeline.
Connects PDF extraction -> text chunking -> vector embeddings -> ChromaDB storage.
"""
from extract_text import process_all_pdfs
from chunk_text import process_documents as chunk_all_documents
from create_embeddings import process_documents as embed_all_documents
from store_vectors import store_embeddings


def main():
    print("=== Step 1: Extracting text from PDF documents ===")
    extract_report = process_all_pdfs(
        input_dir="pdf_documents",
        output_dir="extracted_text",
    )
    if extract_report["success"] == 0:
        print("\n[!] No PDFs were extracted successfully. Stopping pipeline.")
        return {"extract": extract_report}

    print("\n=== Step 2: Chunking extracted text ===")
    chunk_report = chunk_all_documents(
        input_dir="extracted_text",
        output_dir="chunks",
    )

    print("\n=== Step 3: Generating vector embeddings ===")
    embed_report = embed_all_documents(
        input_dir="chunks",
        output_dir="embeddings",
    )

    print("\n=== Step 4: Storing vectors in ChromaDB ===")
    store_report = store_embeddings(
        input_dir="embeddings",
        db_path="./chroma_db",
        reset_collection=True,
    )

    print("\nPipeline complete! ChromaDB is now synced with pdf_documents.")
    return {
        "extract": extract_report,
        "chunk": chunk_report,
        "embed": embed_report,
        "store": store_report,
    }


if __name__ == "__main__":
    main()
