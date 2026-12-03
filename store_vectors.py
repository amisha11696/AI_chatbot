import json
from pathlib import Path
import chromadb

# Folder containing embedding JSON files
INPUT_FOLDER = "embeddings"

# Persistent database location
DB_PATH = "./chroma_db"
COLLECTION_NAME = "research_documents"


def store_embeddings(
    input_dir: str = INPUT_FOLDER,
    db_path: str = DB_PATH,
    collection_name: str = COLLECTION_NAME,
    reset_collection: bool = True,
):
    """
    Load embeddings JSON files from input_dir and store them in ChromaDB.
    When reset_collection=True, clears stale records so ChromaDB stays synced
    with the current PDF documents.
    """
    input_path = Path(input_dir)
    client = chromadb.PersistentClient(path=db_path)

    if reset_collection:
        existing_names = [col.name for col in client.list_collections()]
        if collection_name in existing_names:
            client.delete_collection(name=collection_name)

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    print("ChromaDB collection ready!")

    json_files = sorted(
        f for f in input_path.iterdir()
        if f.is_file() and f.suffix.lower() == ".json"
    ) if input_path.exists() else []

    total_stored = 0

    for file_path in json_files:
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        chunks = data.get("chunks", [])
        print(f"\nProcessing: {file_path.name}")

        if not chunks:
            print("No chunks found. Skipping.")
            continue

        collection.upsert(
            ids=[chunk["chunk_id"] for chunk in chunks],
            documents=[chunk["chunk_text"] for chunk in chunks],
            embeddings=[chunk["embedding"] for chunk in chunks],
            metadatas=[
                {
                    "filename": chunk["filename"],
                    "page_number": chunk["page_number"],
                }
                for chunk in chunks
            ],
        )

        total_stored += len(chunks)
        print("Stored chunks:", len(chunks))

    total_in_db = collection.count()
    print("\n==============================")
    print("DATABASE STORAGE SUMMARY")
    print("==============================")
    print("Total stored:", total_stored)
    print("Total records in database:", total_in_db)

    return {
        "total_files": len(json_files),
        "total_stored": total_stored,
        "total_in_db": total_in_db,
    }


if __name__ == "__main__":
    store_embeddings()
