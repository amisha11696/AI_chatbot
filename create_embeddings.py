
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer


# =========================================
# 1. FOLDER PATHS AND SETTINGS
# =========================================

INPUT_FOLDER = Path("chunks")
OUTPUT_FOLDER = Path("embeddings")

# Folder locations
INPUT_FOLDER = "chunks"
OUTPUT_FOLDER = "embeddings"
MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 32

_model = None

# =========================================
# 2. LOAD EMBEDDING MODEL
# =========================================

print("=" * 55)
print("LOADING EMBEDDING MODEL")
print("=" * 55)
def get_embedding_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """Lazily load and cache the SentenceTransformer model."""
    global _model
    if _model is None:
        print("Loading embedding model...")
        _model = SentenceTransformer(model_name)
        print("Model loaded successfully!")
    return _model

model = SentenceTransformer(MODEL_NAME)

# Model supports up to 256 tokens per input
model.max_seq_length = 256
def process_documents(
    input_dir: str = INPUT_FOLDER,
    output_dir: str = OUTPUT_FOLDER,
    model_name: str = MODEL_NAME,
):
    """Encode chunk JSON files into vector embeddings and save to output_dir."""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

print("Model loaded successfully!")
print("Model:", MODEL_NAME)
print("Embedding dimensions:", model.get_sentence_embedding_dimension())
print("Maximum input tokens:", model.max_seq_length)


# =========================================
# 3. PROCESS DOCUMENTS
# =========================================

def process_documents():

    if not INPUT_FOLDER.exists():

        print(f"\nERROR: Folder '{INPUT_FOLDER}' does not exist.")
        return

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    json_files = sorted(
        file for file in INPUT_FOLDER.iterdir()
        if file.is_file() and file.suffix.lower() == ".json"
    )
        f for f in input_path.iterdir()
        if f.is_file() and f.suffix.lower() == ".json"
    ) if input_path.exists() else []

    if not json_files:
    expected_outputs = {
        f.name.replace("_chunks.json", "_embeddings.json")
        for f in json_files
    }
    for existing in output_path.glob("*_embeddings.json"):
        if existing.name not in expected_outputs:
            existing.unlink()

        print("\nNo chunk JSON files found.")
        return

    model = get_embedding_model(model_name)
    total_chunks = 0
    successful_files = 0
    failed_files = 0
    total_warnings = 0

    print("\n" + "=" * 55)
    print("STARTING EMBEDDING GENERATION")
    print("=" * 55)
    for file_path in json_files:
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

    print("Files found:", len(json_files))
        print(f"\nProcessing: {file_path.name}")
        chunks = data.get("chunks", [])

    # =========================================
    # PROCESS EACH DOCUMENT
    # =========================================
        if not chunks:
            print("No chunks found. Skipping.")
            continue

    for input_file in json_files:
        texts = [chunk["chunk_text"] for chunk in chunks]
        vectors = model.encode(texts)

        print(f"\nProcessing: {input_file.name}")
        for chunk, vector in zip(chunks, vectors):
            chunk["embedding"] = vector.tolist()

        try:
        out_name = file_path.name.replace("_chunks.json", "_embeddings.json")
        out_path = output_path / out_name

            # Read chunk JSON
            with open(input_file, "r", encoding="utf-8") as file:
                data = json.load(file)
        with open(out_path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=4)

            chunks = data.get("chunks")
        total_chunks += len(chunks)

            if not isinstance(chunks, list):
                raise ValueError("Missing or invalid chunks list.")
        print("Chunks converted:", len(chunks))
        print("Embedding dimensions:", len(vectors[0]))
        print("Saved:", str(out_path))

            if not chunks:

                print("No chunks found. Skipping.")
                continue

            # =========================================
            # VALIDATE CHUNKS
            # =========================================

            valid_chunks = []

            for chunk in chunks:

                required_fields = [
                    "chunk_id",
                    "filename",
                    "page_number",
                    "chunk_text"
                ]

                for field in required_fields:

                    if field not in chunk:
                        raise ValueError(
                            f"Missing '{field}' in a chunk."
                        )

                text = chunk["chunk_text"]

                if not isinstance(text, str) or not text.strip():

                    print(
                        f"Warning: Empty chunk skipped: "
                        f"{chunk['chunk_id']}"
                    )

                    continue

                valid_chunks.append(chunk)

            if not valid_chunks:

                print("No valid text chunks. Skipping.")
                continue

            # =========================================
            # CHECK TOKEN LENGTH
            # =========================================

            warnings = 0

            for chunk in valid_chunks:

                token_count = len(
                    model.tokenizer.encode(
                        chunk["chunk_text"],
                        add_special_tokens=True,
                        truncation=False
                    )
                )

                if token_count > model.max_seq_length:

                    print(
                        f"WARNING: {chunk['chunk_id']} has "
                        f"{token_count} tokens. "
                        f"It exceeds the model limit of "
                        f"{model.max_seq_length} and will be truncated."
                    )

                    warnings += 1

            total_warnings += warnings

            # =========================================
            # CONVERT TEXT INTO VECTORS
            # =========================================

            texts = [
                chunk["chunk_text"]
                for chunk in valid_chunks
            ]

            vectors = model.encode(
                texts,
                batch_size=BATCH_SIZE,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True
            )

            # =========================================
            # ATTACH VECTORS TO ORIGINAL CHUNKS
            # =========================================

            for chunk, vector in zip(valid_chunks, vectors):

                chunk["embedding"] = vector.tolist()

            # Keep only chunks that received embeddings
            data["chunks"] = valid_chunks
            data["total_chunks"] = len(valid_chunks)

            # =========================================
            # SAVE EMBEDDING JSON
            # =========================================

            output_filename = input_file.stem.replace(
                "_chunks", ""
            ) + "_embeddings.json"

            output_path = OUTPUT_FOLDER / output_filename

            with open(output_path, "w", encoding="utf-8") as file:

                json.dump(
                    data,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

            total_chunks += len(valid_chunks)
            successful_files += 1

            print("Status: SUCCESS")
            print("Chunks converted:", len(valid_chunks))
            print("Embedding dimensions:", vectors.shape[1])
            print("Warnings:", warnings)
            print("Saved:", output_path)

        except Exception as error:

            failed_files += 1

            print("Status: FAILED")
            print("Error:", error)

    # =========================================
    # 4. FINAL SUMMARY
    # =========================================

    print("\n" + "=" * 55)
    print("\n================================")
    print("EMBEDDING SUMMARY")
    print("=" * 55)

    print("Total files found:", len(json_files))
    print("Successful files:", successful_files)
    print("Failed files:", failed_files)
    print("================================")
    print("Total files:", len(json_files))
    print("Total embeddings created:", total_chunks)
    print("Token-length warnings:", total_warnings)

    print("=" * 55)
    return {
        "total_files": len(json_files),
        "total_embeddings": total_chunks,
    }

    if failed_files == 0:
        print("Embedding generation completed!")
    else:
        print("Some files failed. Check the errors above.")


# =========================================
# 5. RUN PROGRAM
# =========================================

if __name__ == "__main__":

    process_documents()
