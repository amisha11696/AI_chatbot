import chromadb
from sentence_transformers import SentenceTransformer

DB_PATH = "./chroma_db"
COLLECTION_NAME = "research_documents"
MODEL_NAME = "all-MiniLM-L6-v2"

print("Loading embedding model...")
try:
    model = SentenceTransformer(MODEL_NAME, local_files_only=True)
except Exception:
    model = SentenceTransformer(MODEL_NAME)

client = chromadb.PersistentClient(path=DB_PATH)
print("Database connected successfully!")


def search_documents(question):
    collection = client.get_collection(name=COLLECTION_NAME)
    question_embedding = model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=min(3, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    print("\nYour question:", question)
    print("\nRelevant information:")
    print("=" * 50)

    if not results["documents"] or not results["documents"][0]:
        print("No matching documents found.")
        return

    for i, document in enumerate(results["documents"][0]):
        metadata = results["metadatas"][0][i] or {}
        distance = results["distances"][0][i]

        print(f"\nResult {i + 1}")
        print("PDF:", metadata.get("filename", "Unknown"))
        print("Page:", metadata.get("page_number", "Unknown"))
        print("Distance:", round(distance, 4))
        print("Text:", document)
        print("-" * 50)


if __name__ == "__main__":
    while True:
        question = input("\nEnter your research question (or type 'exit'): ")

        if question.lower().strip() == "exit":
            print("Goodbye!")
            break

        if not question.strip():
            print("Please enter a question.")
            continue

        search_documents(question)
