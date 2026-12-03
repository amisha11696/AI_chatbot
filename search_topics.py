
import chromadb

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_collection(
    name="research_documents"
)

results = collection.get(
    include=["documents", "metadatas"]
)

keywords = [
    "generative ai",
    "benefits of ai",
    "advantages of ai",
    "disadvantages of ai",
    "applications of ai"
]

print("\n========== TOPIC SEARCH ==========")

for keyword in keywords:

    print(f"\nSearching: {keyword}")

    found = False

    for i, document in enumerate(results["documents"]):

        if keyword in document.lower():

            found = True

            metadata = results["metadatas"][i] or {}

            print("\nFOUND!")
            print("File:", metadata.get("filename", "Unknown"))
            print("Page:", metadata.get("page_number", "Unknown"))
            print("Text:", document)

    if not found:
        print("NOT FOUND in stored chunks.")

print("\n========== SEARCH COMPLETE ==========")
