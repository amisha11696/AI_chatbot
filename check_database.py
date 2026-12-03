
import chromadb

# Connect to existing database
client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_collection(
    name="research_documents"
)

print("\nTotal stored chunks:", collection.count())

# Retrieve every stored document
results = collection.get(
    include=["documents", "metadatas"]
)

print("\n========== ALL STORED RESEARCH ==========")

for i, document in enumerate(results["documents"]):

    metadata = results["metadatas"][i] or {}

    print("\n-----------------------------------")
    print("CHUNK:", i + 1)
    print("METADATA:", metadata)
    print("TEXT:")
    print(document)
    print("-----------------------------------")

print("\n========== SEARCH COMPLETE ==========")
