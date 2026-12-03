
import re
import chromadb
import ollama

from sentence_transformers import SentenceTransformer


# ==========================================
# 1. CONFIGURATION
# ==========================================

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "research_documents"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "llama3.2:3b"

TOP_K = 6
SIMILARITY_THRESHOLD = 0.65


# ==========================================
# 2. LOAD EMBEDDING MODEL
# ==========================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

print("Embedding model loaded successfully!")


# ==========================================
# 3. CONNECT TO CHROMADB
# ==========================================

print("\nConnecting to ChromaDB...")

client = chromadb.PersistentClient(path=CHROMA_PATH)

collection = client.get_collection(
    name=COLLECTION_NAME
)

print("ChromaDB connected successfully!")
print("Total stored chunks:", collection.count())


# ==========================================
# 4. CHECK OLLAMA
# ==========================================

print("\nChecking Ollama...")

try:
    ollama.list()
    print("Ollama is running successfully!")

except Exception as e:
    raise RuntimeError(f"Ollama connection failed: {e}")


# ==========================================
# 5. RETRIEVE DOCUMENTS
# ==========================================

def retrieve_documents(question):

    print("\n========== RETRIEVING DOCUMENTS ==========")

    total_documents = collection.count()

    if total_documents == 0:
        return []

    question_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=min(TOP_K, total_documents),
        include=["documents", "metadatas", "distances"]
    )

    retrieved_documents = []

    if not results["documents"] or not results["documents"][0]:
        return []

    for i, document in enumerate(results["documents"][0]):

        metadata = results["metadatas"][0][i] or {}
        distance = results["distances"][0][i]

        source = metadata.get("filename", "Unknown file")
        page = metadata.get("page_number", "Unknown page")

        print("\nCandidate:", i + 1)
        print("File:", source)
        print("Page:", page)
        print("Cosine Distance:", round(distance, 4))

        if distance > SIMILARITY_THRESHOLD:
            print("Status: Rejected")
            continue

        print("Status: Accepted")

        retrieved_documents.append({
            "id": str(len(retrieved_documents) + 1),
            "text": document,
            "source": str(source),
            "page": str(page),
            "filename": str(source),
            "page_number": str(page),
            "distance": float(distance)
        })

    for doc in retrieved_documents:

        print("\n========== RETRIEVED SOURCE ==========")
        print("Source number:", doc["id"])
        print("File:", doc["source"])
        print("Page:", doc["page"])
        print("Distance:", round(doc["distance"], 4))
        print("Text:", doc["text"])
        print("======================================")

    return retrieved_documents


# ==========================================
# 6. PREPARE RESEARCH CONTEXT
# ==========================================

def prepare_context(documents):

    context = ""
    source_mapping = {}

    for doc in documents:

        source_id = doc["id"]

        context += f"""
SOURCE [{source_id}]

File: {doc["source"]}

Page: {doc["page"]}

Research text:
{doc["text"]}

"""

        source_mapping[source_id] = doc

    return context, source_mapping


# ==========================================
# 7. GENERATE ANSWER USING OLLAMA
# ==========================================

def generate_answer(question, context):

    print("\nGenerating answer with Ollama...")

    system_prompt = """
You are a research assistant.

Answer questions using ONLY the supplied research context.

STRICT RULES:

1. Use only information from the supplied context.
2. Do not use outside knowledge.
3. Answer the exact question.
4. Do not invent facts or examples.
5. Every factual statement must be supported by the context.
6. Do not write source numbers or citations in the answer.
7. If the context does not answer the question,
   clearly say that the uploaded research documents
   do not provide sufficient information.
8. Keep answers clear, natural and concise.
9. Use simple language where possible.

Return only the answer text.
"""

    user_prompt = f"""
RESEARCH CONTEXT:

{context}

USER QUESTION:

{question}

Answer the question using only the research context.
Do not include citations or source numbers.
"""

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        options={
            "temperature": 0,
            "num_predict": 400
        }
    )

    answer = response["message"]["content"].strip()

    print("\n========== RAW OLLAMA ANSWER ==========")
    print(answer)
    print("=======================================")

    return answer


# ==========================================
# 8. TEXT SUPPORT VERIFICATION
# ==========================================

def normalize_text(text):

    text = text.lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def find_supporting_sources(sentence, source_mapping):

    normalized_sentence = normalize_text(sentence)

    sentence_words = {
        word for word in normalized_sentence.split()
        if len(word) > 2
    }

    if not sentence_words:
        return []

    supporting_sources = []

    for source_id, source in source_mapping.items():

        normalized_source = normalize_text(
            source["text"]
        )

        source_words = set(normalized_source.split())

        matching_words = sentence_words.intersection(
            source_words
        )

        coverage = len(matching_words) / len(sentence_words)

        if coverage >= 0.70:
            supporting_sources.append(source_id)

    return supporting_sources


# ==========================================
# 9. VERIFY ANSWER
# ==========================================

def validate_answer(answer, source_mapping):

    final_sentences = []

    sentences = re.split(
        r"(?<=[.!?])\s+|\n+",
        answer.strip()
    )

    unavailable_phrases = [
        "does not provide",
        "do not provide",
        "not contain",
        "not available",
        "insufficient information",
        "could not find"
    ]

    used_source_ids = set()

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        if any(
            phrase in sentence.lower()
            for phrase in unavailable_phrases
        ):

            final_sentences.append(sentence)
            continue

        supporting_ids = find_supporting_sources(
            sentence,
            source_mapping
        )

        if supporting_ids:

            final_sentences.append(sentence)

            used_source_ids.update(supporting_ids)

        else:

            print(
                "\nUnverified sentence removed:",
                sentence
            )

    final_answer = " ".join(final_sentences).strip()

    return final_answer, used_source_ids


# ==========================================
# 10. MAIN RAG CHATBOT FUNCTION
# ==========================================

def get_answer(question):

    if not question or not question.strip():

        return "Please enter a question.", []

    # Retrieve documents
    documents = retrieve_documents(question)

    if not documents:

        return (
            "I could not find sufficiently relevant "
            "information in your uploaded research documents."
        ), []

    # Prepare context
    context, source_mapping = prepare_context(documents)

    # Generate answer
    raw_answer = generate_answer(
        question,
        context
    )

    # Verify answer
    final_answer, used_source_ids = validate_answer(
        raw_answer,
        source_mapping
    )

    if not final_answer or not used_source_ids:

        return (
            "I could not verify a properly supported answer "
            "from the retrieved research documents."
        ), []

    # Remove any citation markers if the model generated them
    final_answer = re.sub(
        r"\s*\[\s*\d+(?:\s*,\s*\d+)*\s*\]",
        "",
        final_answer
    ).strip()

    # Return verified source data internally
    verified_sources = []

    for source_id in sorted(used_source_ids, key=int):

        source = source_mapping[source_id]

        verified_sources.append({
            "id": source_id,
            "source": source["source"],
            "filename": source["filename"],
            "page": source["page"],
            "page_number": source["page_number"],
            "distance": source["distance"],
            "text": source["text"]
        })

    print("\n========== FINAL ANSWER ==========")
    print(final_answer)
    print("==================================")

    return final_answer, verified_sources


# ==========================================
# 11. COMMAND LINE CHATBOT
# ==========================================

if __name__ == "__main__":

    print("\n===================================")
    print("       RESEARCH AI CHATBOT")
    print("===================================")

    while True:

        question = input(
            "\nEnter your question (or type exit): "
        )

        if question.lower().strip() in ["exit", "quit"]:

            print("Chatbot closed.")
            break

        answer, sources = get_answer(question)

        print("\n========== FINAL ANSWER ==========")
        print(answer)

        print("==================================")
