import os
import json
import chromadb

from sentence_transformers import SentenceTransformer

# Resolve paths relative to the backend directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(SCRIPT_DIR)

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

chromadb_path = os.path.join(BACKEND_DIR, "chromadb")
client = chromadb.PersistentClient(path=chromadb_path)

collection = client.get_or_create_collection(name="department_tickets")

json_path = os.path.join(BACKEND_DIR, "data", "department_examples.json")
with open(json_path, "r") as f:
    examples = json.load(f)

for i, item in enumerate(examples):

    embedding = model.encode(item["text"])

    collection.add(
        ids=[str(i)],
        documents=[item["text"]],
        embeddings=[embedding.tolist()],
        metadatas=[
            {
                "department":item["department"]
            }
        ]
    )

print("Embeddings stored.")