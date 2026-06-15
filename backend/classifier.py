import os
import json
import joblib
from sentence_transformers import SentenceTransformer
import chromadb
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Resolve paths
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Load raw examples to fit the BM25 index
json_path = os.path.join(BACKEND_DIR, "data", "department_examples.json")
with open(json_path, "r") as f:
    examples = json.load(f)

# Extract and tokenize documents for BM25
corpus = [item["text"] for item in examples]
tokenized_corpus = [doc.lower().split(" ") for doc in corpus]
bm25 = BM25Okapi(tokenized_corpus)

# 2. Load dense model and ChromaDB (Lazy load the model)
model = None

def get_model():
    global model
    if model is None:
        model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    return model

# Router state and mappings
vectorizer = None
router = None

DEPT_TO_DOMAIN = {
    "IT": "Technical",
    "HR": "HR_Admin_Legal",
    "Admin": "HR_Admin_Legal",
    "Facilities": "HR_Admin_Legal",
    "Legal": "HR_Admin_Legal",
    "Finance": "Finance_Ops",
    "Payroll": "Finance_Ops",
    "Operations": "Finance_Ops",
    "Procurement": "Finance_Ops",
    "Sales": "Finance_Ops",
    "Marketing": "Finance_Ops"
}

def train_and_save_router():
    texts = []
    labels = []
    
    for item in examples:
        texts.append(item["text"])
        labels.append(DEPT_TO_DOMAIN[item["department"]])

    # Train TF-IDF vectorizer
    vec = TfidfVectorizer(stop_words='english')
    X = vec.fit_transform(texts)
    
    # Train Logistic Regression
    clf = LogisticRegression()
    clf.fit(X, labels)

    # Save models
    joblib.dump(vec, os.path.join(BACKEND_DIR, "router_vectorizer.pkl"))
    joblib.dump(clf, os.path.join(BACKEND_DIR, "router_classifier.pkl"))

def get_router():
    global vectorizer, router
    if vectorizer is None or router is None:
        vectorizer_path = os.path.join(BACKEND_DIR, "router_vectorizer.pkl")
        router_path = os.path.join(BACKEND_DIR, "router_classifier.pkl")
        
        # Train automatically if models don't exist yet
        if not os.path.exists(vectorizer_path) or not os.path.exists(router_path):
            train_and_save_router()
            
        vectorizer = joblib.load(vectorizer_path)
        router = joblib.load(router_path)
    return vectorizer, router

chromadb_path = os.path.join(BACKEND_DIR, "chromadb")
client = chromadb.PersistentClient(path=chromadb_path)
collection = client.get_collection(name="department_tickets")


def classify_ticket(ticket_text: str):
    # --- STAGE 1: HIERARCHICAL INTENT ROUTING ---
    vec, clf = get_router()
    query_vec = vec.transform([ticket_text])
    predicted_domain = clf.predict(query_vec)[0]
    
    # Determine allowed departments for this domain
    allowed_departments = [dept for dept, dom in DEPT_TO_DOMAIN.items() if dom == predicted_domain]

    # --- DENSE SEARCH ---
    local_model = get_model()
    query_embedding = local_model.encode(ticket_text)
    
    # ChromaDB metadata filter ensures we only retrieve items matching our allowed domains
    dense_results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        where={"department": {"$in": allowed_departments}},
        n_results=5
    )
    
    # --- SPARSE SEARCH ---
    tokenized_query = ticket_text.lower().split(" ")
    bm25_scores = bm25.get_scores(tokenized_query)
    
    # --- HYBRID SCORE COMBINATION ---
    scores = {}
    matched_examples = []
    
    # 1. Process Dense Results (Cosine/L2 distance mapped to similarity)
    for metadata, distance in zip(dense_results["metadatas"][0], dense_results["distances"][0]):
        dept = metadata["department"]
        dense_similarity = 1.0 - distance
        scores[dept] = scores.get(dept, 0.0) + (0.5 * dense_similarity)
    
    # 2. Process Sparse Results (BM25)
    # Find matching documents that belong to allowed departments
    allowed_indices = [
        i for i, item in enumerate(examples) 
        if item["department"] in allowed_departments
    ]
    
    top_n_indices = sorted(allowed_indices, key=lambda i: bm25_scores[i], reverse=True)[:5]
    
    # Normalize BM25 scores
    max_bm25 = max([bm25_scores[i] for i in allowed_indices]) if len(allowed_indices) > 0 and max(bm25_scores) > 0 else 1.0
    if max_bm25 == 0:
        max_bm25 = 1.0
    
    for idx in top_n_indices:
        doc = corpus[idx]
        dept = examples[idx]["department"]
        sparse_score = bm25_scores[idx] / max_bm25
        
        scores[dept] = scores.get(dept, 0.0) + (0.5 * sparse_score)
        
        if doc not in matched_examples:
            matched_examples.append(doc)
            
    # Include dense matched examples as well
    for doc in dense_results["documents"][0]:
        if doc not in matched_examples:
            matched_examples.append(doc)
            
    # Keep only top 5 unique matched examples
    matched_examples = matched_examples[:5]

    # Predict Department
    predicted_department = max(scores, key=scores.get) if scores else allowed_departments[0]
    total_score = sum(scores.values())
    confidence = (scores[predicted_department] / total_score) * 100 if total_score > 0 else 0.0

    return {
        "department": predicted_department,
        "confidence": round(confidence, 2),
        "matched_examples": matched_examples
    }
