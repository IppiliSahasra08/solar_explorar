import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from src.retrieval.vector_store import SolarVectorStore

def run_ingestion_pipeline():
    project_root = Path(__file__).resolve().parent
    chunks_file = project_root / "data" / "chunks" / "chunks.json"

    if not chunks_file.exists():
        print(f"❌ Target context source file missing at: {chunks_file}")
        return

    print(f"📖 Reading structural chunk schema from {chunks_file.name}...")
    with open(chunks_file, "r", encoding="utf-8") as f:
        chunks_data = json.load(f)

    print(f"🔗 Total data objects found for conversion: {len(chunks_data)}")

    print("📦 Connecting to local persistent ChromaDB storage engine...")
    v_store = SolarVectorStore(collection_name="solar_knowledge")

    print("🤖 Loading sentence-transformers model 'all-MiniLM-L6-v2'...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("\n⚡ Processing text layers and constructing metadata maps...")
    ids = []
    documents = []
    metadatas = []

    for chunk in chunks_data:
        ids.append(f"id_{chunk['chunk_id']}")
        documents.append(chunk["text"])
        metadatas.append({
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "page": chunk["page"]
        })

    print("🧠 Generating high-dimensional vector space embeddings...")
    embeddings_matrix = model.encode(documents, show_progress_bar=True)
    embeddings_list = embeddings_matrix.tolist()

    print("💾 Committing vectors and clean texts to disk storage tables...")
    v_store.upsert_chunks(
        ids=ids,
        embeddings=embeddings_list,
        documents=documents,
        metadatas=metadatas
    )

    print("\n--- INGESTION COMPLETE ---")
    print(f"✅ Successfully initialized at: data/chroma_db/")
    print(f"📊 Vector rows synced to SQLite index table: {v_store.get_count()}")

if __name__ == "__main__":
    run_ingestion_pipeline()
