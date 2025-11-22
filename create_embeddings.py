import json
import os
from vector_store import VectorStore
import config

def main():
    print("="*70)
    print("STEP 2: Creating Embeddings")
    print("="*70)
    
    # Check if processed data (extracted chunks) exists
    if not os.path.exists(config.CHUNKS_PATH):
        print(f"\nError -> Processed data not found at {config.CHUNKS_PATH}")
        return
    
    # Loading extracted chunks from the JSON file
    print(f"\nLoading extracted chunks...")
    with open(config.CHUNKS_PATH, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    
    print(f"✓ Loaded {len(chunks)} chunks")
    
    # Count the number of text, table, and image chunks
    text_count = sum(1 for c in chunks if c['type'] == 'text')
    table_count = sum(1 for c in chunks if c['type'] == 'table')
    image_count = sum(1 for c in chunks if c['type'] == 'image')
    
    print(f"  - Text chunks: {text_count}")
    print(f"  - Tables: {table_count}")
    print(f"  - Images (OCR): {image_count}")
    
    # Initialize the VectorStore and create embeddings
    print(f"\nCreating embeddings...")
    
    vector_store = VectorStore(model_name=config.EMBEDDING_MODEL)
    vector_store.create_embeddings(chunks)  # Create embeddings from the loaded chunks
    
    # Save the embeddings into the FAISS index and chunk data
    vector_store.save(config.VECTOR_STORE_PATH)
    
    print("COMPLETE")
    print(f"\nTotal vectors created: {len(chunks)}")

if __name__ == "__main__":
    main()
