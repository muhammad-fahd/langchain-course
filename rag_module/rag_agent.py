import truststore

truststore.inject_into_ssl()

import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

def run_agent():
    pinecone = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index_name = os.environ["PINECONE_INDEX_NAME"]

    if pinecone.has_index(index_name):
        print(f"Index '{index_name}' found. deleting it... \n")
        pinecone.delete_index(index_name)
    else:
        print(f"Index '{index_name}' not found. \n")

    print(f"Creating index '{index_name}'...")
    pinecone.create_index(
        name=index_name,
        vector_type="dense",
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
