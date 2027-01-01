import truststore

truststore.inject_into_ssl()

import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

def run_agent():
    print("Index stats......")

    index_name = os.environ["PINECONE_INDEX_NAME"]
    print(f"Index name: {index_name}")

    newly_created_index = Pinecone().Index(name=index_name)
    print(newly_created_index.describe_index_stats())
    
    print("Ingesting......")

    loader = UnstructuredLoader(
        file_path="rag_module/mediumblog.txt",
        chunking_strategy="basic",
        max_characters=100000,
    )

    documents = loader.load()

    print("Splitting......")

    text_splitter = CharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=0,
    )

    texts = text_splitter.split_documents(documents)
    print (f"Number of chunks: {len(texts)}")

    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))

    print("Ingesting into Pinecone......")

    PineconeVectorStore.from_documents(
        documents=texts,
        embedding=embeddings,
        index_name=index_name
    )







def run_agent_old1():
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

    newly_created_index = Pinecone().Index(index_name=index_name)
    print(newly_created_index.describe_index_stats())
