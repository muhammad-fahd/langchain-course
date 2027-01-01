import truststore

truststore.inject_into_ssl()

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from pinecone import Pinecone, ServerlessSpec
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.vectorstores import VectorStoreRetriever

MODEL_NAME = "gpt-5.2-2025-12-11"
index_name = os.environ["PINECONE_INDEX_NAME"]

def retreive():
    print("\nWITHOUT LCEL: Retreiving......\n")
    print("*" * 100)
    print(retreive_chain_without_lcel())


def retreive_chain_with_lcel():
    """
    Retrieval chain with LCEL.
    Uses the LCEL framework to create a more streamlined and efficient retrieval process.
    
    ADVANTAGES: 
        - Built-in streaming support
        - Async support
        - Easier to compose with other chains or tools
        - Less verbose and less error prone
    """
    print("Initializing retrieval process with LCEL...")

    embeddings = OpenAIEmbeddings()

    llm = ChatOpenAI(model=MODEL_NAME)

    vector_store = PineconeVectorStore(
        embedding=embeddings,
        index_name=index_name
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    promt_template = ChatPromptTemplate.from_template(
        """
        Answer the question based on the only context below. 
        If the question can't be answered using the context, say "I don't know".
        {context}
        Question: {question}
        Provide a detail answer:"""
    )

    question = "What is pinecone?"

    print("Retrieving relevant documents with LCEL...")

    docs = retriever.invoke(input=question)

    context = format_retrieved_docs(docs)

    messges = promt_template.format_messages(context=context, question=question)

    response = llm.invoke(messges)

    return response.content

def retreive_chain_without_lcel():
    """
    Simple retrieval chain without LCEL.
    Manually retrieves documents and formats them for display or further processing.
    
    LIMITATION: 
        - Manual step by step execution
        - No build in streaming support
        - No async support without additional code
        - Harder to compose with other chains or tools
        - more verbose and error prone
    """
    print("Initializing retrieval process...")

    embeddings = OpenAIEmbeddings()

    llm = ChatOpenAI(model=MODEL_NAME)

    vector_store = PineconeVectorStore(
        embedding=embeddings,
        index_name=index_name
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    promt_template = ChatPromptTemplate.from_template(
        """
        Answer the question based on the only context below. 
        If the question can't be answered using the context, say "I don't know".
        {context}
        Question: {question}
        Provide a detail answer:"""
    )

    question = "What is pinecone?"

    print("Retrieving relevant documents...")

    docs = retriever.invoke(input=question)

    context = format_retrieved_docs(docs)

    messges = promt_template.format_messages(context=context, question=question)

    response = llm.invoke(messges)

    return response.content


def format_retrieved_docs(retrieved_docs):
    """Formats the retrieved documents into a single string for display or further processing.
    Args:
        retrieved_docs (list): A list of retrieved document objects.
    """
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


