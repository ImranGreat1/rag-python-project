import os
import time
import logging
import uuid
from dotenv import load_dotenv
from langsmith import utils
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnableLambda, RunnablePassthrough, RunnableSequence
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from pinecone import Pinecone, ServerlessSpec

load_dotenv(dotenv_path=".env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT")
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING")


utils.tracing_is_enabled()

# Configure logging
logging.basicConfig(level=logging.INFO)

# Initialize Pinecone client
pc = Pinecone(api_key=PINECONE_API_KEY)

# Index Name
index_name = "rag-python-project-index"

def ensure_index():
    existing_indexes = [index["name"] for index in pc.list_indexes()]

    if index_name in existing_indexes:
        logging.info(f"Index {index_name} already exists. Skipping creation.")
    else:
        logging.info(f"Creating pinecone index: {index_name}")
        pc.create_index(
            name=index_name,
            dimension=3072,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
        time.sleep(5)


def load_and_split_documents(file_path: str):
    logging.info("Loading document...")
    loader = PyPDFLoader(file_path=file_path)
    docs = loader.load()

    logging.info("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    splits = text_splitter.split_documents(documents=docs)

    return { "all_splits": splits, "total_splits": len(splits), "message": "Documents loaded and split successfully" }


def embed_documents(input):
    splits = input["all_splits"]
    logging.info("Generating embeddings...")
    embeddings_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    embeddings = embeddings_model.embed_documents([ split.page_content for split in splits])

    # Compute norms (to ensure embeddings aren't garbage)
    norms = [sum(e[:5]) for e in embeddings[:5]]  # Get first 5 embeddings' norm

    return { "all_embeddings": embeddings, "norms": norms, "message": "Embeddings generated successfully" }


def upsert_embeddings(data): # This function expects a dictionary
    splits = data["splits"]["all_splits"]
    embeddings = data["embeddings"]["all_embeddings"]

    logging.info(f"Upserting {len(embeddings)} documents into Pinecone...")
    index = pc.Index(index_name)

    vectors = [
        {
            # Ensure "id" is valid and unique(because vectors of same Id get overwritten by the latest vector)
            "id": str(uuid.uuid4()),
            "values": embedding,
            "metadata": { "text": split.page_content }
        }
        for i, (split, embedding) in enumerate(zip(splits, embeddings)) if len(embedding) > 0
    ]

    BATCH_SIZE = 100  # Recommended for batch size
    for i in range(0, len(vectors), BATCH_SIZE):
        batch = vectors[i : (i + BATCH_SIZE)]
        index.upsert(vectors=batch, namespace="ns1")
        logging.info(f"Upserted batch {i // BATCH_SIZE + 1} of {len(vectors) // BATCH_SIZE + 1}")
    
    logging.info(f"Upserted {len(vectors)} vectors into the vector store")
    return f"Upserted {len(vectors)} vectors into the vector store"


# Turn functions into Runnables
load_split_runnable = RunnableLambda(load_and_split_documents)
embed_runnable = RunnableLambda(embed_documents)
upsert_runnable = RunnableLambda(upsert_embeddings)

# Using langchain's pipe | operator for an Indexing Chain
indexing_chain = (
    load_split_runnable 
    | {
        "splits": RunnablePassthrough(),
        "embeddings": embed_runnable
    }
    | upsert_runnable
)


def run_indexing_pipeline(filepath):
    ensure_index()

    indexing_chain.invoke(filepath)

    logging.info("Indexing pipeline completed successfully!")


run_indexing_pipeline("./data/prd-doc.pdf")

