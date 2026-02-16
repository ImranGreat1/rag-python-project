# test.py
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
print(f"Key found: {api_key is not None}")

embeddings_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=api_key
)

print("Attempting to generate test embedding...")
test = embeddings_model.embed_query("test")
print(f"Success! Embedding dimension: {len(test)}")