#machines can do work with numbers

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

vector = embeddings.embed_query("What is the capital of India")
print(vector)

document = [
    "My name is Lakshmi",
    "I am from Guntur district Andhra Pradesh",
    "I am a technical student and full time student",
    "Thank You"
]

vector = embeddings.embed_documents(document)
print(vector)