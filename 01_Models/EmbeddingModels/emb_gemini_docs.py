from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

documents = [
    "The prime minister of India is Narendra Modi.",
    "The capital of France is Paris.",
    "The largest ocean on Earth is the Pacific Ocean.",
    "The Great Wall of China is a historic fortification.",
    "The Amazon rainforest is the largest tropical rainforest in the world."
    ]

embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", output_dimensionality=32)

result = embedding_model.embed_documents(documents)
print(str(result))