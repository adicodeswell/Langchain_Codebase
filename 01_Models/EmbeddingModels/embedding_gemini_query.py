from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", output_dimensionality=32)

result = embedding_model.embed_query("Who is the prime minister of India?")
print(str(result))