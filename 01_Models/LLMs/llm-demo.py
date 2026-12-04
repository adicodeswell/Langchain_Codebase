from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = GoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2, max_output_tokens=256)

result = model.invoke("Who is the prime minister of India?")

print(result)