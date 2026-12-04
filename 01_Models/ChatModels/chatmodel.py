from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()
chat_model = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0.2, max_output_tokens=256)

result = chat_model.invoke("Who is the prime minister of India?")

print(result)
print(result.content)

