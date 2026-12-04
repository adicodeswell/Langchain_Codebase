from langchain_groq import ChatGroq

from typing import TypedDict, Annotated
from dotenv import load_dotenv

load_dotenv()

# Simple
# class Review(TypedDict):

#     summary: str
#     sentiment: str

# Annotated
class Review(TypedDict):

    summary: Annotated[str, "A brief summary of the review"]
    sentiment: Annotated[str, "The sentiment of the review, either 'positive', 'negative', or 'neutral'"]

model = ChatGroq(model="openai/gpt-oss-20b")

structured_model = model.with_structured_output(Review)

result = structured_model.invoke("The hardware is great, but the software is terrible. I can't even get it to work properly. The user interface is confusing and the app crashes frequently. Overall, I'm very disappointed with this product.")

print(result['summary'])
print(result['sentiment'])