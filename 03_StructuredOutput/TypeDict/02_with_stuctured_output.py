from langchain_groq import ChatGroq

from typing import Optional, TypedDict, Annotated, Literal
from dotenv import load_dotenv

load_dotenv()


# Annotated
class Review(TypedDict):

    key_themes: Annotated[list[str], "The key themes discussed in the review in a list"]
    pros: Annotated[Optional[list[str]], "The positive aspects of the product mentioned in the review, if any"]
    cons: Annotated[Optional[list[str]], "The negative aspects of the product mentioned in the review, if any"]
    summary: Annotated[str, "A brief summary of the review"]
    sentiment: Annotated[Literal["pos", "neg"], "The sentiment of the review, either 'positive', 'negative', or 'neutral'"]

model = ChatGroq(model="openai/gpt-oss-20b")

structured_model = model.with_structured_output(Review)

review = """
I've been using this laptop for about three weeks, and my
experience has been mixed. The build quality is excellent,
the display is sharp with vibrant colors, and the performance
is impressive even while running multiple applications.

However, the battery barely lasts four hours despite the
advertised eight-hour battery life. The fans become noticeably
loud during moderate workloads, and the laptop occasionally
overheats while gaming. Customer support was also slow to
respond to my complaints.

Considering the price, I expected better thermal management
and battery performance. It's a decent laptop for developers
and casual gamers, but I wouldn't recommend it to someone
who frequently travels.
"""
result = structured_model.invoke(review)

# print(result)
print(result['summary'])
print(result['pros'])
print(result['cons'])
print(result['key_themes'])
print(result['sentiment'])