import json

from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from typing import Optional, Annotated, Literal
from dotenv import load_dotenv

load_dotenv()


# Pydantic model for structured output
class Review(BaseModel):

    key_themes: list[str] = Field(description="The key themes discussed in the review in a list")
    pros: Optional[list[str]] =  Field(description="The positive aspects of the product mentioned in the review, if any")
    cons: Optional[list[str]] = Field(description="The negative aspects of the product mentioned in the review, if any")
    summary: str = Field(description="A brief summary of the review")
    sentiment: Literal["pos", "neg"] = Field(description="The sentiment of the review")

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

result_pydantic = structured_model.invoke(review)


# This converts the Pydantic model to JSON 
result_json = result_pydantic.model_dump_json()
data = json.loads(result_json)

# convert Pydantic model to dictionary
result_dict = result_pydantic.model_dump()

# print(result_dict['summary'])

# convert json to pydantic model
# result_from_json = Review.model_validate_json(result_json)

# print(result)
print(data['summary'])
print(data['pros'])
print(data['cons'])
print(data['key_themes'])
print(data['sentiment'])