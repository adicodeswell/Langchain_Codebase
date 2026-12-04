import json

from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from typing import Optional, Annotated, Literal
from dotenv import load_dotenv

load_dotenv()


# Json Schema
json_schema = {
    "title": "ProductReview",
    "description": "This example demonstrates how to use Pydantic models to structure the output of a language model. The model is designed to analyze a product review and extract key information such as summary, pros, cons, key themes, and sentiment.",
    "type": "object",
    "properties": {
        "summary": {
            "type": "string",
            "description": "A brief summary of the product review."
        },
        "pros": {
            "type": "array",
            "items": {
                "type": "string"
            },
            "description": "A list of positive aspects mentioned in the review."
        },
        "cons": {
            "type": "array",
            "items": {
                "type": "string"
            },
            "description": "A list of negative aspects mentioned in the review."
        },
        "key_themes": {
            "type": "array",
            "items": {
                "type": "string"
            },
            "description": "A list of key themes or topics discussed in the review."
        },
        "sentiment": {
            "type": "string",
            "enum": ["positive", "negative", "neutral"],
            "description": "The overall sentiment of the review."
        }
    },
    "required": ["summary", "pros", "cons", "key_themes", "sentiment"]
}

model = ChatGroq(model="openai/gpt-oss-20b")

structured_model = model.with_structured_output(json_schema, method="json_schema")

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


print(result)