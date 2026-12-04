from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

paper = input("Enter research paper topic: ")
style = input("Enter style (e.g., Beginner, Technical, Code-Oriented): ")
length = input("Enter length (e.g., Short, Medium, Long): ")

template = PromptTemplate(
    template="""
Please summarize the research paper titled "{paper_input}" with the following specifications:
Explanation Style: {style_input}
Explanation Length: {length_input}

1. Include simple explanations or mathematical/code details if relevant to the style.
2. If certain information is not available in the paper, say "Insufficient information available" instead of guessing.
""",
    input_variables=["paper_input", "style_input", "length_input"],
    validate_template=True,
)

prompt = template.invoke(
    {
        "paper_input": paper,
        "style_input": style,
        "length_input": length,
    }
)

result = model.invoke(prompt)
print(result.content)
