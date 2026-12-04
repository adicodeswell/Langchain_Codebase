from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

# 1st prompt -> detailed report
template1 = PromptTemplate(
    template="""
You are a research assistant. Please provide a detailed report on the topic "{topic_input}" with the following specifications:
1. Include simple explanations or mathematical/code details if relevant to the style.
2. If certain information is not available, say "Insufficient information available" instead of guessing.
""",
    input_variables=["topic_input"],
    validate_template=True,
)


# second prompt -> summary of the report
template2 = PromptTemplate(
    template="""
You are a research assistant. Please provide a 5 line summary of the following detailed report "{report_input}"  with the following specifications:
1. Include simple explanations or mathematical/code details if relevant to the style.""",
    input_variables=["report_input"],
    validate_template=True,
)



prompt1 = template1.invoke({"topic_input": "Quantum Computing"})
result1 = model.invoke(prompt1)
prompt2 = template2.invoke({"report_input": result1})
result2 = model.invoke(prompt2)

print("Detailed Report:\n", result1.content)
print("\nSummary:\n", result2.content)