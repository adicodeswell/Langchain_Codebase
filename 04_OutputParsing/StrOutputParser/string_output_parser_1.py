from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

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

parser = StrOutputParser()

# this is basically a pipeline where we will execute the complete flow
chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({"topic_input": "Black Hole"})

print(result)