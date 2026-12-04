from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema
load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

schema = [
    ResponseSchema(name='fact_1', description='fact_1 about the topic'),
    ResponseSchema(name='fact_2', description='fact_2 about the topic'),
    ResponseSchema(name='fact_3', description='fact_3 about the topic'),
]

parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template="Give 3 facts about the topic {topic} \n {format_instructions}",
    input_variables=['topic'],
    partial_variables={'format_instructions': parser.get_format_instructions()}
)


chain = template | model | parser

final_result = chain.invoke({'topic':'black holes'})

print(final_result)