from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence

load_dotenv()

prompt1 = PromptTemplate(
    template="Write a job about {topic} \n output format: one line",
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template="Explain the following joke {joke} \n output format: one line",
    input_variables=['joke']
)

model = ChatGroq(model='openai/gpt-oss-20b')

parser = StrOutputParser()

joke_chain = RunnableSequence(prompt1, model, parser)

joke_res = joke_chain.invoke({'topic': 'AI'})
print(joke_res)

explain_chain = RunnableSequence(prompt2, model, parser)

print(explain_chain.invoke({'joke': joke_res}))