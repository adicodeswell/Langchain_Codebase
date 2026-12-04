from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel

load_dotenv()

prompt1 = PromptTemplate(
    template="Write a tweet about {topic}",
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template="Write a linkedin about {topic}",
    input_variables=['topic']
)


model = ChatGroq(model='openai/gpt-oss-20b')

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'tweet': RunnableSequence(prompt1, model, parser),
    'linkedin': RunnableSequence(prompt2, model, parser)
})

res = parallel_chain.invoke({'topic': 'AI'})

print(res['tweet'])
print(res['linkedin'])