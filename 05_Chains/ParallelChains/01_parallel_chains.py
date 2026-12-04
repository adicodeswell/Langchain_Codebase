from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv()

model1 = ChatGroq(model="openai/gpt-oss-20b")

model2 = ChatGroq(model="openai/gpt-oss-20b")

prompt1 = PromptTemplate(
    template="Generate short and simple notes from the followind text \n {text}",
    input_variables=['text']
)

prompt2 = PromptTemplate(
    template='Generate 5 short question answers from the following text \n {text}',
    input_variables=['text']
)

prompt3 = PromptTemplate(
    template="Merge the provided notes and quiz into a single document \n notes: {notes} and quiz: {quiz}",
    input_variables=['notes', 'quiz']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'notes': prompt1 | model1 | parser,
    'quiz': prompt2 | model2 | parser
})

merge_chain = prompt3 | model1 | parser

chain = parallel_chain | merge_chain

text = """
Support vector machines (SVMs) are supervised learning models with associated learning algorithms that analyze data for classification and regression analysis. Developed at AT&T Bell Laboratories by Vladimir Vapnik and colleagues, SVMs are based on the concept of decision planes that define decision boundaries. A decision plane separates a set of objects having different class memberships. SVMs are effective in high-dimensional spaces and are versatile, as different kernel functions can be specified for the decision function. Common kernels include linear, polynomial, and radial basis function (RBF). SVMs are widely used in applications such as image recognition, bioinformatics, and text categorization."""

result = chain.invoke({'text': text})

print(result)

chain.get_graph().print_ascii()