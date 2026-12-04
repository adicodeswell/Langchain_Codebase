from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """Artificial Intelligence (AI) is a branch of computer science that focuses on building systems capable of performing tasks that typically require human intelligence. These tasks include reasoning, learning, problem-solving, and understanding natural language.

Machine Learning (ML) is a subset of AI that enables computers to learn patterns from data without being explicitly programmed. Deep Learning is a subset of Machine Learning that uses neural networks with multiple layers to process complex information.

Large Language Models (LLMs) are deep learning models trained on massive amounts of textual data. They can generate text, answer questions, summarize documents, and assist with programming."""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=10
)

result = splitter.split_text(text)

print(result)