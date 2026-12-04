from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore

# Swap with HuggingFaceEmbeddings or GoogleGenerativeAIEmbeddings when installed
embedding_model = DeterministicFakeEmbedding(size=32)

docs = [
    Document(page_content="LangChain helps developers build applications powered by LLMs."),
    Document(page_content="Embeddings convert text into dense vectors for semantic search."),
    Document(page_content="Chroma and FAISS are popular vector databases used in RAG."),
    Document(page_content="Cricket is a popular bat-and-ball sport played worldwide."),
]

vector_store = InMemoryVectorStore.from_documents(
    documents=docs,
    embedding=embedding_model
)

# Convert vector store into a Runnable retriever
retriever = vector_store.as_retriever(
    search_type="similarity",  # or "mmr" for Maximal Marginal Relevance
    search_kwargs={"k": 2}
)

query = "What is LangChain used for?"
results = retriever.invoke(query)

for i, doc in enumerate(results, start=1):
    print(f"Result {i}: {doc.page_content}")
