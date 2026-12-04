from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore

# Swap with HuggingFaceEmbeddings or GoogleGenerativeAIEmbeddings when installed
embedding_model = DeterministicFakeEmbedding(size=32)

docs = [
    Document(
        page_content="Virat Kohli is one of the most successful and consistent batsmen in IPL history.",
        metadata={"team": "Royal Challengers Bengaluru"}
    ),
    Document(
        page_content="Rohit Sharma is the most successful captain in IPL history, leading Mumbai Indians to five titles.",
        metadata={"team": "Mumbai Indians"}
    ),
    Document(
        page_content="MS Dhoni, famously known as Captain Cool, has led Chennai Super Kings to multiple IPL trophies.",
        metadata={"team": "Chennai Super Kings"}
    ),
    Document(
        page_content="Jasprit Bumrah is considered one of the best fast bowlers in T20 cricket.",
        metadata={"team": "Mumbai Indians"}
    ),
]

# Create vector store and add documents
vector_store = InMemoryVectorStore.from_documents(
    documents=docs,
    embedding=embedding_model
)

# 1. Basic similarity search
results = vector_store.similarity_search("Who among these are a bowler?", k=2)
print("Similarity Search:")
for doc in results:
    print(doc.page_content, "|", doc.metadata)

# 2. Similarity search with scores
scored_results = vector_store.similarity_search_with_score("Who is Captain Cool?", k=2)
print("\nWith Scores:")
for doc, score in scored_results:
    print(f"Score: {score:.4f} -> {doc.page_content}")
