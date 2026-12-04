from langchain_huggingface import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

text = "The prime minister of India is Narendra Modi."

result = embedding_model.embed_query(text)
print(str(result))