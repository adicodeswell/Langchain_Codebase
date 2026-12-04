from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path='books',
    glob='*.pdf',
    loader_cls=PyPDFLoader
)

docs = loader.load()
# docs = loader.lazy_load() fetched one at a time when needed


# print(docs[0].page_content)
# print(docs[0].metadata)


# Try loading and lazy_loading
for document in docs:
    print(document.metadata)
