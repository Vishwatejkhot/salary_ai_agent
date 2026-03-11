from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores.faiss import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

loader = TextLoader("rag/knowledge.txt")
docs = loader.load()

embeddings = HuggingFaceEmbeddings()

vector_db = FAISS.from_documents(docs, embeddings)

vector_db.save_local("rag/vector_db")

print("Vector database saved")