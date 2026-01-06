from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from uuid import uuid4

# configuration
DATA_PATH = "data"
CHROMA_PATH = "chroma_db"

# HuggingFace embeddings (FREE)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# vector store
vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings,
    persist_directory=CHROMA_PATH,
)

# load PDFs
loader = PyPDFDirectoryLoader(DATA_PATH)
raw_documents = loader.load()

# split documents
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=100,
)

chunks = text_splitter.split_documents(raw_documents)

# unique IDs
uuids = [str(uuid4()) for _ in range(len(chunks))]

# add to vector DB
vector_store.add_documents(documents=chunks, ids=uuids)

print("✅ Documents ingested successfully using HuggingFace embeddings")
