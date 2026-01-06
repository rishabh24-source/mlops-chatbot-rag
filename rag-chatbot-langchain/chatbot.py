import streamlit as st

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ---------------- CONFIG ----------------
DATA_PATH = "data"
CHROMA_PATH = "chroma_db"

st.set_page_config(page_title="RAG Chatbot (Free)", layout="wide")
st.title("📚 RAG Chatbot (100% Free – No OpenAI)")

# ---------------- SESSION STATE ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None


# ---------------- EMBEDDINGS (FREE) ----------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ---------------- LLM (FREE – LOCAL) ----------------
model_id = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSeq2SeqLM.from_pretrained(model_id)

pipe = pipeline(
    "text2text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=256
)

llm = HuggingFacePipeline(pipeline=pipe)


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("⚙️ Controls")

    if st.button("📥 Ingest Documents"):
        with st.spinner("Ingesting documents..."):
            loader = DirectoryLoader(
                DATA_PATH,
                glob="**/*.pdf",
                loader_cls=PyPDFLoader
            )

            documents = loader.load()

            if not documents:
                st.error("❌ No PDF files found in data/ folder")
            else:
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )

                chunks = splitter.split_documents(documents)

                vector_store = Chroma.from_documents(
                    documents=chunks,
                    embedding=embeddings,
                    persist_directory=CHROMA_PATH
                )

                st.session_state.vector_store = vector_store
                st.success(f"✅ Ingested {len(chunks)} chunks successfully")

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()


# ---------------- LOAD VECTOR STORE ----------------
if st.session_state.vector_store is None:
    try:
        st.session_state.vector_store = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embeddings
        )
    except:
        st.warning("⚠️ No vector store found. Please ingest documents first.")


# ---------------- CHAT HISTORY ----------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ---------------- HELPER ----------------
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# ---------------- CHAT INPUT ----------------
i# ---------------- CHAT INPUT ----------------
if prompt := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if st.session_state.vector_store is None:
            st.error("Please ingest documents first.")
        else:
            with st.spinner("Thinking..."):
                retriever = st.session_state.vector_store.as_retriever(
                    search_kwargs={"k": 10}
                )

                template = """
You are an academic assistant.

IMPORTANT RULES:
- Answer ONLY using the provided context.
- Do NOT use outside knowledge.
- Do NOT add information not present in the document.
- If information is missing, say:
  "The document does not provide sufficient details."

INSTRUCTIONS FOR ANSWER:
- Write a DETAILED answer.
- Use clear explanations.
- Use proper definitions.
- If the context contains multiple points, explain each point.
- Use paragraphs or bullet points if needed.

Context:
{context}

Question:
{question}

Detailed Answer (strictly from document):
"""

                prompt_template = ChatPromptTemplate.from_template(template)

                chain = (
                    {
                        "context": retriever | format_docs,
                        "question": RunnablePassthrough()
                    }
                    | prompt_template
                    | llm
                    | StrOutputParser()
                )

                response = chain.invoke(prompt)

                st.markdown(response)

                st.session_state.messages.append(
                    {"role": "assistant", "content": response}
                )

