import tempfile
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-20b"
MIN_RELEVANCE_SCORE = 0.45
TOP_K_DEFAULT = 3
SYSTEM_PROMPT = """
You are a retrieval-based assistant.
Answer only from the provided context.
If the answer cannot be found in the provided context, respond exactly:
I am trained on uploaded document so we have no information.
Do not invent answers or use outside knowledge.
"""


def create_vectorstore(pdf_path: str) -> InMemoryVectorStore:
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    docs = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return InMemoryVectorStore.from_documents(documents=docs, embedding=embeddings)


def save_uploaded_pdf(uploaded_file) -> str:
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    temp_file.write(uploaded_file.read())
    temp_file.flush()
    temp_file.close()
    return temp_file.name


def get_context_for_query(query: str, vectorstore: InMemoryVectorStore, top_k: int = TOP_K_DEFAULT, min_score: float = MIN_RELEVANCE_SCORE):
    results = vectorstore.similarity_search_with_score(query=query, k=top_k)
    if not results:
        return None, []

    docs_with_scores = [(doc, score) for doc, score in results]
    best_score = docs_with_scores[0][1]
    if best_score < min_score:
        return None, docs_with_scores

    context = "\n\n".join(doc.page_content for doc, _ in docs_with_scores)
    return context, docs_with_scores


def create_llm(temperature: float = 0.0) -> ChatGroq:
    return ChatGroq(model=LLM_MODEL, temperature=temperature)


def answer_from_document(llm: ChatGroq, query: str, context: str) -> str:
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}"),
    ]

    response = llm.generate(messages=[messages])
    generation = response.generations[0][0]
    return getattr(generation.message, "content", None) or getattr(generation, "text", "")


def get_default_pdf_path() -> str:
    default_path = Path("raghav.pdf")
    if default_path.exists():
        return str(default_path)
    raise FileNotFoundError("No default PDF found. Please upload a PDF file.")
