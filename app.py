from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

# Load and vectorize the uploaded PDF once.
loader = PyPDFLoader("./raghav.pdf")
docs = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
docs = splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = InMemoryVectorStore.from_documents(documents=docs, embedding=embeddings)

MIN_RELEVANCE_SCORE = 0.45
TOP_K = 3

SYSTEM_PROMPT = """
You are a retrieval-based assistant.
Answer only from the provided context.
If the answer cannot be found in the provided context, respond exactly:
I am trained on uploaded document so we have no information.
Do not invent answers or use outside knowledge.
"""

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)


def get_context_for_query(query: str):
    results = vectorstore.similarity_search_with_score(query=query, k=TOP_K)
    if not results:
        return None

    docs_with_scores = [(doc, score) for doc, score in results]
    best_score = docs_with_scores[0][1]

    if best_score < MIN_RELEVANCE_SCORE:
        return None

    context = "\n\n".join(doc.page_content for doc, _ in docs_with_scores)
    return context


def answer_from_document(query: str):
    context = get_context_for_query(query)
    if context is None:
        return "I am trained on uploaded document so we have no information."

    message_list = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}"),
    ]

    response = llm.generate(messages=[message_list])
    generation = response.generations[0][0]
    return getattr(generation.message, "content", None) or getattr(generation, "text", "")


if __name__ == "__main__":
    query = " what is the skill set of comapany of HCL"
    print(answer_from_document(query))