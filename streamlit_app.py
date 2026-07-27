import streamlit as st
from pathlib import Path
from rag_system import (
    create_vectorstore,
    save_uploaded_pdf,
    create_llm,
    get_context_for_query,
    answer_from_document,
    get_default_pdf_path,
)

st.set_page_config(
    page_title="Document-RAG Web App",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Document-based RAG Assistant")
st.write(
    "Upload a PDF or use the default document, then ask questions and receive answers based only on the uploaded content."
)

with st.sidebar:
    st.header("Usage")
    st.markdown(
        "1. Upload a PDF or use the default `raghav.pdf` file.\n"
        "2. Ask a question in the text box.\n"
        "3. Answers come only from the uploaded document."
    )
    st.markdown("---")

uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])
use_default = st.checkbox("Use default PDF file", value=uploaded_file is None)

pdf_path = None
if uploaded_file is not None:
    pdf_path = save_uploaded_pdf(uploaded_file)
elif use_default:
    try:
        pdf_path = get_default_pdf_path()
    except FileNotFoundError as exc:
        st.error(str(exc))

if pdf_path:
    st.success(f"Using PDF: `{Path(pdf_path).name}`")

question = st.text_area("Ask a question about the document", height=140)
if st.button("Get Answer"):
    if not pdf_path:
        st.warning("Please upload a PDF or enable use of the default PDF.")
    elif not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Processing query..."):
            vectorstore = create_vectorstore(pdf_path)
            llm = create_llm()
            context, docs_with_scores = get_context_for_query(question, vectorstore)
            if context is None:
                st.error("I am trained on uploaded document so we have no information.")
            else:
                answer = answer_from_document(llm, question, context)
                st.subheader("Answer")
                st.write(answer)
                st.markdown("---")
                st.subheader("Retrieved Document Passages")
                for idx, (doc, score) in enumerate(docs_with_scores, start=1):
                    st.markdown(f"**Passage {idx}** (score: {score:.3f})")
                    st.write(doc.page_content)
