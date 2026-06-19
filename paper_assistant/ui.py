from pathlib import Path
import shutil
import time

import httpx
import streamlit as st

from .config import Settings
from .rag import PaperAssistant


def _assistant() -> PaperAssistant:
    return PaperAssistant(Settings())


def run() -> None:
    st.set_page_config(page_title="Paper Assistant", page_icon=":books:", layout="wide")
    st.title("Paper Assistant")
    st.caption("Ask grounded questions across your local PDF collection using Mistral-7B.")
    assistant = _assistant()

    with st.sidebar:
        st.header("Document library")
        uploads = st.file_uploader("Add PDF files", type="pdf", accept_multiple_files=True)
        if uploads:
            for upload in uploads:
                destination = assistant.settings.documents_dir / Path(upload.name).name
                with destination.open("wb") as output:
                    shutil.copyfileobj(upload, output)
            st.success(f"Saved {len(uploads)} PDF(s).")

        pdfs = sorted(assistant.settings.documents_dir.glob("*.pdf"))
        if st.button("Index documents", type="primary", disabled=not pdfs, use_container_width=True):
            try:
                started = time.perf_counter()
                with st.spinner("Reading and embedding PDFs..."):
                    documents, chunks = assistant.ingest(pdfs)
                st.success(f"Indexed {documents} document(s), {chunks} chunks in {time.perf_counter() - started:.1f}s.")
            except (httpx.HTTPError, KeyError) as exc:
                st.error(f"Ollama request failed. Is Ollama running with the required models? {exc}")

        documents, chunks = assistant.store.stats()
        first, second = st.columns(2)
        first.metric("Documents", documents)
        second.metric("Chunks", chunks)
        queries, average_retrieval, average_generation = assistant.store.performance()
        st.metric("Answered queries", queries)
        if queries:
            st.caption(f"Average retrieval: {average_retrieval:.0f} ms")
            st.caption(f"Average generation: {average_generation:.0f} ms")
        st.caption(f"Chat: `{assistant.settings.chat_model}`")
        st.caption(f"Embeddings: `{assistant.settings.embedding_model}`")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a question about your papers")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching papers and thinking..."):
                    answer = assistant.ask(question)
                st.markdown(answer.text)
                if answer.sources:
                    with st.expander("Sources and performance"):
                        st.caption(f"Retrieval: {answer.retrieval_ms:.0f} ms | Generation: {answer.generation_ms:.0f} ms")
                        for source in answer.sources:
                            st.markdown(f"**{source.document}, page {source.page}** | similarity {source.score:.3f}")
                            st.write(source.text)
                st.session_state.messages.append({"role": "assistant", "content": answer.text})
            except (httpx.HTTPError, KeyError) as exc:
                st.error(f"Could not reach Ollama: {exc}")
