# frontend.py
import os
import streamlit as st

from RAG_Ingest import ingest_directory
from RAG_Ask import ask_query

st.set_page_config(page_title="RAG Frontend", layout="wide")
st.title("RAG over your docs (pdf/docx/txt)")

env_token = os.environ.get("HUGGINGFACEHUB_API_TOKEN", "")

with st.sidebar:
    st.header("Index / Model")

    docs_dir = st.text_input("Docs directory path (server path)", value="./docs")
    reset_index = st.checkbox("Clear old index (reset collection) before ingest", value=False)

    model_id = st.text_input("HF model id", value="meta-llama/Llama-3.1-8B-Instruct")
    k = st.number_input("Top-k chunks", min_value=1, max_value=10, value=4)
    max_tokens = st.number_input("Max tokens", min_value=32, max_value=1024, value=256)
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.1, step=0.05)

    st.subheader("Auth")
    token_input = st.text_input(
        "HF API token (optional)",
        value="",
        type="password",  # masks input [web:413]
        help="If left empty, the app will use HUGGINGFACEHUB_API_TOKEN from the environment.",
    )

    # choose token: UI overrides env if provided
    hf_token = token_input.strip() if token_input.strip() else (env_token.strip() if env_token else "")

    if not hf_token:
        st.warning("No token provided (UI empty and env var not set).")

    if st.button("Ingest / Rebuild", type="primary"):
        with st.spinner("Indexing documents..."):
            stats = ingest_directory(docs_dir, reset=reset_index)
        if stats["reset"]:
            st.success(f"Cleared old index + indexed {stats['docs']} docs into {stats['chunks']} chunks.")
        else:
            st.success(f"Indexed {stats['docs']} docs into {stats['chunks']} chunks.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])

q = st.chat_input("Ask a question...")
if q:
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.write(q)

    try:
        with st.spinner("Retrieving + generating..."):
            out = ask_query(
                q,
                model_id=model_id,
                k=int(k),
                max_tokens=int(max_tokens),
                temperature=float(temperature),
                hf_token=hf_token,   # <-- pass token override
            )

        st.session_state.messages.append({"role": "assistant", "content": out["answer"]})
        with st.chat_message("assistant"):
            st.write(out["answer"])

        with st.expander("Sources"):
            for s in out["sources"]:
                if s["page"] is None:
                    st.write(f"- {s['source']}")
                else:
                    st.write(f"- {s['source']} (page {s['page']})")

    except Exception as e:
        st.error(str(e))
