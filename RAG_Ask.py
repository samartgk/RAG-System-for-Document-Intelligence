# RAG_Ask.py
import os
from typing import Optional

from huggingface_hub import InferenceClient

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

PERSIST_DIR = "./chroma_store"
COLLECTION = "docs"

MODEL_ID_DEFAULT = "meta-llama/Llama-3.1-8B-Instruct"
SYSTEM_MSG = "Answer using ONLY the provided context. If not in context, say you don't know."


def _get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )


def _format_context(docs):
    parts = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page")
        header = f"[{i}] {src}" if page is None else f"[{i}] {src} (page {page})"
        parts.append(header + "\n" + (d.page_content or ""))
    return "\n\n".join(parts)


def ask_query(
    query: str,
    persist_dir: str = PERSIST_DIR,
    collection: str = COLLECTION,
    model_id: str = MODEL_ID_DEFAULT,
    k: int = 4,
    max_tokens: int = 256,
    temperature: float = 0.1,
    hf_token: Optional[str] = None,
):
    """
    Retrieve top-k chunks from Chroma and answer using Hugging Face chat completion.

    Token selection:
    - If hf_token is provided (non-empty), use it.
    - Else use env var HUGGINGFACEHUB_API_TOKEN.
    """
    token = (hf_token.strip() if hf_token else "") or (os.environ.get("HUGGINGFACEHUB_API_TOKEN", "").strip())
    if not token:
        raise RuntimeError("Provide HF token in Streamlit UI or set HUGGINGFACEHUB_API_TOKEN.")

    db = Chroma(
        persist_directory=persist_dir,
        collection_name=collection,
        embedding_function=_get_embeddings(),
    )
    retriever = db.as_retriever(search_kwargs={"k": int(k)})

    # Retriever is a runnable; use invoke(). [web:155]
    docs = retriever.invoke(query)

    context = _format_context(docs)
    user_msg = f"""Question: {query}

Context:
{context}
"""

    # InferenceClient accepts token (aliased as api_key). [web:331]
    client = InferenceClient(token=token)

    # Use chat completions (conversational). [web:425]
    resp = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=int(max_tokens),
        temperature=float(temperature),
    )

    msg = resp.choices[0].message
    answer = msg["content"] if isinstance(msg, dict) else msg.content

    sources = []
    for d in docs:
        sources.append(
            {
                "source": d.metadata.get("source", "unknown"),
                "page": d.metadata.get("page"),
            }
        )

    return {"answer": answer, "sources": sources}


if __name__ == "__main__":
    q = input("Question: ").strip()
    out = ask_query(q)
    print("\nAnswer:\n", out["answer"])
    print("\nSources:")
    for s in out["sources"]:
        if s["page"] is None:
            print("-", s["source"])
        else:
            print(f"- {s['source']} (page {s['page']})")
