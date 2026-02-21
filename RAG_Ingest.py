# RAG_Ingest.py
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

PERSIST_DIR = "./chroma_store"
COLLECTION = "docs"


def _get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )


def ingest_directory(
    docs_dir: str,
    persist_dir: str = PERSIST_DIR,
    collection: str = COLLECTION,
    reset: bool = False,
):
    """
    Ingest pdf/docx/txt under docs_dir (recursively) into a persistent Chroma collection.

    reset=True clears the existing collection first (fresh rebuild). [web:156]
    """
    if reset:
        # Clear the collection (safe "fresh rebuild") if it exists. [web:156]
        try:
            vs = Chroma(
                persist_directory=persist_dir,
                collection_name=collection,
                embedding_function=_get_embeddings(),
            )
            vs.reset_collection()
        except Exception:
            # If DB/collection doesn't exist yet, ignore.
            pass

    loaders = [
        DirectoryLoader(docs_dir, glob="**/*.txt", loader_cls=TextLoader, show_progress=True),
        DirectoryLoader(docs_dir, glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=True),
        DirectoryLoader(docs_dir, glob="**/*.docx", loader_cls=Docx2txtLoader, show_progress=True),
    ]
    docs = []
    for l in loaders:
        docs.extend(l.load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    # Persistence occurs via persist_directory; no db.persist() needed. [web:155]
    Chroma.from_documents(
        documents=chunks,
        embedding=_get_embeddings(),
        persist_directory=persist_dir,
        collection_name=collection,
    )

    return {
        "docs": len(docs),
        "chunks": len(chunks),
        "persist_dir": persist_dir,
        "collection": collection,
        "reset": reset,
    }


if __name__ == "__main__":
    import sys

    docs_dir = sys.argv[1] if len(sys.argv) > 1 else "./docs"
    reset = ("--reset" in sys.argv)
    out = ingest_directory(docs_dir, reset=reset)
    print(out)
