from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


CHROMA_DIR = "./chroma_db"


def get_embedding_model():
    """
    Local embedding model using Sentence Transformers.
    No API key needed.

    Model:
    sentence-transformers/all-MiniLM-L6-v2
    """

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True
        }
    )


def get_collection_name(video_id: str) -> str:
    """
    Chroma collection names should be safe.
    """

    return f"youtube_{video_id}".replace("-", "_")


def create_vector_store(chunks, video_id: str):
    """
    Create Chroma vector database from transcript chunks.
    """

    embeddings = get_embedding_model()
    collection_name = get_collection_name(video_id)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=CHROMA_DIR
    )

    return vector_store


def load_vector_store(video_id: str):
    """
    Load existing Chroma collection for a video.
    """

    embeddings = get_embedding_model()
    collection_name = get_collection_name(video_id)

    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR
    )

    return vector_store