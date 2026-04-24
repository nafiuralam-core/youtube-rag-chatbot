from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings


def get_embedding_model():
    """
    Local embedding model for semantic chunking.
    No Google API key needed.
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


def recursive_split_large_chunk(
    document: Document,
    max_chunk_size: int = 1200,
    chunk_overlap: int = 150
):
    """
    If semantic chunk is too large,
    split it again using RecursiveCharacterTextSplitter.
    """

    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    return recursive_splitter.split_documents([document])


def chunk_transcript(
    transcript_text: str,
    video_id: str,
    semantic_breakpoint_type: str = "percentile",
    semantic_breakpoint_threshold: int = 85,
    max_chunk_size: int = 1200,
    chunk_overlap: int = 150
):
    """
    Hybrid chunking:

    Step 1:
    Semantic chunking using MiniLM embeddings.

    Step 2:
    If any semantic chunk is bigger than max_chunk_size,
    split it again using RecursiveCharacterTextSplitter.
    """

    original_document = Document(
        page_content=transcript_text,
        metadata={
            "source": "youtube",
            "video_id": video_id
        }
    )

    embedding_model = get_embedding_model()

    semantic_splitter = SemanticChunker(
        embeddings=embedding_model,
        breakpoint_threshold_type=semantic_breakpoint_type,
        breakpoint_threshold_amount=semantic_breakpoint_threshold
    )

    semantic_chunks = semantic_splitter.split_documents([original_document])

    final_chunks = []

    for index, semantic_chunk in enumerate(semantic_chunks):
        semantic_chunk.metadata.update({
            "chunking_method": "semantic",
            "semantic_chunk_index": index
        })

        if len(semantic_chunk.page_content) > max_chunk_size:
            smaller_chunks = recursive_split_large_chunk(
                document=semantic_chunk,
                max_chunk_size=max_chunk_size,
                chunk_overlap=chunk_overlap
            )

            for sub_index, small_chunk in enumerate(smaller_chunks):
                small_chunk.metadata.update({
                    "chunking_method": "semantic_then_recursive",
                    "semantic_chunk_index": index,
                    "recursive_sub_chunk_index": sub_index
                })

            final_chunks.extend(smaller_chunks)

        else:
            final_chunks.append(semantic_chunk)

    return final_chunks