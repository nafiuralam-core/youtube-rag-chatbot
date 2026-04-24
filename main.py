import streamlit as st

from src.utils import extract_video_id
from src.transcript_loader import fetch_youtube_transcript
from src.text_chunker import chunk_transcript
from src.vector_store import create_vector_store, load_vector_store
from src.rag_graph import build_rag_graph


st.set_page_config(
    page_title="YouTube RAG Chatbot",
    page_icon="🎥",
    layout="wide"
)


# -----------------------------
# Session State
# -----------------------------
if "video_id" not in st.session_state:
    st.session_state.video_id = None

if "youtube_url" not in st.session_state:
    st.session_state.youtube_url = ""

if "vector_ready" not in st.session_state:
    st.session_state.vector_ready = False

if "transcript_preview" not in st.session_state:
    st.session_state.transcript_preview = ""

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "processing_status" not in st.session_state:
    st.session_state.processing_status = ""


# -----------------------------
# Helper Function
# -----------------------------
def process_transcript(transcript: str, video_id: str):
    """
    Chunk transcript and create vector database.
    """

    if not transcript or len(transcript.strip()) == 0:
        st.sidebar.error("Transcript is empty.")
        return

    with st.sidebar.status("Processing transcript...", expanded=True) as status:
        st.write("Hybrid chunking transcript...")
        chunks = chunk_transcript(transcript, video_id)

        st.write("Creating vector database...")
        create_vector_store(chunks, video_id)

        status.update(label="Video processed successfully!", state="complete")

    st.session_state.video_id = video_id
    st.session_state.vector_ready = True
    st.session_state.transcript_preview = transcript[:4000]
    st.session_state.chat_history = []
    st.session_state.processing_status = (
        f"Ready | Transcript characters: {len(transcript)} | Chunks: {len(chunks)}"
    )


# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.title("🎥 Video Setup")

    youtube_url = st.text_input(
        "Paste YouTube video URL:",
        placeholder="https://www.youtube.com/watch?v=..."
    )

    process_button = st.button("Process Video", use_container_width=True)

    if process_button:
        if not youtube_url:
            st.error("Please paste a YouTube URL.")
        else:
            video_id = extract_video_id(youtube_url)

            if not video_id:
                st.error("Invalid YouTube URL. Please paste a valid YouTube link.")
            else:
                try:
                    st.session_state.youtube_url = youtube_url
                    st.session_state.processing_status = "Fetching subtitle..."

                    with st.spinner("Fetching YouTube subtitle using yt-dlp..."):
                        transcript = fetch_youtube_transcript(video_id, youtube_url)

                    process_transcript(transcript, video_id)

                except Exception as error:
                    st.session_state.processing_status = ""
                    st.error(str(error))

    st.divider()

    if st.session_state.vector_ready:
        st.success(st.session_state.processing_status)
    else:
        st.info("Paste a YouTube link and process it first.")

    if st.session_state.transcript_preview:
        with st.expander("Transcript Preview"):
            st.write(st.session_state.transcript_preview)

    st.divider()

    st.header("Project Info")
    st.write("- yt-dlp")
    st.write("- Hybrid Chunking")
    st.write("- MiniLM Embeddings")
    st.write("- ChromaDB")
    st.write("- LangGraph")
    st.write("- Gemini")
    st.write("- Streamlit")


# -----------------------------
# Main Page
# -----------------------------
st.title("YouTube RAG Chatbot")
st.caption("Ask questions from the processed YouTube video transcript.")


# Show chat messages like ChatGPT
if not st.session_state.chat_history:
    with st.chat_message("assistant"):
        if st.session_state.vector_ready:
            st.write("Video is ready. Ask me anything about this video.")
        else:
            st.write("Please process a YouTube video from the sidebar first.")


for chat in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(chat["question"])

    with st.chat_message("assistant"):
        st.write(chat["answer"])

        with st.expander("Retrieved transcript chunks"):
            for chunk_index, doc in enumerate(chat["documents"], start=1):
                st.markdown(f"**Chunk {chunk_index}:**")
                st.write(doc.page_content)


# Chat input at bottom
user_question = st.chat_input("Ask a question about the video...")

if user_question:
    if not st.session_state.vector_ready:
        with st.chat_message("assistant"):
            st.warning("Please process a YouTube video from the sidebar first.")
    else:
        with st.chat_message("user"):
            st.write(user_question)

        try:
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    vector_store = load_vector_store(st.session_state.video_id)
                    rag_graph = build_rag_graph()

                    result = rag_graph.invoke({
                        "question": user_question,
                        "documents": [],
                        "answer": "",
                        "vector_store": vector_store
                    })

                st.write(result["answer"])

                with st.expander("Retrieved transcript chunks"):
                    for chunk_index, doc in enumerate(result["documents"], start=1):
                        st.markdown(f"**Chunk {chunk_index}:**")
                        st.write(doc.page_content)

            st.session_state.chat_history.append({
                "question": user_question,
                "answer": result["answer"],
                "documents": result["documents"]
            })

        except Exception as error:
            with st.chat_message("assistant"):
                st.error(str(error))