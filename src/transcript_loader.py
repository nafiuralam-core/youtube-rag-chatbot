import os
import re
import glob
import tempfile
import yt_dlp


def clean_vtt_text(vtt_content: str) -> str:
    """
    Clean VTT subtitle content and convert it into plain transcript text.
    """

    lines = vtt_content.splitlines()
    cleaned_lines = []

    for line in lines:
        line = line.strip()

        if not line:
            continue

        if line.startswith("WEBVTT"):
            continue

        if line.startswith("Kind:"):
            continue

        if line.startswith("Language:"):
            continue

        if "-->" in line:
            continue

        if line.isdigit():
            continue

        # Remove timestamp-like metadata
        if re.match(r"^\d{2}:\d{2}:\d{2}", line):
            continue

        # Remove html/vtt tags
        line = re.sub(r"<[^>]+>", "", line)

        # Remove duplicated empty lines
        if line:
            cleaned_lines.append(line)

    text = " ".join(cleaned_lines)

    # Decode common entities
    text = text.replace("&amp;", "&")
    text = text.replace("&lt;", "<")
    text = text.replace("&gt;", ">")
    text = text.replace("&quot;", '"')
    text = text.replace("&#39;", "'")

    # Remove repeated spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def fetch_youtube_transcript(video_id: str, video_url: str) -> str:
    """
    Fetch YouTube transcript using only yt-dlp.
    No youtube-transcript-api is used.

    This downloads subtitles only, not the video.
    """

    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_template = os.path.join(temp_dir, "%(id)s.%(ext)s")

            ydl_opts = {
                "skip_download": True,
                "writesubtitles": True,
                "writeautomaticsub": True,
                "subtitleslangs": ["en", "en-US", "en-GB"],
                "subtitlesformat": "vtt",
                "outtmpl": output_template,
                "quiet": True,
                "no_warnings": True,

                # Helpful for some YouTube blocking issues
                "extractor_args": {
                    "youtube": {
                        "player_client": ["android", "web"]
                    }
                },
            }

            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([video_url])

            subtitle_files = glob.glob(os.path.join(temp_dir, "*.vtt"))

            if not subtitle_files:
                raise Exception(
                    "No subtitle file found. This video may not have English subtitles."
                )

            subtitle_path = subtitle_files[0]

            with open(subtitle_path, "r", encoding="utf-8") as file:
                vtt_content = file.read()

            transcript_text = clean_vtt_text(vtt_content)

            if not transcript_text:
                raise Exception("Subtitle found, but transcript text is empty.")

            return transcript_text

    except Exception as error:
        raise Exception(
            "Could not fetch transcript from this YouTube link using yt-dlp.\n\n"
            "Possible reasons:\n"
            "- Video has no English subtitles\n"
            "- YouTube is asking for bot verification\n"
            "- The video is age-restricted or private\n"
            "- Your IP is temporarily blocked by YouTube\n\n"
            f"Original error:\n{str(error)}"
        )