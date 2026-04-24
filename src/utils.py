from urllib.parse import urlparse, parse_qs


def extract_video_id(url: str) -> str | None:
    """
    Extract YouTube video ID from different YouTube URL formats.

    Supported:
    - https://www.youtube.com/watch?v=VIDEO_ID
    - https://youtu.be/VIDEO_ID
    - https://www.youtube.com/embed/VIDEO_ID
    - https://youtube.com/shorts/VIDEO_ID
    """

    parsed_url = urlparse(url)

    hostname = parsed_url.hostname

    if hostname in ["www.youtube.com", "youtube.com", "m.youtube.com"]:
        if parsed_url.path == "/watch":
            return parse_qs(parsed_url.query).get("v", [None])[0]

        if parsed_url.path.startswith("/embed/"):
            return parsed_url.path.split("/")[2]

        if parsed_url.path.startswith("/shorts/"):
            return parsed_url.path.split("/")[2]

    if hostname == "youtu.be":
        return parsed_url.path.strip("/")

    return None