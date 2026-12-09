"""Gated YouTube Data API v3 uploader defaulting to private for human review."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.calc import VerifiedBrief

YOUTUBE_UPLOAD_SCOPE = ["https://www.googleapis.com/auth/youtube.upload"]
VALID_PRIVACY_STATUSES = {"private", "unlisted", "public"}


def build_video_description(brief: VerifiedBrief) -> str:
    """Format YouTube description embedding boundary conditions and verified citations."""
    bc_block = "\n".join(f"- {item}" for item in brief.boundary_conditions)
    domain_tag = "".join(ch for ch in brief.domain.split("/")[0] if ch.isalnum())
    return (
        f"{brief.hook_question}\n\n"
        f"Takeaway: {brief.takeaway}\n\n"
        f"Trade-off: {brief.trade_off}\n\n"
        f"Boundary Conditions:\n{bc_block}\n\n"
        f"Primary Source:\n{brief.source.citation}\n{brief.source.locator}\n\n"
        f"#Shorts #Engineering #{domain_tag or 'Metallurgy'}"
    )


def upload_short(
    video_path: Path,
    brief: VerifiedBrief,
    client_secrets_path: Path = Path("client_secrets.json"),
    token_path: Path = Path("token.json"),
    privacy_status: str = "private",
    category_id: str = "28",
) -> dict[str, Any]:
    """Authenticate via OAuth and upload output/final_short.mp4 as private by default."""
    if privacy_status not in VALID_PRIVACY_STATUSES:
        raise ValueError(
            f"Invalid privacy_status {privacy_status!r}. Choose from {sorted(VALID_PRIVACY_STATUSES)}."
        )

    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found for upload: {video_path}")

    client_secrets_path = Path(client_secrets_path)
    token_path = Path(token_path)
    if not client_secrets_path.exists() and not token_path.exists():
        raise FileNotFoundError(
            f"Missing OAuth client secrets at {client_secrets_path}. "
            "Download desktop OAuth credentials from Google Cloud Console and place them at "
            "client_secrets.json (gitignored) before publishing."
        )

    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    creds: Credentials | None = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), YOUTUBE_UPLOAD_SCOPE)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(client_secrets_path), YOUTUBE_UPLOAD_SCOPE
            )
            creds = flow.run_local_server(port=0)
        token_path.write_text(creds.to_json(), encoding="utf-8")

    youtube = build("youtube", "v3", credentials=creds)
    body = {
        "snippet": {
            "title": brief.title[:100],
            "description": build_video_description(brief),
            "tags": ["Shorts", "Engineering", "MaterialsScience", "Metallurgy"],
            "categoryId": category_id,
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(str(video_path), mimetype="video/mp4", resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = request.execute()
    return response
