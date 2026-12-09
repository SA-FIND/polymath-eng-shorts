"""Voice synthesis (edge-tts), phrase-grouped SRT captions, and FFmpeg MP4 assembly."""

from __future__ import annotations

import asyncio
import inspect
import shutil
import subprocess
from pathlib import Path
from typing import Any

from src.script_gen import GeneratedScript

DEFAULT_TTS_VOICE = "en-US-AndrewNeural"
DEFAULT_TTS_RATE = "+4%"


class MediaToolchainError(RuntimeError):
    """Raised when ffmpeg/ffprobe are unavailable or return a failing exit status."""


def ensure_ffmpeg_available() -> tuple[str, str]:
    """Verify both ffmpeg and ffprobe exist on PATH and return their executable paths."""
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    missing = [
        name for name, path in (("ffmpeg", ffmpeg_bin), ("ffprobe", ffprobe_bin)) if path is None
    ]
    if missing:
        raise MediaToolchainError(
            f"Missing required media binaries on PATH: {', '.join(missing)}. "
            "Install FFmpeg (e.g. `winget install Gyan.FFmpeg`) and ensure both ffmpeg and ffprobe are on PATH."
        )
    assert ffmpeg_bin is not None and ffprobe_bin is not None
    return ffmpeg_bin, ffprobe_bin


def escape_ffmpeg_filter_path(path: Path | str) -> str:
    """Escape a filesystem path for FFmpeg libavfilter arguments (Windows-safe)."""
    posix = str(path).replace("\\", "/")
    posix = posix.replace(":", r"\:")
    posix = posix.replace("'", r"\'")
    return posix


def probe_audio_duration(audio_path: Path, ffprobe_bin: str = "ffprobe") -> float:
    """Return exact duration in seconds of an audio file via ffprobe."""
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise MediaToolchainError(
            f"ffprobe failed on {audio_path}: {proc.stderr.strip()}"
        )
    try:
        duration = float(proc.stdout.strip())
    except ValueError as exc:
        raise MediaToolchainError(
            f"Could not parse ffprobe duration {proc.stdout!r} for {audio_path}"
        ) from exc
    if duration <= 0.0:
        raise MediaToolchainError(f"Non-positive audio duration {duration}s for {audio_path}")
    return duration


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as SRT timestamp HH:MM:SS,mmm."""
    total_ms = max(0, int(round(seconds * 1000.0)))
    ms = total_ms % 1000
    total_sec = total_ms // 1000
    sec = total_sec % 60
    total_min = total_sec // 60
    minutes = total_min % 60
    hours = total_min // 60
    return f"{hours:02d}:{minutes:02d}:{sec:02d},{ms:03d}"


def group_word_cues(
    word_timings: list[dict[str, Any]],
    fallback_text: str,
    scene_start: float,
    scene_duration: float,
    max_words_per_cue: int = 5,
    max_chars_per_cue: int = 34,
) -> list[dict[str, Any]]:
    """Group word boundaries into readable Shorts caption phrases, with proportional fallback."""
    if not word_timings:
        words = fallback_text.split()
        if not words:
            return []
        step = scene_duration / len(words)
        word_timings = [
            {
                "text": w,
                "start": i * step,
                "end": (i + 1) * step,
            }
            for i, w in enumerate(words)
        ]

    cues: list[dict[str, Any]] = []
    buf_words: list[str] = []
    cue_start: float | None = None
    cue_end: float = 0.0

    for item in word_timings:
        token = str(item["text"]).strip()
        if not token:
            continue
        w_start = scene_start + float(item["start"])
        w_end = scene_start + max(float(item["end"]), float(item["start"]) + 0.08)

        projected = " ".join([*buf_words, token])
        if buf_words and (
            len(buf_words) >= max_words_per_cue or len(projected) > max_chars_per_cue
        ):
            assert cue_start is not None
            cues.append(
                {
                    "start": cue_start,
                    "end": max(cue_end, cue_start + 0.12),
                    "text": " ".join(buf_words),
                }
            )
            buf_words = [token]
            cue_start = w_start
            cue_end = w_end
        else:
            if cue_start is None:
                cue_start = w_start
            buf_words.append(token)
            cue_end = w_end

    if buf_words and cue_start is not None:
        cues.append(
            {
                "start": cue_start,
                "end": min(scene_start + scene_duration, max(cue_end, cue_start + 0.15)),
                "text": " ".join(buf_words),
            }
        )

    return cues


def build_srt_text(cues: list[dict[str, Any]]) -> str:
    """Serialize caption cues into valid SubRip (.srt) format."""
    blocks: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        start_ts = format_srt_timestamp(float(cue["start"]))
        end_ts = format_srt_timestamp(float(cue["end"]))
        blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{cue['text']}\n")
    return "\n".join(blocks)


async def _synthesize_scene_async(
    text: str,
    audio_path: Path,
    voice: str,
    rate: str,
) -> list[dict[str, Any]]:
    """Synthesize a single scene to MP3 via edge-tts and collect WordBoundary timings."""
    import edge_tts

    kwargs: dict[str, Any] = {"voice": voice, "rate": rate}
    sig = inspect.signature(edge_tts.Communicate.__init__)
    if "boundary" in sig.parameters:
        kwargs["boundary"] = "WordBoundary"

    communicate = edge_tts.Communicate(text, **kwargs)
    word_timings: list[dict[str, Any]] = []

    audio_path.parent.mkdir(parents=True, exist_ok=True)
    with audio_path.open("wb") as fh:
        async for chunk in communicate.stream():
            chunk_type = chunk.get("type")
            if chunk_type == "audio":
                fh.write(chunk["data"])
            elif chunk_type == "WordBoundary":
                offset_s = float(chunk["offset"]) / 10_000_000.0
                dur_s = float(chunk["duration"]) / 10_000_000.0
                word_timings.append(
                    {
                        "text": chunk["text"],
                        "start": offset_s,
                        "end": offset_s + dur_s,
                    }
                )

    return word_timings


def synthesize_script_audio(
    script: GeneratedScript,
    output_dir: Path,
    voice: str = DEFAULT_TTS_VOICE,
    rate: str = DEFAULT_TTS_RATE,
    ffprobe_bin: str = "ffprobe",
) -> tuple[list[Path], list[float], Path]:
    """Synthesize per-scene MP3 files, measure durations, and write captions.srt."""
    output_dir = Path(output_dir)
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    audio_paths: list[Path] = []
    durations: list[float] = []
    all_cues: list[dict[str, Any]] = []
    cursor = 0.0

    for scene in script.scenes:
        audio_path = audio_dir / f"scene_{scene.scene_index:02d}.mp3"
        word_timings = asyncio.run(
            _synthesize_scene_async(
                text=scene.narration,
                audio_path=audio_path,
                voice=voice,
                rate=rate,
            )
        )
        duration = probe_audio_duration(audio_path, ffprobe_bin=ffprobe_bin)
        scene_cues = group_word_cues(
            word_timings=word_timings,
            fallback_text=scene.narration,
            scene_start=cursor,
            scene_duration=duration,
        )
        all_cues.extend(scene_cues)
        audio_paths.append(audio_path)
        durations.append(duration)
        cursor += duration

    srt_path = output_dir / "captions.srt"
    srt_path.write_text(build_srt_text(all_cues), encoding="utf-8")
    return audio_paths, durations, srt_path


def write_slide_concat_manifest(
    slide_paths: list[Path],
    durations: list[float],
    manifest_path: Path,
) -> Path:
    """Write FFmpeg concat demuxer manifest aligning each slide to its scene audio."""
    if len(slide_paths) != len(durations) or not slide_paths:
        raise ValueError("slide_paths and durations must be non-empty and equal length.")

    lines: list[str] = []
    for slide, dur in zip(slide_paths, durations):
        resolved = str(slide.resolve()).replace("\\", "/").replace("'", r"'\''")
        lines.append(f"file '{resolved}'")
        lines.append(f"duration {dur:.4f}")

    # FFmpeg concat demuxer requires repeating the final file entry without duration
    last_resolved = str(slide_paths[-1].resolve()).replace("\\", "/").replace("'", r"'\''")
    lines.append(f"file '{last_resolved}'")

    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest_path


def assemble_video(
    slide_paths: list[Path],
    audio_paths: list[Path],
    durations: list[float],
    srt_path: Path,
    output_video_path: Path,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Assemble slides, concatenated audio, and burned-in captions into final_short.mp4."""
    output_video_path = Path(output_video_path)
    work_dir = output_video_path.parent
    work_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = write_slide_concat_manifest(
        slide_paths=slide_paths,
        durations=durations,
        manifest_path=work_dir / "concat_slides.txt",
    )

    n_audio = len(audio_paths)
    audio_concat_inputs = "".join(f"[{i}:a]" for i in range(1, n_audio + 1))

    # Run FFmpeg with cwd=work_dir so relative subtitle path avoids drive-colon issues;
    # still normalize via escape_ffmpeg_filter_path for nested paths.
    try:
        rel_srt = srt_path.resolve().relative_to(work_dir.resolve())
        srt_filter_arg = escape_ffmpeg_filter_path(rel_srt)
    except ValueError:
        srt_filter_arg = escape_ffmpeg_filter_path(srt_path.resolve())

    # libass defaults SRT PlayResY=288; MarginV=34 places captions cleanly around 12% from bottom
    # (above Shorts bottom title bar, below our attribution card at y=0.21).
    subtitle_style = (
        "FontName=DejaVu Sans,"
        "FontSize=10,"
        "Bold=1,"
        "PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H000B1220,"
        "BackColour=&H990B1220,"
        "BorderStyle=3,"
        "Outline=1,"
        "Shadow=0,"
        "MarginL=28,"
        "MarginR=28,"
        "MarginV=34,"
        "Alignment=2"
    )
    filter_complex = (
        f"{audio_concat_inputs}concat=n={n_audio}:v=0:a=1[aout];"
        f"[0:v]fps=30,scale=1080:1920:flags=lanczos,"
        f"subtitles='{srt_filter_arg}':force_style='{subtitle_style}'[vout]"
    )

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(manifest_path.resolve()),
    ]
    for ap in audio_paths:
        cmd.extend(["-i", str(ap.resolve())])

    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-shortest",
            str(output_video_path.resolve()),
        ]
    )

    proc = subprocess.run(cmd, cwd=str(work_dir), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise MediaToolchainError(
            f"FFmpeg video assembly failed (exit {proc.returncode}):\n{proc.stderr[-1200:]}"
        )

    return output_video_path


def render_video(
    script: GeneratedScript,
    slide_paths: list[Path],
    output_dir: Path,
    voice: str = DEFAULT_TTS_VOICE,
    rate: str = DEFAULT_TTS_RATE,
) -> dict[str, Any]:
    """Run full audio synthesis, subtitle generation, and MP4 assembly."""
    ffmpeg_bin, ffprobe_bin = ensure_ffmpeg_available()
    audio_paths, durations, srt_path = synthesize_script_audio(
        script=script,
        output_dir=output_dir,
        voice=voice,
        rate=rate,
        ffprobe_bin=ffprobe_bin,
    )
    video_path = assemble_video(
        slide_paths=slide_paths,
        audio_paths=audio_paths,
        durations=durations,
        srt_path=srt_path,
        output_video_path=Path(output_dir) / "final_short.mp4",
        ffmpeg_bin=ffmpeg_bin,
    )
    return {
        "video_path": video_path,
        "srt_path": srt_path,
        "audio_paths": audio_paths,
        "durations": durations,
        "total_duration_sec": round(sum(durations), 2),
    }
