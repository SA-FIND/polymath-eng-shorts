"""CLI orchestrator for the polymath-eng-shorts verified pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from renderers import get_renderer
from src.calc import build_verified_brief
from src.publish import upload_short
from src.render import DEFAULT_TTS_RATE, DEFAULT_TTS_VOICE, render_video
from src.script_gen import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    GeneratedScript,
    generate_script,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Produce a source-verified engineering Short from a JSON fact card."
    )
    parser.add_argument(
        "fact_path",
        type=Path,
        help="Path to the verified fact card JSON (e.g., facts/met_hea_001.json).",
    )
    parser.add_argument(
        "--renderer",
        choices=("mpl", "manim"),
        default="mpl",
        help="Visual slide renderer backend (default: mpl).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory for generated artifacts (default: output/).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_OLLAMA_MODEL,
        help=f"Local Ollama model name (default: {DEFAULT_OLLAMA_MODEL}).",
    )
    parser.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA_URL,
        help=f"Local Ollama base URL (default: {DEFAULT_OLLAMA_URL}).",
    )
    parser.add_argument(
        "--voice",
        default=DEFAULT_TTS_VOICE,
        help=f"edge-tts neural voice (default: {DEFAULT_TTS_VOICE}).",
    )
    parser.add_argument(
        "--rate",
        default=DEFAULT_TTS_RATE,
        help=f"edge-tts speech rate adjustment (default: {DEFAULT_TTS_RATE}).",
    )
    parser.add_argument(
        "--script-path",
        type=Path,
        default=None,
        help="Optional pre-verified script.json path (validated against verified_brief before rendering).",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Upload output/final_short.mp4 to YouTube after assembly (requires client_secrets.json).",
    )
    parser.add_argument(
        "--privacy",
        choices=("private", "unlisted", "public"),
        default="private",
        help="YouTube upload privacyStatus when --publish is set (default: private).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Auditing fact card & running deterministic calculations: {args.fact_path}")
    brief_path = output_dir / "verified_brief.json"
    brief = build_verified_brief(args.fact_path, output_path=brief_path)
    print(f"      -> Wrote {brief_path} ({len(brief.allowed_numbers)} allowed numbers)")

    script_out = output_dir / "script.json"
    if args.script_path is not None:
        print(f"[2/4] Validating supplied script against brief: {args.script_path}")
        from src.script_gen import validate_script_payload

        raw_script = json.loads(args.script_path.read_text(encoding="utf-8"))
        script = validate_script_payload(
            raw_script,
            brief=brief,
            model_name=str(raw_script.get("model", "external-verified")),
        )
        script_out.write_text(json.dumps(script.model_dump(), indent=2), encoding="utf-8")
    else:
        print(f"[2/4] Generating grounded 4-scene script via Ollama ({args.model})...")
        script: GeneratedScript = generate_script(
            brief=brief,
            output_path=script_out,
            ollama_url=args.ollama_url,
            model=args.model,
        )
    print(f"      -> Validated {script_out} ({script.total_words} words, 0 unverified numbers)")

    print(f"[3/4] Rendering 1080x1920 slides via '{args.renderer}' renderer...")
    renderer_fn = get_renderer(args.renderer)
    slide_paths = renderer_fn(brief=brief, script=script, output_dir=output_dir)
    print(f"      -> Rendered {len(slide_paths)} slides in {output_dir / 'slides'}")

    print(f"[4/4] Synthesizing voiceover ({args.voice}) & assembling MP4 via FFmpeg...")
    render_info = render_video(
        script=script,
        slide_paths=slide_paths,
        output_dir=output_dir,
        voice=args.voice,
        rate=args.rate,
    )
    print(
        f"      -> Built {render_info['video_path']} "
        f"({render_info['total_duration_sec']}s) & {render_info['srt_path']}"
    )

    if args.publish:
        print(f"[publish] Uploading to YouTube (privacyStatus={args.privacy})...")
        resp = upload_short(
            video_path=render_info["video_path"],
            brief=brief,
            privacy_status=args.privacy,
        )
        print(f"      -> Uploaded video id: {resp.get('id')}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
