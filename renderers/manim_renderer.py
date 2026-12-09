"""Optional Manim renderer hook (pluggable alternative to default Matplotlib renderer)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from src.calc import VerifiedBrief
from src.script_gen import GeneratedScript


def render_slides(
    brief: VerifiedBrief,
    script: GeneratedScript,
    output_dir: Path,
) -> list[Path]:
    """Check for Manim availability and raise actionable guidance if uninstalled."""
    if importlib.util.find_spec("manim") is None:
        raise RuntimeError(
            "Manim is not installed in this environment. "
            "Use the default fast Matplotlib renderer (`--renderer mpl`), or install optional Manim "
            "dependencies (`pip install .[manim]`, note: requires Cairo/LaTeX and higher CPU/RAM)."
        )

    raise NotImplementedError(
        "Manim scene rendering hook is reserved for Phase 2 animated scenes; "
        f"use `--renderer mpl` to render {brief.id} ({len(script.scenes)} scenes) to {output_dir}."
    )
