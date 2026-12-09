"""Pluggable slide and animation renderers for polymath-eng-shorts."""

from __future__ import annotations

from renderers.manim_renderer import render_slides as render_manim_slides
from renderers.mpl_renderer import render_slides as render_mpl_slides


def get_renderer(name: str):
    """Return the slide rendering callable for 'mpl' or 'manim'."""
    normalized = name.strip().lower()
    if normalized == "mpl":
        return render_mpl_slides
    if normalized == "manim":
        return render_manim_slides
    raise ValueError(f"Unsupported renderer {name!r}. Choose 'mpl' or 'manim'.")
