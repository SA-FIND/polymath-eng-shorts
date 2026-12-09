"""Fast 1080x1920 Matplotlib slide and chart renderer tailored for YouTube Shorts."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from src.calc import VerifiedBrief
from src.script_gen import GeneratedScript

# 1080 x 1920 portrait canvas (7.2 in x 12.8 in @ 150 DPI)
FIG_WIDTH_IN = 7.2
FIG_HEIGHT_IN = 12.8
FIG_DPI = 150

BG_COLOR = "#0B1220"
CARD_BG = "#131E33"
CARD_BORDER = "#243554"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"
ACCENT_CYAN = "#38BDF8"
ACCENT_EMERALD = "#10B981"
ACCENT_AMBER = "#F59E0B"
ACCENT_CORAL = "#EF4444"

ROLE_META = {
    "hook": ("01 / PROBLEM HOOK", ACCENT_AMBER),
    "physics": ("02 / GOVERNING PHYSICS", ACCENT_CYAN),
    "trade_off": ("03 / TRADE-OFF & LIMITS", ACCENT_CORAL),
    "takeaway": ("04 / VERIFIED TAKEAWAY", ACCENT_EMERALD),
}


def _wrap(text: str, width: int) -> str:
    return textwrap.fill(str(text).strip(), width=width, break_long_words=False)


def _draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str = CARD_BG,
    edgecolor: str = CARD_BORDER,
    lw: float = 1.6,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        transform=ax.transAxes,
        zorder=1,
    )
    ax.add_patch(patch)


def _setup_base_figure(
    brief: VerifiedBrief,
    scene_index: int,
    role: str,
    headline: str,
) -> tuple[plt.Figure, plt.Axes, str]:
    """Create a 1080x1920 base frame with Shorts-safe margins and attribution."""
    fig = plt.figure(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), dpi=FIG_DPI, facecolor=BG_COLOR)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_facecolor(BG_COLOR)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    role_label, accent = ROLE_META.get(role, (f"0{scene_index} / BRIEF", ACCENT_CYAN))

    # Top domain pill (below status bar safe zone y <= 0.92)
    ax.text(
        0.07,
        0.905,
        brief.domain.upper(),
        fontsize=11.5,
        fontweight="bold",
        color=ACCENT_CYAN,
        family="DejaVu Sans",
        va="top",
    )
    ax.text(
        0.90,
        0.905,
        f"{brief.id}",
        fontsize=10,
        color=TEXT_MUTED,
        family="DejaVu Sans Mono",
        ha="right",
        va="top",
    )

    # Role badge & progress dots
    ax.text(
        0.07,
        0.872,
        role_label,
        fontsize=12.5,
        fontweight="bold",
        color=accent,
        family="DejaVu Sans",
        va="top",
    )
    for idx in range(1, 5):
        dot_color = accent if idx == scene_index else "#2B3E5E"
        ax.plot(
            0.78 + idx * 0.03,
            0.866,
            marker="o",
            markersize=7.5 if idx == scene_index else 5.5,
            color=dot_color,
        )

    # Headline (wrapped to avoid right-side Shorts button zone x > 0.90)
    wrapped_headline = _wrap(headline, width=28)
    ax.text(
        0.07,
        0.835,
        wrapped_headline,
        fontsize=21,
        fontweight="bold",
        color=TEXT_PRIMARY,
        family="DejaVu Sans",
        va="top",
        linespacing=1.22,
    )

    # Source / DOI attribution positioned safely ABOVE Shorts bottom UI & captions (y = 0.195..0.268)
    _draw_card(ax, 0.07, 0.20, 0.83, 0.068, facecolor="#0F182A", edgecolor="#1E2E4A", lw=1.1)
    source_wrapped = "\n".join(_wrap(f"Source: {brief.source.citation}", width=66).splitlines()[:2])
    locator_wrapped = "\n".join(_wrap(brief.source.locator, width=66).splitlines()[:2])
    ax.text(
        0.085,
        0.264,
        source_wrapped,
        fontsize=7.8,
        color=TEXT_MUTED,
        family="DejaVu Sans",
        va="top",
        linespacing=1.18,
    )
    ax.text(
        0.085,
        0.228,
        locator_wrapped,
        fontsize=7.6,
        color=ACCENT_CYAN,
        family="DejaVu Sans Mono",
        va="top",
        linespacing=1.18,
    )

    return fig, ax, accent


def _render_chart_inset(fig: plt.Figure, chart_spec: dict[str, Any]) -> None:
    """Plot verified quantitative chart inside the middle safe zone (y = 0.30..0.67)."""
    kind = chart_spec.get("kind")

    if kind == "dual_bar":
        left = chart_spec["left"]
        right = chart_spec["right"]

        ax1 = fig.add_axes([0.11, 0.495, 0.77, 0.16])
        ax2 = fig.add_axes([0.11, 0.31, 0.77, 0.14])

        # Top subplot: Pugh B/G ratio
        ax1.set_facecolor(CARD_BG)
        x1 = np.arange(len(left["labels"]))
        colors1 = [
            ACCENT_EMERALD if v >= left["threshold"] else ACCENT_CORAL for v in left["values"]
        ]
        bars1 = ax1.bar(x1, left["values"], width=0.52, color=colors1, edgecolor=TEXT_PRIMARY, lw=0.6)
        ax1.axhline(left["threshold"], color=ACCENT_AMBER, linestyle="--", linewidth=1.6)
        ax1.text(
            -0.38,
            left["threshold"] + 0.16,
            left["threshold_label"],
            color=ACCENT_AMBER,
            fontsize=8.5,
            fontweight="bold",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.2", facecolor=BG_COLOR, edgecolor="none", alpha=0.85),
        )
        for bar, val in zip(bars1, left["values"]):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.08,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                color=TEXT_PRIMARY,
                fontsize=9.5,
                fontweight="bold",
            )
        ax1.set_xticks(x1)
        ax1.set_xticklabels(left["labels"], color=TEXT_PRIMARY, fontsize=9.5)
        ax1.set_ylabel(left["ylabel"], color=TEXT_MUTED, fontsize=9)
        ax1.set_title(left["title"], color=TEXT_PRIMARY, fontsize=11, fontweight="bold", pad=8)
        ax1.set_ylim(0, max(left["values"]) * 1.25)

        # Bottom subplot: Experimental Yield Strength + plastic strain callout
        ax2.set_facecolor(CARD_BG)
        x2 = np.arange(len(right["labels"]))
        bars2 = ax2.bar(
            x2,
            right["values"],
            width=0.52,
            color=[ACCENT_CORAL, ACCENT_CORAL, ACCENT_EMERALD],
            edgecolor=TEXT_PRIMARY,
            lw=0.6,
        )
        for bar, val, note in zip(bars2, right["values"], right["annotations"]):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 30,
                f"{val:.0f} MPa\n({note})",
                ha="center",
                va="bottom",
                color=TEXT_PRIMARY,
                fontsize=8.2,
                fontweight="bold",
            )
        ax2.set_xticks(x2)
        ax2.set_xticklabels(right["labels"], color=TEXT_PRIMARY, fontsize=8.3)
        ax2.set_ylabel(right["ylabel"], color=TEXT_MUTED, fontsize=9)
        ax2.set_title(right["title"], color=TEXT_PRIMARY, fontsize=11, fontweight="bold", pad=8)
        ax2.set_ylim(0, max(right["values"]) * 1.35)

        for sub_ax in (ax1, ax2):
            sub_ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)
            for spine in ("top", "right"):
                sub_ax.spines[spine].set_visible(False)
            for spine in ("bottom", "left"):
                sub_ax.spines[spine].set_color(CARD_BORDER)

    elif kind == "horizontal_bar":
        axc = fig.add_axes([0.31, 0.32, 0.57, 0.32])
        axc.set_facecolor(CARD_BG)
        labels = chart_spec["labels"]
        values = chart_spec["values"]
        regimes = chart_spec["regimes"]
        y = np.arange(len(labels))[::-1]
        palette = {
            "leaked_split": ACCENT_CORAL,
            "target_leakage": ACCENT_CORAL,
            "honest_time_ordered": ACCENT_CYAN,
            "baseline": ACCENT_AMBER,
        }
        colors = [
            ACCENT_EMERALD if (r == "honest_time_ordered" and v > 0) else palette.get(r, ACCENT_CYAN)
            for r, v in zip(regimes, values)
        ]
        bars = axc.barh(y, values, height=0.58, color=colors, edgecolor=TEXT_PRIMARY, lw=0.6)
        axc.axvline(chart_spec["threshold"], color=ACCENT_AMBER, linestyle="--", lw=1.4)
        axc.axvline(0.0, color=TEXT_MUTED, linestyle="-", lw=0.9)
        for bar, val in zip(bars, values):
            offset = 0.025 if val >= 0 else -0.025
            ha = "left" if val >= 0 else "right"
            axc.text(
                val + offset,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.3f}",
                va="center",
                ha=ha,
                color=TEXT_PRIMARY,
                fontsize=8.8,
                fontweight="bold",
            )
        axc.set_yticks(y)
        axc.set_yticklabels(labels, color=TEXT_PRIMARY, fontsize=8.3)
        axc.set_xlim(-0.30, 1.18)
        axc.set_xlabel(chart_spec["xlabel"], color=TEXT_MUTED, fontsize=9)
        axc.set_title(
            _wrap(chart_spec["panel_title"], 38),
            color=TEXT_PRIMARY,
            fontsize=10.5,
            fontweight="bold",
            pad=10,
        )
        axc.tick_params(colors=TEXT_MUTED, labelsize=8.5)
        for spine in ("top", "right"):
            axc.spines[spine].set_visible(False)
        for spine in ("bottom", "left"):
            axc.spines[spine].set_color(CARD_BORDER)

    elif kind == "range_bar":
        axc = fig.add_axes([0.13, 0.33, 0.75, 0.31])
        axc.set_facecolor(CARD_BG)
        labels = chart_spec["labels"]
        values = chart_spec["values"]
        x = np.arange(len(labels))
        bars = axc.bar(
            x,
            values,
            width=0.5,
            color=[ACCENT_CYAN, ACCENT_EMERALD, ACCENT_AMBER],
            edgecolor=TEXT_PRIMARY,
            lw=0.7,
        )
        for bar, val in zip(bars, values):
            axc.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + max(values) * 0.03,
                f"{val:.0f} g/m3",
                ha="center",
                va="bottom",
                color=TEXT_PRIMARY,
                fontsize=9.5,
                fontweight="bold",
            )
        axc.set_xticks(x)
        axc.set_xticklabels(labels, color=TEXT_PRIMARY, fontsize=8.8)
        axc.set_ylabel(chart_spec["ylabel"], color=TEXT_MUTED, fontsize=9.2)
        axc.set_title(chart_spec["panel_title"], color=TEXT_PRIMARY, fontsize=11, fontweight="bold", pad=10)
        axc.set_ylim(0, max(values) * 1.22)
        axc.tick_params(colors=TEXT_MUTED, labelsize=8.5)
        for spine in ("top", "right"):
            axc.spines[spine].set_visible(False)
        for spine in ("bottom", "left"):
            axc.spines[spine].set_color(CARD_BORDER)

    elif kind == "grouped_bar":
        axc = fig.add_axes([0.12, 0.33, 0.76, 0.31])
        axc.set_facecolor(CARD_BG)
        labels = chart_spec["labels"]
        series = chart_spec["series"]
        x = np.arange(len(labels))
        width = 0.19
        palette = [TEXT_PRIMARY, ACCENT_CYAN, ACCENT_AMBER, ACCENT_CORAL]
        for idx, (name, vals) in enumerate(series.items()):
            offset = (idx - 1.5) * width
            axc.bar(x + offset, vals, width=width, label=name, color=palette[idx % len(palette)])
        axc.axhline(0.0, color=ACCENT_CORAL, linestyle="--", lw=1.2)
        axc.set_xticks(x)
        axc.set_xticklabels(labels, color=TEXT_PRIMARY, fontsize=9.5, fontweight="bold")
        axc.set_ylabel(chart_spec["ylabel"], color=TEXT_MUTED, fontsize=9)
        axc.set_title(chart_spec["panel_title"], color=TEXT_PRIMARY, fontsize=10.8, fontweight="bold", pad=10)
        axc.legend(
            loc="upper right",
            frameon=True,
            facecolor=BG_COLOR,
            edgecolor=CARD_BORDER,
            labelcolor=TEXT_PRIMARY,
            fontsize=8,
        )
        axc.tick_params(colors=TEXT_MUTED, labelsize=8.5)
        for spine in ("top", "right"):
            axc.spines[spine].set_visible(False)
        for spine in ("bottom", "left"):
            axc.spines[spine].set_color(CARD_BORDER)


def _populate_scene_body(
    fig: plt.Figure,
    ax: plt.Axes,
    brief: VerifiedBrief,
    role: str,
    narration: str,
    visual_cue: str,
    accent: str,
) -> None:
    """Populate the middle safe zone (y = 0.29..0.73) for each scene role."""
    if role == "hook":
        _draw_card(ax, 0.07, 0.44, 0.83, 0.27, facecolor=CARD_BG, edgecolor=accent, lw=2.0)
        ax.text(
            0.10,
            0.68,
            "CORE QUESTION",
            fontsize=10.5,
            fontweight="bold",
            color=accent,
            family="DejaVu Sans",
            va="top",
        )
        ax.text(
            0.10,
            0.635,
            _wrap(brief.hook_question, width=32),
            fontsize=16.5,
            fontweight="bold",
            color=TEXT_PRIMARY,
            family="DejaVu Sans",
            va="top",
            linespacing=1.32,
        )
        _draw_card(ax, 0.07, 0.295, 0.83, 0.12, facecolor="#101A2C", edgecolor=CARD_BORDER, lw=1.2)
        ax.text(
            0.10,
            0.395,
            "VERIFIED SCOPE",
            fontsize=9.5,
            fontweight="bold",
            color=ACCENT_CYAN,
            va="top",
        )
        ax.text(
            0.10,
            0.365,
            _wrap(brief.title, width=44),
            fontsize=12,
            color=TEXT_MUTED,
            va="top",
            linespacing=1.28,
        )

    elif role == "physics":
        _draw_card(ax, 0.07, 0.29, 0.83, 0.415, facecolor=CARD_BG, edgecolor=CARD_BORDER, lw=1.5)
        _render_chart_inset(fig, brief.chart_spec)
        ax.text(
            0.09,
            0.695,
            _wrap(visual_cue, width=52),
            fontsize=9.5,
            color=TEXT_MUTED,
            family="DejaVu Sans",
            va="top",
        )

    elif role == "trade_off":
        _draw_card(ax, 0.07, 0.538, 0.83, 0.172, facecolor=CARD_BG, edgecolor=accent, lw=1.8)
        ax.text(
            0.10,
            0.695,
            "QUANTIFIED TRADE-OFF",
            fontsize=10.5,
            fontweight="bold",
            color=accent,
            va="top",
        )
        ax.text(
            0.10,
            0.662,
            _wrap(brief.trade_off, width=42),
            fontsize=11.8,
            color=TEXT_PRIMARY,
            va="top",
            linespacing=1.30,
        )

        _draw_card(ax, 0.07, 0.295, 0.83, 0.205, facecolor="#101A2C", edgecolor=CARD_BORDER, lw=1.4)
        ax.text(
            0.10,
            0.485,
            "BOUNDARY CONDITIONS",
            fontsize=10,
            fontweight="bold",
            color=ACCENT_AMBER,
            va="top",
        )
        bc_lines = "\n".join(f"• {_wrap(bc, width=48)}" for bc in brief.boundary_conditions[:3])
        ax.text(
            0.10,
            0.455,
            bc_lines,
            fontsize=9.2,
            color=TEXT_MUTED,
            va="top",
            linespacing=1.26,
        )

    elif role == "takeaway":
        _draw_card(ax, 0.07, 0.45, 0.83, 0.25, facecolor=CARD_BG, edgecolor=accent, lw=2.0)
        ax.text(
            0.10,
            0.678,
            "ENGINEERING RULE",
            fontsize=10.5,
            fontweight="bold",
            color=accent,
            va="top",
        )
        ax.text(
            0.10,
            0.64,
            _wrap(brief.takeaway, width=36),
            fontsize=14.8,
            fontweight="bold",
            color=TEXT_PRIMARY,
            va="top",
            linespacing=1.34,
        )
        _draw_card(ax, 0.07, 0.295, 0.83, 0.13, facecolor="#101A2C", edgecolor=CARD_BORDER, lw=1.2)
        ax.text(
            0.10,
            0.405,
            "SCRIPT GROUNDING",
            fontsize=9.5,
            fontweight="bold",
            color=ACCENT_CYAN,
            va="top",
        )
        ax.text(
            0.10,
            0.375,
            _wrap(narration, width=48),
            fontsize=10.2,
            color=TEXT_MUTED,
            va="top",
            linespacing=1.25,
        )


def render_slides(
    brief: VerifiedBrief,
    script: GeneratedScript,
    output_dir: Path,
) -> list[Path]:
    """Render 4 vertical 1080x1920 PNG slides for the generated script."""
    output_dir = Path(output_dir)
    slides_dir = output_dir / "slides"
    slides_dir.mkdir(parents=True, exist_ok=True)

    slide_paths: list[Path] = []
    for scene in script.scenes:
        fig, ax, accent = _setup_base_figure(
            brief=brief,
            scene_index=scene.scene_index,
            role=scene.role,
            headline=scene.headline,
        )
        _populate_scene_body(
            fig=fig,
            ax=ax,
            brief=brief,
            role=scene.role,
            narration=scene.narration,
            visual_cue=scene.visual_cue,
            accent=accent,
        )
        out_path = slides_dir / f"slide_{scene.scene_index:02d}.png"
        fig.savefig(out_path, dpi=FIG_DPI, facecolor=BG_COLOR)
        plt.close(fig)
        slide_paths.append(out_path)

    return slide_paths
