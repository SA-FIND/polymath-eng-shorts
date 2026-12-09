"""Unit and rendering tests for polymath-eng-shorts."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import requests

from renderers import get_renderer
from src.calc import build_verified_brief, extract_numbers, require_unit
from src.publish import build_video_description, upload_short
from src.render import (
    build_srt_text,
    ensure_ffmpeg_available,
    escape_ffmpeg_filter_path,
    format_srt_timestamp,
    group_word_cues,
    write_slide_concat_manifest,
)
from src.script_gen import (
    OllamaConnectionError,
    ScriptValidationError,
    UnverifiedNumberError,
    generate_script,
    validate_script_payload,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FACTS_DIR = REPO_ROOT / "facts"


@pytest.mark.parametrize(
    "fact_file",
    [
        "met_hea_001.json",
        "proc_flotation_002.json",
        "hydromet_cil_003.json",
        "mat_inf_004.json",
    ],
)
def test_all_fact_cards_build_verified_brief(tmp_path: Path, fact_file: str) -> None:
    brief = build_verified_brief(FACTS_DIR / fact_file, output_path=tmp_path / "brief.json")
    assert (tmp_path / "brief.json").exists()
    assert len(brief.allowed_numbers) > 0
    assert brief.chart_spec["kind"] in {
        "dual_bar",
        "horizontal_bar",
        "range_bar",
        "grouped_bar",
    }


def test_pugh_elasticity_exact_math(tmp_path: Path) -> None:
    brief = build_verified_brief(FACTS_DIR / "met_hea_001.json", output_path=tmp_path / "brief.json")
    cr = next(e for e in brief.derived_metrics["elastic_benchmarks"] if e["name"] == "Cr (BCC)")
    nb = next(e for e in brief.derived_metrics["elastic_benchmarks"] if e["name"] == "Nb (BCC)")
    assert cr["pugh_B_over_G"] == pytest.approx(1.34, abs=0.01)
    assert cr["ductile_by_pugh"] is False
    assert nb["pugh_B_over_G"] == pytest.approx(4.28, abs=0.01)
    assert nb["ductile_by_pugh"] is True
    assert brief.derived_metrics["nbmotaw_vs_tanbhfzrti_gap_MPa"] == pytest.approx(129.0)


def test_unit_mismatch_and_conversion() -> None:
    assert require_unit({"value": 2.0, "unit": "kg/t"}, "g/t", "loading") == pytest.approx(2000.0)
    assert require_unit({"value": 296.0, "unit": "K"}, "deg C", "temp") == pytest.approx(22.85)
    with pytest.raises(ValueError, match="Unit mismatch"):
        require_unit({"value": 100.0, "unit": "MPa"}, "h", "duration")


def test_extract_numbers_ignores_chemical_and_tensor_subscripts() -> None:
    sample = (
        "In Nb25Mo25Ta25W25, C44 = 163.13 GPa and SiO2 R2 drops from 0.990 to 0.496 "
        "across 24-48 hours with sensor XGBoost at -0.125 and 1,058 MPa."
    )
    nums = extract_numbers(sample)
    assert 163.13 in nums
    assert 0.990 in nums
    assert 0.496 in nums
    assert 24.0 in nums
    assert 48.0 in nums
    assert -0.125 in nums
    assert 1058.0 in nums
    # Must NOT extract subscript identifiers
    assert 25.0 not in nums
    assert 44.0 not in nums
    assert 2.0 not in nums


def _valid_mock_script_payload() -> dict:
    return {
        "scenes": [
            {
                "scene_index": 1,
                "role": "hook",
                "headline": "Why 1,058 MPa Alloys Snap",
                "narration": (
                    "Why does equiatomic NbMoTaW reach 1,058 MPa in compression at 296 K "
                    "and still fracture at roughly 2.0 percent plastic strain before yielding cleanly?"
                ),
                "visual_cue": "Hook question on NbMoTaW brittleness at 296 K",
            },
            {
                "scene_index": 2,
                "role": "physics",
                "headline": "Pugh B/G Ratio Governs Shear",
                "narration": (
                    "Pugh defined a critical bulk-to-shear modulus ratio of 1.75 separating brittle "
                    "and ductile cubic metals. Chromium sits at 1.34, while niobium reaches 4.28, "
                    "showing much lower shear resistance relative to volume stiffness."
                ),
                "visual_cue": "Dual bar chart of BCC Pugh ratio and 296 K yield strength",
            },
            {
                "scene_index": 3,
                "role": "trade_off",
                "headline": "Strength vs. 50% Strain",
                "narration": (
                    "VNbMoTaW pushes yield strength to 1,246 MPa at 1.5 percent strain, while "
                    "TaNbHfZrTi trades 129 MPa down to 929 MPa to achieve 50.0 percent compressive strain. "
                    "Even tungsten has B/G 1.92 yet cleaves from high Peierls barriers."
                ),
                "visual_cue": "Trade-off callout and 296 K boundary conditions",
            },
            {
                "scene_index": 4,
                "role": "takeaway",
                "headline": "Screen B/G and Peierls Limits",
                "narration": (
                    "Screen refractory multi-principal element alloys using Pugh B/G above 1.75, "
                    "positive Cauchy pressure, and Peierls-barrier checks rather than yield strength alone, "
                    "grounded in Pugh 1954 and Senkov 2011."
                ),
                "visual_cue": "Engineering takeaway card with DOI citation",
            },
        ]
    }


def test_script_guardrail_accepts_grounded_numbers(tmp_path: Path) -> None:
    brief = build_verified_brief(FACTS_DIR / "met_hea_001.json")
    script = validate_script_payload(_valid_mock_script_payload(), brief=brief, model_name="mock")
    assert 90 <= script.total_words <= 175
    assert len(script.scenes) == 4


def test_script_guardrail_rejects_unverified_number() -> None:
    brief = build_verified_brief(FACTS_DIR / "met_hea_001.json")
    bad_payload = _valid_mock_script_payload()
    bad_payload["scenes"][1]["narration"] += " Testing invented temperature 1450 K."
    with pytest.raises(UnverifiedNumberError, match="1450.0"):
        validate_script_payload(bad_payload, brief=brief, model_name="mock")


def test_generate_script_fails_loudly_when_ollama_unreachable() -> None:
    brief = build_verified_brief(FACTS_DIR / "met_hea_001.json")
    with patch("src.script_gen.requests.post", side_effect=requests.ConnectionError("refused")):
        with pytest.raises(OllamaConnectionError, match="Could not reach local Ollama"):
            generate_script(brief)


def test_generate_script_fails_loudly_on_invalid_json() -> None:
    brief = build_verified_brief(FACTS_DIR / "met_hea_001.json")
    fake_resp = Mock(status_code=200)
    fake_resp.json.return_value = {"message": {"content": "not valid json {"}}
    with patch("src.script_gen.requests.post", return_value=fake_resp):
        with pytest.raises(ScriptValidationError, match="invalid JSON"):
            generate_script(brief)


def test_mpl_renderer_creates_1080x1920_slides_for_all_fact_cards(tmp_path: Path) -> None:
    from PIL import Image

    renderer = get_renderer("mpl")
    for fact_file in ("met_hea_001.json", "proc_flotation_002.json", "hydromet_cil_003.json", "mat_inf_004.json"):
        brief = build_verified_brief(FACTS_DIR / fact_file)
        # Build minimal schema-valid script using only numbers from the brief
        script_payload = {
            "scenes": [
                {
                    "scene_index": 1,
                    "role": "hook",
                    "headline": brief.title[:50],
                    "narration": " ".join(["Verified engineering hook"] * 10),
                    "visual_cue": "Hook card",
                },
                {
                    "scene_index": 2,
                    "role": "physics",
                    "headline": "Governing Data Plot",
                    "narration": " ".join(["Verified physical mechanism"] * 10),
                    "visual_cue": "Quantitative chart panel",
                },
                {
                    "scene_index": 3,
                    "role": "trade_off",
                    "headline": "Process Trade-Off",
                    "narration": " ".join(["Verified process trade-off"] * 10),
                    "visual_cue": "Trade-off and boundary conditions",
                },
                {
                    "scene_index": 4,
                    "role": "takeaway",
                    "headline": "Verified Takeaway",
                    "narration": " ".join(["Verified engineering takeaway"] * 10),
                    "visual_cue": "Summary rule",
                },
            ]
        }
        script = validate_script_payload(script_payload, brief=brief, model_name="test", min_words=20)
        out_dir = tmp_path / brief.id
        slides = renderer(brief=brief, script=script, output_dir=out_dir)
        assert len(slides) == 4
        for slide in slides:
            assert slide.exists()
            with Image.open(slide) as img:
                assert img.size == (1080, 1920)


def test_manim_renderer_hook_raises_actionable_error(tmp_path: Path) -> None:
    brief = build_verified_brief(FACTS_DIR / "met_hea_001.json")
    script = validate_script_payload(_valid_mock_script_payload(), brief=brief, model_name="mock")
    renderer = get_renderer("manim")
    with pytest.raises((RuntimeError, NotImplementedError)):
        renderer(brief=brief, script=script, output_dir=tmp_path)


def test_srt_and_windows_ffmpeg_escaping(tmp_path: Path) -> None:
    assert format_srt_timestamp(1.234) == "00:00:01,234"
    escaped = escape_ffmpeg_filter_path(r"C:\Users\USER\output\captions.srt")
    assert escaped == r"C\:/Users/USER/output/captions.srt"

    cues = group_word_cues(
        word_timings=[],
        fallback_text="Pugh B/G equals 1.75 for cubic metals",
        scene_start=2.0,
        scene_duration=4.0,
        max_words_per_cue=4,
    )
    srt = build_srt_text(cues)
    assert "00:00:02,000 -->" in srt
    assert "Pugh B/G equals 1.75" in srt

    s1 = tmp_path / "s1.png"
    s2 = tmp_path / "s2.png"
    s1.write_bytes(b"png")
    s2.write_bytes(b"png")
    manifest = write_slide_concat_manifest([s1, s2], [3.5, 4.2], tmp_path / "concat.txt")
    lines = manifest.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5
    assert lines[-1].startswith("file '")


def test_ffmpeg_binary_available() -> None:
    ffmpeg_bin, ffprobe_bin = ensure_ffmpeg_available()
    assert Path(ffmpeg_bin).exists()
    assert Path(ffprobe_bin).exists()


def test_publish_description_and_privacy_gate(tmp_path: Path) -> None:
    brief = build_verified_brief(FACTS_DIR / "met_hea_001.json")
    desc = build_video_description(brief)
    assert "DOI:" in desc
    assert "Boundary Conditions:" in desc

    video = tmp_path / "final_short.mp4"
    video.write_bytes(b"dummy")
    with pytest.raises(ValueError, match="Invalid privacy_status"):
        upload_short(video, brief, privacy_status="invalid")
    with pytest.raises(FileNotFoundError, match="Missing OAuth client secrets"):
        upload_short(
            video,
            brief,
            client_secrets_path=tmp_path / "missing_secrets.json",
            token_path=tmp_path / "missing_token.json",
        )
