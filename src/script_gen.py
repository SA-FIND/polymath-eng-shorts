"""Grounded Ollama script generator with strict numeric & schema guardrails."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import requests
from pydantic import BaseModel, Field, field_validator

from src.calc import VerifiedBrief, extract_numbers

DEFAULT_OLLAMA_URL = os.environ.get("POLYMATH_OLLAMA_URL", "http://localhost:11434")
DEFAULT_OLLAMA_MODEL = os.environ.get("POLYMATH_OLLAMA_MODEL", "qwen2.5-coder:7b")

REQUIRED_ROLES = ("hook", "physics", "trade_off", "takeaway")


class OllamaConnectionError(RuntimeError):
    """Raised when local Ollama is unreachable or returns an HTTP error."""


class ScriptValidationError(ValueError):
    """Raised when Ollama output is invalid JSON or violates the 4-scene contract."""


class UnverifiedNumberError(ValueError):
    """Raised when generated narration contains numbers absent from verified_brief.json."""


class SceneScript(BaseModel):
    """Single scene in a 4-scene vertical engineering short."""

    scene_index: int = Field(..., ge=1, le=4)
    role: str
    headline: str = Field(..., min_length=3, max_length=90)
    narration: str = Field(..., min_length=15)
    visual_cue: str = Field(..., min_length=5)

    @field_validator("role")
    @classmethod
    def validate_role(cls, v: str) -> str:
        if v not in REQUIRED_ROLES:
            raise ValueError(f"role must be one of {REQUIRED_ROLES}, got {v!r}")
        return v


class GeneratedScript(BaseModel):
    """Validated 4-scene script grounded to a VerifiedBrief."""

    brief_id: str
    title: str
    model: str
    total_words: int
    scenes: list[SceneScript] = Field(..., min_length=4, max_length=4)


SYSTEM_PROMPT = """You are a strict technical engineering scriptwriter for 60-second vertical Shorts.
NON-NEGOTIABLE INTEGRITY RULE:
1. Use ONLY numbers, formulas, materials, metrics, and citations explicitly present in the provided verified_brief JSON.
2. NEVER invent, estimate, extrapolate, or recall numbers from memory.
3. Return ONLY valid JSON matching this exact schema:
{
  "scenes": [
    {"scene_index": 1, "role": "hook", "headline": "...", "narration": "...", "visual_cue": "..."},
    {"scene_index": 2, "role": "physics", "headline": "...", "narration": "...", "visual_cue": "..."},
    {"scene_index": 3, "role": "trade_off", "headline": "...", "narration": "...", "visual_cue": "..."},
    {"scene_index": 4, "role": "takeaway", "headline": "...", "narration": "...", "visual_cue": "..."}
  ]
}
4. Total narration across all 4 scenes MUST be 120 to 145 words. Keep headlines <= 8 words.
5. Preserve boundary conditions and trade-offs accurately."""


def _is_number_allowed(num: float, allowed: list[float], rel_tol: float = 1e-6) -> bool:
    """Return True if num matches any verified number in allowed (including sign/rounded forms)."""
    for target in allowed:
        if abs(num - target) <= max(rel_tol, abs(target) * rel_tol):
            return True
    return False


def validate_script_payload(
    payload: dict[str, Any],
    brief: VerifiedBrief,
    model_name: str,
    min_words: int = 90,
    max_words: int = 175,
) -> GeneratedScript:
    """Validate 4-scene structure, word budget, and zero unverified numbers."""
    raw_scenes = payload.get("scenes")
    if not isinstance(raw_scenes, list) or len(raw_scenes) != 4:
        raise ScriptValidationError(
            f"Expected exactly 4 scenes in Ollama JSON, got {type(raw_scenes).__name__} "
            f"(len={len(raw_scenes) if isinstance(raw_scenes, list) else 'N/A'})."
        )

    scenes: list[SceneScript] = []
    for idx, raw_scene in enumerate(raw_scenes, start=1):
        try:
            scene = SceneScript.model_validate(raw_scene)
        except Exception as exc:
            raise ScriptValidationError(f"Scene {idx} failed schema validation: {exc}") from exc
        if scene.scene_index != idx:
            raise ScriptValidationError(
                f"Expected scene_index={idx}, got {scene.scene_index}."
            )
        expected_role = REQUIRED_ROLES[idx - 1]
        if scene.role != expected_role:
            raise ScriptValidationError(
                f"Scene {idx} expected role {expected_role!r}, got {scene.role!r}."
            )
        scenes.append(scene)

    total_words = sum(len(s.narration.split()) for s in scenes)
    if total_words < min_words or total_words > max_words:
        raise ScriptValidationError(
            f"Narration word count {total_words} outside acceptable range [{min_words}, {max_words}] "
            "(target ~120-145 words)."
        )

    # Numeric guardrail: verify both narration AND headline numbers trace back to brief
    unverified: list[dict[str, Any]] = []
    for scene in scenes:
        for field_label, text in (("narration", scene.narration), ("headline", scene.headline)):
            for num in extract_numbers(text):
                if not _is_number_allowed(num, brief.allowed_numbers):
                    unverified.append(
                        {
                            "scene_index": scene.scene_index,
                            "role": scene.role,
                            "field": field_label,
                            "number": num,
                            "text": text,
                        }
                    )

    if unverified:
        details = "; ".join(
            f"scene {u['scene_index']} ({u['role']}.{u['field']}): {u['number']}"
            for u in unverified
        )
        raise UnverifiedNumberError(
            f"Numeric guardrail rejected unverified numbers not in verified_brief.json: {details}"
        )

    return GeneratedScript(
        brief_id=brief.id,
        title=brief.title,
        model=model_name,
        total_words=total_words,
        scenes=scenes,
    )


def generate_script(
    brief: VerifiedBrief,
    output_path: Path | None = None,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_OLLAMA_MODEL,
    timeout_sec: int = 120,
) -> GeneratedScript:
    """Call local Ollama with JSON format and validate grounded output."""
    endpoint = f"{ollama_url.rstrip('/')}/api/chat"
    brief_payload = brief.model_dump(exclude={"chart_spec"})
    user_prompt = (
        "Generate a 4-scene verified engineering short script from this verified_brief JSON.\n"
        "Target 120-145 total narration words across the 4 scenes. Use ONLY numbers from the brief.\n\n"
        f"{json.dumps(brief_payload, indent=2)}"
    )

    body = {
        "model": model,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.15},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }

    try:
        resp = requests.post(endpoint, json=body, timeout=timeout_sec)
    except requests.RequestException as exc:
        raise OllamaConnectionError(
            f"Could not reach local Ollama at {endpoint}: {exc}. "
            "Start Ollama (`ollama serve`) and ensure a model suited to your RAM is pulled "
            "(e.g. `ollama pull qwen2.5-coder:7b` on 8 GB RAM laptops)."
        ) from exc

    if resp.status_code != 200:
        raise OllamaConnectionError(
            f"Ollama returned HTTP {resp.status_code} from {endpoint}: {resp.text[:300]}"
        )

    try:
        envelope = resp.json()
        content = envelope["message"]["content"]
    except (ValueError, KeyError, TypeError) as exc:
        raise ScriptValidationError(
            f"Unexpected Ollama response envelope: {resp.text[:300]}"
        ) from exc

    try:
        parsed = json.loads(content)
    except ValueError as exc:
        raise ScriptValidationError(
            f"Ollama returned invalid JSON content: {exc}. Raw snippet: {content[:300]}"
        ) from exc

    script = validate_script_payload(parsed, brief=brief, model_name=model)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(script.model_dump(), indent=2),
            encoding="utf-8",
        )

    return script
