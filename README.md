# polymath-eng-shorts

Modular, source-verified pipeline for producing 55–90 second vertical engineering Shorts (1080×1920) grounded in primary literature, experimental benchmarks, and deterministic Python calculations.

## Integrity Rule

An LLM never invents formulas, material properties, or performance metrics. Every claim and number in the narration and slides must trace back to a verified fact card in `facts/*.json` and deterministic outputs in `output/verified_brief.json`. Any unverified number raises `UnverifiedNumberError`.

## Repository Layout

```text
polymath-eng-shorts/
├── facts/                  # Source-grounded domain fact cards (JSON)
├── renderers/              # Pluggable visual backends (mpl default, manim optional)
├── src/
│   ├── calc.py             # Pydantic validation, unit checks, deterministic engineering math
│   ├── script_gen.py       # Local Ollama JSON script generation + strict numeric guardrail
│   ├── render.py           # edge-tts synthesis, phrase-grouped .srt, FFmpeg MP4 assembly
│   └── publish.py          # YouTube Data API v3 uploader (defaults to private)
├── tests/                  # Unit and rendering verification tests
└── run_pipeline.py         # CLI orchestrator
```

## Phase 1 Fact Cards

- `facts/met_hea_001.json` — Refractory BCC MPEAs: Pugh ratio ($B/G$) vs. room-temperature yield strength and compressive plasticity (Pugh 1954; Senkov et al. 2011).
- `facts/proc_flotation_002.json` — Froth flotation soft sensors: SCADA random-split / lag-target leakage ($R^2 = 0.990$) vs. chronological evaluation (Magalhaes 2017; Ahedor 2026; Wills & Finch 2015).
- `facts/hydromet_cil_003.json` — Gold CIL adsorption: residence time (24–48 h) and carbon concentration (10–30 g/L) trade-off against preg-robbing and attrition (Marsden & House 2006).
- `facts/mat_inf_004.json` — Foundation MLIPs (CHGNet, MACE-MP-0, SevenNet-0): BCC shear constant $C_{44}$ softening and Born stability violations despite <1.7% lattice error.

## Local Setup (Windows 11 / 8 GB RAM Friendly)

1. Create environment & install Python dependencies:
   ```powershell
   python -m venv --system-site-packages .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e .[dev]
   ```
2. Install FFmpeg (`ffmpeg` + `ffprobe` on `PATH`), e.g.:
   ```powershell
   winget install Gyan.FFmpeg
   ```
3. Install and run local Ollama (`http://localhost:11434`):
   - On 8 GB RAM laptops (e.g., Dell Latitude 5410), prefer a 3B–7B quantized model such as `qwen2.5-coder:7b` (`ollama pull qwen2.5-coder:7b`). 14B models require ~9+ GB RAM and will swap heavily on 8 GB systems.

## Usage

```powershell
# Default fast Matplotlib renderer
python run_pipeline.py facts/met_hea_001.json

# Custom model or output directory
python run_pipeline.py facts/proc_flotation_002.json --model qwen2.5-coder:7b --renderer mpl

# Optional gated YouTube upload (defaults to privacyStatus="private"; requires client_secrets.json)
python run_pipeline.py facts/met_hea_001.json --publish --privacy private
```

## Running Tests

```powershell
pytest -v
```
