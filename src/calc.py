"""Deterministic engineering calculations, unit validation, and brief generation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

ALLOWED_UNITS: set[str] = {
    "GPa",
    "MPa",
    "Pa",
    "K",
    "deg C",
    "%",
    "g/t",
    "kg/t",
    "g/L",
    "kg/m3",
    "g/m3",
    "h",
    "s",
    "rows",
    "assays",
    "stages",
    "ratio",
    "dimensionless",
}

UNIT_CONVERSIONS: dict[tuple[str, str], float] = {
    ("kg/t", "g/t"): 1000.0,
    ("g/t", "kg/t"): 0.001,
    ("MPa", "GPa"): 0.001,
    ("GPa", "MPa"): 1000.0,
    ("g/L", "kg/m3"): 1.0,
    ("kg/m3", "g/L"): 1.0,
}

# Match standalone numbers and negative values without capturing digits embedded in
# chemical formulas, tensor indices, or model identifiers (e.g. C44, R2, SiO2, Nb25).
_NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"(?:(?<![\d.])-)?"
    r"\d+(?:,\d{3})*(?:\.\d+)?"
)


class MeasuredQuantity(BaseModel):
    """Numeric engineering quantity paired with an explicit physical unit."""

    value: float
    unit: str
    label: str | None = None

    @field_validator("unit")
    @classmethod
    def validate_unit(cls, v: str) -> str:
        if v not in ALLOWED_UNITS:
            raise ValueError(
                f"Unsupported unit {v!r}. Allowed units: {sorted(ALLOWED_UNITS)}"
            )
        return v


class SourceRef(BaseModel):
    """Primary literature or benchmark citation metadata."""

    citation: str = Field(..., min_length=5)
    locator: str = Field(..., min_length=3)
    url: str | None = None


class FactCard(BaseModel):
    """Schema for verified domain fact cards in facts/*.json."""

    id: str = Field(..., pattern=r"^[a-z0-9_]+$")
    domain: str = Field(..., min_length=3)
    calc_type: str = Field(..., min_length=3)
    title: str = Field(..., min_length=5)
    hook_question: str = Field(..., min_length=10)
    inputs: dict[str, Any]
    boundary_conditions: list[str] = Field(..., min_length=1)
    trade_off: str = Field(..., min_length=10)
    takeaway: str = Field(..., min_length=10)
    source: SourceRef


class VerifiedBrief(BaseModel):
    """Audited engineering brief produced by src/calc.py."""

    id: str
    domain: str
    calc_type: str
    title: str
    hook_question: str
    inputs: dict[str, Any]
    derived_metrics: dict[str, Any]
    chart_spec: dict[str, Any]
    boundary_conditions: list[str]
    trade_off: str
    takeaway: str
    source: SourceRef
    allowed_numbers: list[float]


def require_unit(item: dict[str, Any], expected_unit: str, field_name: str) -> float:
    """Validate a MeasuredQuantity dict and return its numeric value in expected_unit."""
    qty = MeasuredQuantity.model_validate(item)
    if qty.unit == expected_unit:
        return float(qty.value)
    factor = UNIT_CONVERSIONS.get((qty.unit, expected_unit))
    if factor is not None:
        return float(qty.value) * factor
    if expected_unit == "deg C" and qty.unit == "K":
        return float(qty.value) - 273.15
    if expected_unit == "K" and qty.unit == "deg C":
        return float(qty.value) + 273.15
    raise ValueError(
        f"Unit mismatch for {field_name}: expected {expected_unit!r}, got {qty.unit!r}"
    )


def extract_numbers(text: str) -> list[float]:
    """Extract numeric literals from prose while ignoring identifier subscripts (C44, R2, SiO2)."""
    matches = _NUMBER_PATTERN.findall(text)
    numbers: list[float] = []
    for raw in matches:
        cleaned = raw.replace(",", "")
        try:
            numbers.append(float(cleaned))
        except ValueError:
            continue
    return numbers


def _collect_numbers(obj: Any, bucket: set[float]) -> None:
    """Recursively collect numeric values and rounded float variants from brief structures."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        val = float(obj)
        bucket.add(val)
        if not val.is_integer():
            bucket.add(round(val, 1))
            bucket.add(round(val, 2))
            bucket.add(round(val, 3))
        return
    if isinstance(obj, str):
        for num in extract_numbers(obj):
            bucket.add(num)
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, bucket)
        return
    if isinstance(obj, list):
        for item in obj:
            _collect_numbers(item, bucket)


def _calc_pugh_elasticity(inputs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute Voigt-Reuss-Hill moduli, Pugh B/G, Cauchy pressure, and Born stability."""
    pugh_threshold = require_unit(
        inputs["pugh_threshold_b_over_g"], "dimensionless", "pugh_threshold_b_over_g"
    )
    elastic_benchmarks = inputs.get("elastic_benchmarks", [])
    experimental_alloys = inputs.get("experimental_alloys", [])
    if not elastic_benchmarks:
        raise ValueError("pugh_elasticity requires non-empty inputs.elastic_benchmarks")

    elastic_results: list[dict[str, Any]] = []
    for entry in elastic_benchmarks:
        name = str(entry["name"])
        c11 = require_unit(entry["C11"], "GPa", f"{name}.C11")
        c12 = require_unit(entry["C12"], "GPa", f"{name}.C12")
        c44 = require_unit(entry["C44"], "GPa", f"{name}.C44")

        born_stable = (c11 - c12 > 0.0) and (c11 + 2.0 * c12 > 0.0) and (c44 > 0.0)
        if not born_stable:
            raise ValueError(f"Elastic benchmark {name} violates Born stability criteria")

        b_vrh = (c11 + 2.0 * c12) / 3.0
        g_voigt = (c11 - c12 + 3.0 * c44) / 5.0
        g_reuss = (5.0 * (c11 - c12) * c44) / (4.0 * c44 + 3.0 * (c11 - c12))
        g_hill = 0.5 * (g_voigt + g_reuss)
        pugh_b_g = b_vrh / g_hill
        pugh_g_b = g_hill / b_vrh
        cauchy_pressure = c12 - c44
        poisson = (3.0 * b_vrh - 2.0 * g_hill) / (2.0 * (3.0 * b_vrh + g_hill))

        elastic_results.append(
            {
                "name": name,
                "B_GPa": round(b_vrh, 2),
                "G_hill_GPa": round(g_hill, 2),
                "pugh_B_over_G": round(pugh_b_g, 2),
                "pugh_G_over_B": round(pugh_g_b, 3),
                "cauchy_pressure_GPa": round(cauchy_pressure, 2),
                "poisson_ratio": round(poisson, 3),
                "ductile_by_pugh": pugh_b_g >= pugh_threshold,
                "born_stable": born_stable,
            }
        )

    alloy_results: list[dict[str, Any]] = []
    for alloy in experimental_alloys:
        name = str(alloy["name"])
        ys_mpa = require_unit(alloy["yield_strength"], "MPa", f"{name}.yield_strength")
        temp_k = require_unit(alloy["temperature"], "K", f"{name}.temperature")
        strain_pct = require_unit(alloy["plastic_strain_pct"], "%", f"{name}.plastic_strain_pct")
        alloy_results.append(
            {
                "name": name,
                "yield_strength_MPa": round(ys_mpa, 1),
                "temperature_K": round(temp_k, 1),
                "plastic_strain_pct": round(strain_pct, 1),
            }
        )

    strength_gap_mpa = 0.0
    if len(alloy_results) >= 3:
        strength_gap_mpa = round(
            alloy_results[0]["yield_strength_MPa"] - alloy_results[2]["yield_strength_MPa"], 1
        )

    derived = {
        "pugh_threshold_B_over_G": pugh_threshold,
        "elastic_benchmarks": elastic_results,
        "experimental_alloys": alloy_results,
        "nbmotaw_vs_tanbhfzrti_gap_MPa": strength_gap_mpa,
    }
    chart_spec = {
        "kind": "dual_bar",
        "panel_title": "Pugh Ratio (B/G) vs. Measured Yield Strength (296 K)",
        "left": {
            "title": "BCC Pugh Ratio (B/G)",
            "labels": [e["name"].replace(" (BCC)", "") for e in elastic_results],
            "values": [e["pugh_B_over_G"] for e in elastic_results],
            "threshold": pugh_threshold,
            "threshold_label": f"Pugh Criterion = {pugh_threshold}",
            "ylabel": "B/G Ratio",
        },
        "right": {
            "title": "296 K Compressive YS (MPa)",
            "labels": [a["name"] for a in alloy_results],
            "values": [a["yield_strength_MPa"] for a in alloy_results],
            "annotations": [f"{a['plastic_strain_pct']:.1f}% strain" for a in alloy_results],
            "ylabel": "Yield Strength (MPa)",
        },
    }
    return derived, chart_spec


def _calc_flotation_leakage(inputs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute leakage R2 inflation vs chronological evaluation over persistence."""
    dataset_rows = int(require_unit(inputs["dataset_rows"], "rows", "dataset_rows"))
    test_assays = int(require_unit(inputs["test_assays"], "assays", "test_assays"))
    benchmarks = inputs.get("benchmarks", [])
    fe = inputs.get("fe_benchmarks", {})
    if not benchmarks:
        raise ValueError("flotation_leakage_benchmark requires non-empty inputs.benchmarks")

    parsed_sio2: list[dict[str, Any]] = []
    for row in benchmarks:
        r2 = require_unit(row["r2"], "dimensionless", f"{row['label']}.r2")
        parsed_sio2.append(
            {
                "label": str(row["label"]),
                "target": str(row["target"]),
                "r2": round(r2, 3),
                "regime": str(row["regime"]),
            }
        )

    fe_persist = require_unit(fe["persistence_r2"], "dimensionless", "fe.persistence_r2")
    fe_ridge = require_unit(fe["ridge_past_assays_r2"], "dimensionless", "fe.ridge_past_assays_r2")
    fe_sensor = require_unit(fe["sensor_only_xgb_r2"], "dimensionless", "fe.sensor_only_xgb_r2")
    fe_leaky = require_unit(fe["leaky_lag_xgb_r2"], "dimensionless", "fe.leaky_lag_xgb_r2")

    sio2_leaky = max(r["r2"] for r in parsed_sio2)
    sio2_honest = next(r["r2"] for r in parsed_sio2 if r["label"].startswith("Honest Ridge"))
    sio2_persist = next(r["r2"] for r in parsed_sio2 if r["label"].startswith("Persistence"))

    fe_skill = 1.0 - (1.0 - fe_ridge) / (1.0 - fe_persist)
    sio2_skill = 1.0 - (1.0 - sio2_honest) / (1.0 - sio2_persist)

    derived = {
        "dataset_rows": dataset_rows,
        "test_assays": test_assays,
        "sio2_r2_inflation": round(sio2_leaky - sio2_honest, 3),
        "fe_r2_inflation": round(fe_leaky - fe_ridge, 3),
        "fe_skill_vs_persistence": round(fe_skill, 3),
        "sio2_skill_vs_persistence": round(sio2_skill, 3),
        "fe_summary": {
            "persistence_r2": round(fe_persist, 3),
            "ridge_r2": round(fe_ridge, 3),
            "sensor_only_xgb_r2": round(fe_sensor, 3),
            "leaky_lag_xgb_r2": round(fe_leaky, 3),
        },
        "sio2_summary": parsed_sio2,
    }
    chart_spec = {
        "kind": "horizontal_bar",
        "panel_title": "Iron Ore Flotation Soft Sensor: Leaked vs. Time-Ordered R2 (SiO2)",
        "labels": [r["label"] for r in parsed_sio2],
        "values": [r["r2"] for r in parsed_sio2],
        "regimes": [r["regime"] for r in parsed_sio2],
        "threshold": sio2_persist,
        "threshold_label": f"Persistence R2 = {sio2_persist:.3f}",
        "xlabel": "Test Set R2 (677 Hourly Assays)",
    }
    return derived, chart_spec


def _calc_cil_carbon_loading(inputs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute CIL carbon gold inventory per m3 of pulp and residence envelope."""
    res_min = require_unit(inputs["slurry_total_residence_min"], "h", "slurry_total_residence_min")
    res_max = require_unit(inputs["slurry_total_residence_max"], "h", "slurry_total_residence_max")
    stage_min = int(require_unit(inputs["stage_count_min"], "stages", "stage_count_min"))
    stage_max = int(require_unit(inputs["stage_count_max"], "stages", "stage_count_max"))
    stage_h_min = require_unit(inputs["stage_residence_min"], "h", "stage_residence_min")
    stage_h_max = require_unit(inputs["stage_residence_max"], "h", "stage_residence_max")
    c_min = require_unit(inputs["carbon_conc_min"], "g/L", "carbon_conc_min")
    c_max = require_unit(inputs["carbon_conc_max"], "g/L", "carbon_conc_max")
    l_min = require_unit(inputs["loaded_carbon_min"], "g/t", "loaded_carbon_min")
    l_max = require_unit(inputs["loaded_carbon_max"], "g/t", "loaded_carbon_max")
    c_nom = require_unit(inputs["nominal_carbon_conc"], "g/L", "nominal_carbon_conc")
    l_nom = require_unit(inputs["nominal_carbon_loading"], "g/t", "nominal_carbon_loading")

    # 1 g/L = 1 kg/m3 = 0.001 t carbon / m3 slurry; loading in g/t -> g Au / m3 slurry
    au_per_m3_nom = (c_nom / 1000.0) * l_nom
    au_per_m3_min = (c_min / 1000.0) * l_min
    au_per_m3_max = (c_max / 1000.0) * l_max

    derived = {
        "slurry_residence_range_h": [res_min, res_max],
        "stage_count_range": [stage_min, stage_max],
        "stage_residence_range_h": [stage_h_min, stage_h_max],
        "carbon_conc_kg_per_m3_range": [c_min, c_max],
        "loaded_carbon_kg_per_t_range": [round(l_min / 1000.0, 1), round(l_max / 1000.0, 1)],
        "nominal_au_inventory_g_per_m3": round(au_per_m3_nom, 1),
        "min_au_inventory_g_per_m3": round(au_per_m3_min, 1),
        "max_au_inventory_g_per_m3": round(au_per_m3_max, 1),
    }
    chart_spec = {
        "kind": "range_bar",
        "panel_title": "CIL Gold Inventory Envelope (g Au / m3 Slurry)",
        "labels": ["Min Envelope\n(10 g/L @ 2 kg/t)", "Nominal Plant\n(20 g/L @ 4 kg/t)", "Max Envelope\n(30 g/L @ 8 kg/t)"],
        "values": [round(au_per_m3_min, 1), round(au_per_m3_nom, 1), round(au_per_m3_max, 1)],
        "ylabel": "Gold on Carbon (g Au / m3 slurry)",
    }
    return derived, chart_spec


def _calc_mlip_elastic_softening(inputs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute shear constant C44 softening factors and Born instability counts."""
    elements = inputs.get("elements", [])
    if not elements:
        raise ValueError("mlip_elastic_softening requires non-empty inputs.elements")

    comparisons: list[dict[str, Any]] = []
    unstable_count = 0
    positive_ratios: list[float] = []

    for row in elements:
        el = str(row["element"])
        c44_ref = require_unit(row["C44_ref"], "GPa", f"{el}.C44_ref")
        preds = {
            "CHGNet": require_unit(row["chgnet_C44"], "GPa", f"{el}.chgnet_C44"),
            "MACE-MP-0": require_unit(row["mace_C44"], "GPa", f"{el}.mace_C44"),
            "SevenNet-0": require_unit(row["sevennet_C44"], "GPa", f"{el}.sevennet_C44"),
        }
        ratios: dict[str, float | None] = {}
        for model_name, pred_val in preds.items():
            if pred_val <= 0.0:
                unstable_count += 1
                ratios[model_name] = None
            else:
                ratio = round(c44_ref / pred_val, 2)
                ratios[model_name] = ratio
                positive_ratios.append(ratio)

        comparisons.append(
            {
                "element": el,
                "C44_ref_GPa": round(c44_ref, 2),
                "predictions_GPa": {k: round(v, 2) for k, v in preds.items()},
                "softening_factor_ref_over_pred": ratios,
            }
        )

    max_softening = round(max(positive_ratios), 1) if positive_ratios else 0.0
    derived = {
        "elements_evaluated": len(comparisons),
        "unstable_c44_count_in_subset": unstable_count,
        "max_positive_softening_factor": max_softening,
        "comparisons": comparisons,
    }
    chart_spec = {
        "kind": "grouped_bar",
        "panel_title": "Shear Constant C44: Reference vs. Foundation MLIPs (GPa)",
        "labels": [c["element"] for c in comparisons],
        "series": {
            "Reference": [c["C44_ref_GPa"] for c in comparisons],
            "CHGNet": [c["predictions_GPa"]["CHGNet"] for c in comparisons],
            "MACE-MP-0": [c["predictions_GPa"]["MACE-MP-0"] for c in comparisons],
            "SevenNet-0": [c["predictions_GPa"]["SevenNet-0"] for c in comparisons],
        },
        "ylabel": "Shear Constant C44 (GPa)",
    }
    return derived, chart_spec


_CALC_DISPATCH = {
    "pugh_elasticity": _calc_pugh_elasticity,
    "flotation_leakage_benchmark": _calc_flotation_leakage,
    "cil_carbon_loading": _calc_cil_carbon_loading,
    "mlip_elastic_softening": _calc_mlip_elastic_softening,
}


def build_verified_brief(fact_path: Path, output_path: Path | None = None) -> VerifiedBrief:
    """Load, validate, and compute deterministic outputs for a fact card."""
    fact_path = Path(fact_path)
    if not fact_path.exists():
        raise FileNotFoundError(f"Fact card not found: {fact_path}")

    raw_data = json.loads(fact_path.read_text(encoding="utf-8"))
    card = FactCard.model_validate(raw_data)

    calc_fn = _CALC_DISPATCH.get(card.calc_type)
    if calc_fn is None:
        raise ValueError(
            f"Unsupported calc_type {card.calc_type!r} in {fact_path}. "
            f"Supported: {sorted(_CALC_DISPATCH)}"
        )

    derived_metrics, chart_spec = calc_fn(card.inputs)

    number_bucket: set[float] = set()
    _collect_numbers(card.inputs, number_bucket)
    _collect_numbers(derived_metrics, number_bucket)
    _collect_numbers(card.hook_question, number_bucket)
    _collect_numbers(card.boundary_conditions, number_bucket)
    _collect_numbers(card.trade_off, number_bucket)
    _collect_numbers(card.takeaway, number_bucket)
    _collect_numbers(card.source.citation, number_bucket)

    brief = VerifiedBrief(
        id=card.id,
        domain=card.domain,
        calc_type=card.calc_type,
        title=card.title,
        hook_question=card.hook_question,
        inputs=card.inputs,
        derived_metrics=derived_metrics,
        chart_spec=chart_spec,
        boundary_conditions=card.boundary_conditions,
        trade_off=card.trade_off,
        takeaway=card.takeaway,
        source=card.source,
        allowed_numbers=sorted(number_bucket),
    )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(brief.model_dump(), indent=2),
            encoding="utf-8",
        )

    return brief
