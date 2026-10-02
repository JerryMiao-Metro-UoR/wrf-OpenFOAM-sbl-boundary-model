# -*- coding: utf-8 -*-
"""Category-balanced WRF multi-slice walk-forward calibration.

Keep this file beside:

* ``wrf_multislice_walkforward_calibration.py``
* ``WRF_case_trimodel_v4.py``
* ``somrath_cuxart_three_model_full_time_comparison.py``

The original walk-forward orchestration and coefficient search are reused.  It
retains the robust S2/near-zero corrections and replaces the earlier ad-hoc
per-variable weights with a hierarchical, category-balanced objective:

1. ``k``, ``Km`` and ``Kh`` use a bounded symmetric profile error, so a QNSE
   target at its numerical floor cannot create a million-scale relative error.
2. The vertical comparison mask is fixed by height and is independent of the
   candidate coefficients.
3. PBLH is retained in output tables as a diagnostic but has zero calibration
   weight because the present highest-active-level diagnostic is unreliable
   when isolated residual TKE remains aloft.
4. Floor contact is reported but is not added to the primary objective.  Only
   cap contact remains a numerical penalty; differences caused by excessive
   candidate collapse are already penalised by the bounded state errors.
5. Output categories are equally weighted: turbulent state (k, Km, Kh), surface
   exchange (u*, w'theta') and mean state (U, theta).  Variables are equally
   weighted inside each category.  Momentum flux, epsilon and PBLH remain in
   the diagnostic tables but are not separate votes in the objective.
6. The process score is the equal mean of S, B and T.  dk/dt remains a
   diagnostic because dk/dt = S + B + T - epsilon and is not independent.
7. Segment weights can exclude a collapsed QNSE reference state, exclude S2,
   downweight S2, or reproduce the all-segment aggregation.

Recommended run (reference-quality gate; S2 is ignored only in hours where its
QNSE target is numerically collapsed):

    python wrf_multislice_walkforward_category_balanced.py

Strict leave-S2-out sensitivity:

    python wrf_multislice_walkforward_category_balanced.py --policy exclude-s2 \
        --output-dir wrf_walkforward_leave_S2_out

Downweighted-S2 sensitivity:

    python wrf_multislice_walkforward_category_balanced.py --policy downweight-s2 \
        --s2-weight 0.10 --output-dir wrf_walkforward_S2_weight_0p1

The 21--22 UTC result from the original dataset is no longer an untouched
holdout after this score was designed.  The second WSP WRF dataset was used in
earlier spatial screening, so a frozen rerun on it is a cross-file sensitivity,
not independent external validation.  Use a further unscreened archive for a
genuinely independent test.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
import argparse
import json

import numpy as np
import pandas as pd

import somrath_cuxart_three_model_full_time_comparison as base
import WRF_case_trimodel_v4 as real
import wrf_multislice_walkforward_calibration as legacy


OUTPUT_DIAGNOSTICS = (
    "ustar", "k", "Km", "momentum_flux", "PBLH", "Kh", "wtheta",
    "U", "theta", "epsilon",
)
PROCESS_DIAGNOSTICS = ("S", "B", "T", "dk_dt")

# These are reported as effective weights only.  The implementation below
# evaluates the three categories explicitly, preventing a future change in the
# number of variables in one category from silently changing another category.
CATEGORY_OUTPUTS = {
    "turbulent_state": ("k", "Km", "Kh"),
    "surface_exchange": ("ustar", "wtheta"),
    "mean_state": ("U", "theta"),
}
SCORED_PROCESS_TERMS = ("S", "B", "T")

CATEGORY_BALANCED_EFFECTIVE_OUTPUT_WEIGHTS = {
    "ustar": 1.0 / 6.0,
    "k": 1.0 / 9.0,
    "Km": 1.0 / 9.0,
    "momentum_flux": 0.0,
    "PBLH": 0.0,
    "Kh": 1.0 / 9.0,
    "wtheta": 1.0 / 6.0,
    "U": 1.0 / 6.0,
    "theta": 1.0 / 6.0,
    "epsilon": 0.0,
}
CATEGORY_BALANCED_EFFECTIVE_PROCESS_WEIGHTS = {
    "S": 1.0 / 3.0,
    "B": 1.0 / 3.0,
    "T": 1.0 / 3.0,
    "dk_dt": 0.0,
}

POLICIES = ("reference-qc", "exclude-s2", "downweight-s2", "include-all")

# These values are frozen once CLI parsing finishes and remain unchanged for
# every candidate in a run.  QNSE quality therefore cannot depend on the
# candidate being evaluated.
POLICY = "reference-qc"
S2_WEIGHT = 0.10
REFERENCE_K_FLOOR_FRACTION_THRESHOLD = 0.50
REFERENCE_PBLH_DZ_THRESHOLD = 2.0

REFERENCE_QC: dict[tuple[int, int], dict[str, Any]] = {}


def validate_theta_reconstruction() -> None:
    """Stop before a long run if the old T00-dependent pathway is present."""

    class DummyDataset:
        variables: dict[str, Any] = {}
        attrs = {"T00": 290.0}

    value = float(real._t00_value(DummyDataset()))
    if not np.isclose(value, 300.0):
        raise RuntimeError(
            "WRF_case_trimodel_v4._t00_value still depends on dataset T00. "
            "Use the corrected implementation that always returns "
            "WRF_THETA_REFERENCE_K = 300.0 K before running calibration."
        )


def fixed_secondary_mask(
    out: dict[str, Any],
    config: base.PhysicalNumericalConfig,
) -> np.ndarray:
    """Candidate-independent comparison domain below the diagnostic height."""

    z = np.asarray(out["z_secondary"], dtype=float)
    mask = np.asarray(
        base.interior_height_mask(z, config.diagnostic_height_max_m),
        dtype=bool,
    )
    if np.count_nonzero(mask) < 3:
        raise RuntimeError("Fewer than three fixed secondary levels are available.")
    return mask


def rms(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.sqrt(np.nanmean(arr * arr)))


def bounded_symmetric_profile_error(
    candidate: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Bounded error for non-negative states and robust error for signed terms."""

    a = np.asarray(candidate, dtype=float)[mask]
    b = np.asarray(target, dtype=float)[mask]
    numerator = rms(a - b)
    denominator = rms(a) + rms(b)
    return float(numerator / max(denominator, 1.0e-30))


def tail_fraction_at_floor(
    out: dict[str, Any],
    variable: str,
    floor: float,
    indices: np.ndarray,
    mask: np.ndarray,
) -> float:
    arr = np.asarray(out[variable], dtype=float)[indices][:, mask]
    return float(np.nanmean(arr <= floor * (1.0 + 1.0e-12)))


def tail_profile_rms(
    out: dict[str, Any],
    variable: str,
    indices: np.ndarray,
    mask: np.ndarray,
) -> float:
    arr = np.asarray(out[variable], dtype=float)[indices][:, mask]
    per_time = np.sqrt(np.nanmean(arr * arr, axis=1))
    return rms(per_time)


def reference_quality(
    case: legacy.PreparedHourSegment,
    cfg: legacy.WalkForwardConfig,
) -> dict[str, Any]:
    """Return a candidate-independent QC classification for one QNSE target."""

    key = (case.hour_start, case.segment_id)
    cached = REFERENCE_QC.get(key)
    if cached is not None:
        return cached

    legacy.ensure_reference_outputs(case)
    assert case.qnse_out is not None
    out = case.qnse_out
    idx = legacy.tail_indices(out, cfg)
    mask = fixed_secondary_mask(out, case.config)
    pblh = np.asarray(real._model_pblh(out, case.config), dtype=float)[idx]
    pblh_median = float(np.nanmedian(pblh))
    k_floor_fraction = tail_fraction_at_floor(
        out, "k", case.config.k_floor, idx, mask
    )
    epsilon_floor_fraction = tail_fraction_at_floor(
        out, "epsilon", case.config.epsilon_floor, idx, mask
    )
    km_rms = tail_profile_rms(out, "Km", idx, mask)
    kh_rms = tail_profile_rms(out, "Kh", idx, mask)

    # Both conditions must hold: extensive numerical-floor contact and a
    # turbulent layer no deeper than two grid spacings.  This distinguishes a
    # whole-column numerical collapse from a physically shallow but finite SBL.
    degenerate = bool(
        k_floor_fraction >= REFERENCE_K_FLOOR_FRACTION_THRESHOLD
        and pblh_median <= REFERENCE_PBLH_DZ_THRESHOLD * case.config.dz_m
    )

    row = {
        "hour_start": case.hour_start,
        "hour_end": case.hour_end,
        "segment_id": case.segment_id,
        "reference_qnse_degenerate": degenerate,
        "reference_qnse_k_floor_fraction_tail": k_floor_fraction,
        "reference_qnse_epsilon_floor_fraction_tail": epsilon_floor_fraction,
        "reference_qnse_pblh_median_tail_m": pblh_median,
        "reference_qnse_Km_rms_tail": km_rms,
        "reference_qnse_Kh_rms_tail": kh_rms,
        "k_floor_fraction_threshold": REFERENCE_K_FLOOR_FRACTION_THRESHOLD,
        "pblh_threshold_m": REFERENCE_PBLH_DZ_THRESHOLD * case.config.dz_m,
    }
    REFERENCE_QC[key] = row
    return row


def calibration_weight(
    case: legacy.PreparedHourSegment,
    cfg: legacy.WalkForwardConfig,
) -> tuple[float, dict[str, Any]]:
    qc = reference_quality(case, cfg)
    if POLICY == "reference-qc":
        weight = 0.0 if qc["reference_qnse_degenerate"] else 1.0
    elif POLICY == "exclude-s2":
        weight = 0.0 if case.segment_id == 2 else 1.0
    elif POLICY == "downweight-s2":
        weight = S2_WEIGHT if case.segment_id == 2 else 1.0
    elif POLICY == "include-all":
        weight = 1.0
    else:  # protected by argparse, retained for imported use
        raise ValueError(f"Unknown policy: {POLICY}")
    return float(weight), qc


def weighted_robust_statistics(
    scores: list[float],
    weights: list[float],
    cfg: legacy.WalkForwardConfig,
) -> tuple[float, float, float]:
    values = np.asarray(scores, dtype=float)
    w = np.asarray(weights, dtype=float)
    valid = np.isfinite(values) & np.isfinite(w) & (w > 0.0)
    if np.count_nonzero(valid) < cfg.min_valid_segments:
        raise RuntimeError(
            f"Only {np.count_nonzero(valid)} positive-weight segments remain; "
            f"need at least {cfg.min_valid_segments}."
        )
    values = values[valid]
    w = w[valid]
    mean = float(np.sum(w * values) / np.sum(w))
    variance = float(np.sum(w * (values - mean) ** 2) / np.sum(w))
    std = float(np.sqrt(max(variance, 0.0)))
    robust = mean + cfg.spatial_std_penalty * std
    return float(robust), mean, std


def cap_only_penalty(
    candidate: dict[str, Any],
    idx: np.ndarray,
    cfg: legacy.WalkForwardConfig,
) -> float:
    cap = 0.0
    for key in ("Km_cap_fraction", "Kepsilon_cap_fraction"):
        if key in candidate:
            cap = max(cap, float(np.nanmax(np.asarray(candidate[key])[idx])))
    return float(10.0 * max(0.0, cap - cfg.cap_fraction_tolerance))


def aggregate_category_scores(
    output: dict[str, float],
    process: dict[str, float],
) -> tuple[float, float, dict[str, float]]:
    """Return the equal-category output score and equal-term process score."""

    category_scores = {
        category: float(np.mean([output[name] for name in members]))
        for category, members in CATEGORY_OUTPUTS.items()
    }
    output_score = float(np.mean(list(category_scores.values())))
    process_score = float(np.mean([process[name] for name in SCORED_PROCESS_TERMS]))
    return output_score, process_score, category_scores


def category_balanced_score_ke_vs_qnse(
    ke: dict[str, Any],
    qnse: dict[str, Any],
    config: base.PhysicalNumericalConfig,
    cfg: legacy.WalkForwardConfig,
) -> dict[str, float]:
    """Near-zero-safe score with equal weighting by physical category."""

    if not np.allclose(ke["time_s"], qnse["time_s"]):
        raise ValueError("KE and QNSE saved times do not match.")

    idx = legacy.tail_indices(ke, cfg)
    sec = fixed_secondary_mask(qnse, config)
    z_primary = np.asarray(qnse["z_primary"], dtype=float)
    primary = z_primary <= config.diagnostic_height_max_m

    out_acc: dict[str, list[float]] = {k: [] for k in OUTPUT_DIAGNOSTICS}
    proc_acc: dict[str, list[float]] = {k: [] for k in PROCESS_DIAGNOSTICS}
    h_ke = np.asarray(real._model_pblh(ke, config), dtype=float)
    h_q = np.asarray(real._model_pblh(qnse, config), dtype=float)

    for ti in idx:
        ustar_scale = max(abs(float(qnse["ustar"][ti])), 0.02)
        out_acc["ustar"].append(
            abs(float(ke["ustar"][ti] - qnse["ustar"][ti])) / ustar_scale
        )

        q_u = np.asarray(qnse["U"][ti], dtype=float)[primary]
        k_u = np.asarray(ke["U"][ti], dtype=float)[primary]
        out_acc["U"].append(rms(k_u - q_u) / max(rms(q_u), 1.0))

        q_theta = np.asarray(qnse["theta"][ti], dtype=float)[primary]
        k_theta = np.asarray(ke["theta"][ti], dtype=float)[primary]
        theta_scale = max(float(np.nanmax(q_theta) - np.nanmin(q_theta)), 1.0)
        out_acc["theta"].append(rms(k_theta - q_theta) / theta_scale)

        # Retained for reporting, but PBLH is not a scored category member.
        out_acc["PBLH"].append(
            abs(float(h_ke[ti] - h_q[ti])) / max(abs(float(h_q[ti])), config.dz_m)
        )

        for variable in ("k", "Km", "Kh", "momentum_flux", "wtheta", "epsilon"):
            out_acc[variable].append(
                bounded_symmetric_profile_error(
                    ke[variable][ti], qnse[variable][ti], sec
                )
            )
        for variable in PROCESS_DIAGNOSTICS:
            proc_acc[variable].append(
                bounded_symmetric_profile_error(
                    ke[variable][ti], qnse[variable][ti], sec
                )
            )

    output = {name: rms(np.asarray(values)) for name, values in out_acc.items()}
    process = {name: rms(np.asarray(values)) for name, values in proc_acc.items()}
    output_score, process_score, category_scores = aggregate_category_scores(
        output, process
    )
    penalty = cap_only_penalty(ke, idx, cfg)
    total = (
        cfg.output_group_fraction * output_score
        + cfg.process_group_fraction * process_score
        + penalty
    )

    ke_k_floor = tail_fraction_at_floor(ke, "k", config.k_floor, idx, sec)
    q_k_floor = tail_fraction_at_floor(qnse, "k", config.k_floor, idx, sec)
    ke_eps_floor = tail_fraction_at_floor(
        ke, "epsilon", config.epsilon_floor, idx, sec
    )
    q_eps_floor = tail_fraction_at_floor(
        qnse, "epsilon", config.epsilon_floor, idx, sec
    )

    row: dict[str, float] = {
        "score_total": float(total),
        "score_output": float(output_score),
        "score_process": float(process_score),
        "score_output_turbulent_state": category_scores["turbulent_state"],
        "score_output_surface_exchange": category_scores["surface_exchange"],
        "score_output_mean_state": category_scores["mean_state"],
        "numerical_penalty": float(penalty),
        "diagnostic_candidate_k_floor_fraction": ke_k_floor,
        "diagnostic_qnse_k_floor_fraction": q_k_floor,
        "diagnostic_candidate_epsilon_floor_fraction": ke_eps_floor,
        "diagnostic_qnse_epsilon_floor_fraction": q_eps_floor,
    }
    row.update({f"E_{name}": float(value) for name, value in output.items()})
    row.update({f"P_{name}": float(value) for name, value in process.items()})
    return row


def robust_evaluate_candidate_on_cases(
    coefficients: base.EpsilonCoefficients,
    cases: list[legacy.PreparedHourSegment],
    cfg: legacy.WalkForwardConfig,
) -> legacy.CandidateResult:
    segment_scores: dict[int, float] = {}
    segment_rows: list[dict[str, Any]] = []
    scores: list[float] = []
    weights: list[float] = []

    for case in cases:
        legacy.ensure_reference_outputs(case)
        assert case.qnse_out is not None
        ke_out = real.run_kepsilon_real(
            case.config, coefficients, case.real_input, case.rc
        )
        metrics = category_balanced_score_ke_vs_qnse(
            ke_out, case.qnse_out, case.config, cfg
        )
        score = float(metrics["score_total"])
        weight, qc = calibration_weight(case, cfg)
        segment_scores[case.segment_id] = score
        scores.append(score)
        weights.append(weight)
        segment_rows.append({
            "hour_start": case.hour_start,
            "hour_end": case.hour_end,
            "segment_id": case.segment_id,
            "lon_min": case.lon_min,
            "lon_max": case.lon_max,
            "calibration_weight": weight,
            "included_in_objective": bool(weight > 0.0),
            "segment_policy": POLICY,
            **qc,
            **legacy.coeff_dict(coefficients),
            **metrics,
        })

    robust, mean, std = weighted_robust_statistics(scores, weights, cfg)
    return legacy.CandidateResult(
        coefficients=coefficients,
        robust_score=robust,
        mean_score=mean,
        std_score=std,
        segment_scores=segment_scores,
        segment_rows=segment_rows,
    )


def robust_aggregate_precomputed_baseline(
    cases: list[legacy.PreparedHourSegment],
    which: str,
    cfg: legacy.WalkForwardConfig,
) -> tuple[float, float, float, list[dict[str, Any]]]:
    scores: list[float] = []
    weights: list[float] = []
    rows: list[dict[str, Any]] = []

    for case in cases:
        legacy.ensure_reference_outputs(case)
        assert case.qnse_out is not None
        if which == "original":
            assert case.original_out is not None
            out = case.original_out
        elif which == "modified":
            assert case.modified_out is not None
            out = case.modified_out
        else:
            raise ValueError(which)

        metrics = category_balanced_score_ke_vs_qnse(
            out, case.qnse_out, case.config, cfg
        )
        weight, qc = calibration_weight(case, cfg)
        scores.append(float(metrics["score_total"]))
        weights.append(weight)
        rows.append({
            "hour_start": case.hour_start,
            "hour_end": case.hour_end,
            "segment_id": case.segment_id,
            "model": which,
            "calibration_weight": weight,
            "included_in_objective": bool(weight > 0.0),
            "segment_policy": POLICY,
            **qc,
            **metrics,
        })

    robust, mean, std = weighted_robust_statistics(scores, weights, cfg)
    return robust, mean, std, rows


def install_category_balanced_revision() -> None:
    """Patch only the score/aggregation hooks used by the legacy runner."""

    legacy.OUTPUT_WEIGHTS = dict(CATEGORY_BALANCED_EFFECTIVE_OUTPUT_WEIGHTS)
    legacy.PROCESS_WEIGHTS = dict(CATEGORY_BALANCED_EFFECTIVE_PROCESS_WEIGHTS)
    legacy.active_secondary_mask = (
        lambda ke, qnse, config, ti: fixed_secondary_mask(qnse, config)
    )
    legacy.score_ke_vs_qnse = category_balanced_score_ke_vs_qnse
    legacy.evaluate_candidate_on_cases = robust_evaluate_candidate_on_cases
    legacy.aggregate_precomputed_baseline = robust_aggregate_precomputed_baseline


def save_revision_metadata(output_dir: Path, cfg: legacy.WalkForwardConfig) -> None:
    qc_rows = sorted(
        REFERENCE_QC.values(),
        key=lambda row: (int(row["hour_start"]), int(row["segment_id"])),
    )
    if qc_rows:
        pd.DataFrame(qc_rows).to_csv(
            output_dir / "reference_target_qc.csv", index=False
        )

    metadata_path = output_dir / "experiment_metadata.json"
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
    else:
        metadata = {"walk_forward_config": asdict(cfg)}

    metadata["category_balanced_revision"] = {
        "score_version": "category-balanced-v1",
        "policy": POLICY,
        "s2_weight_when_downweighted": S2_WEIGHT,
        "reference_k_floor_fraction_threshold": (
            REFERENCE_K_FLOOR_FRACTION_THRESHOLD
        ),
        "reference_pblh_dz_threshold": REFERENCE_PBLH_DZ_THRESHOLD,
        "fixed_vertical_mask": True,
        "state_profile_error": "bounded_symmetric",
        "output_group_fraction": cfg.output_group_fraction,
        "process_group_fraction": cfg.process_group_fraction,
        "output_categories": {
            name: list(members) for name, members in CATEGORY_OUTPUTS.items()
        },
        "output_category_aggregation": "equal mean of category means",
        "process_terms_scored": list(SCORED_PROCESS_TERMS),
        "process_aggregation": "equal mean",
        "diagnostic_only_outputs": ["momentum_flux", "epsilon", "PBLH"],
        "diagnostic_only_process_terms": ["dk_dt"],
        "PBLH_in_primary_objective": False,
        "floor_contact_in_primary_penalty": False,
        "cap_contact_in_primary_penalty": True,
        "theta_reconstruction_check": "T + 300 K required",
        "external_validation_note": (
            "Freeze this policy and its thresholds before applying them to "
            "another file. The available second WSP archive was previously "
            "screened and therefore supports cross-file sensitivity only."
        ),
    }
    metadata["output_weights"] = dict(
        CATEGORY_BALANCED_EFFECTIVE_OUTPUT_WEIGHTS
    )
    metadata["process_weights"] = dict(
        CATEGORY_BALANCED_EFFECTIVE_PROCESS_WEIGHTS
    )
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)


def print_policy(cfg: legacy.WalkForwardConfig) -> None:
    print("\nCategory-balanced robust revision:")
    print(f"  segment policy: {POLICY}")
    if POLICY == "downweight-s2":
        print(f"  S2 weight: {S2_WEIGHT:g}")
    if POLICY == "reference-qc":
        print(
            "  exclude a segment-hour only when QNSE tail k-floor fraction >= "
            f"{REFERENCE_K_FLOOR_FRACTION_THRESHOLD:g} and median QNSE PBLH <= "
            f"{REFERENCE_PBLH_DZ_THRESHOLD:g} dz"
        )
    print("  k/Km/Kh errors: bounded symmetric")
    print("  output: equal mean of turbulent-state, surface-exchange and mean-state categories")
    print("  process: equal mean of S, B and T; dk/dt is diagnostic only")
    print("  comparison mask: fixed, candidate-independent")
    print("  PBLH and floor contact: diagnostic only")
    print(f"  output directory: {cfg.output_directory}")


def main() -> None:
    global POLICY, S2_WEIGHT
    global REFERENCE_K_FLOOR_FRACTION_THRESHOLD, REFERENCE_PBLH_DZ_THRESHOLD

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--policy", choices=POLICIES, default="reference-qc",
        help="Recommended default excludes only numerically degenerate QNSE targets.",
    )
    parser.add_argument(
        "--s2-weight", type=float, default=0.10,
        help="Weight used only with --policy downweight-s2.",
    )
    parser.add_argument(
        "--reference-k-floor-threshold", type=float, default=0.50,
        help="Tail QNSE k-floor fraction used by --policy reference-qc.",
    )
    parser.add_argument(
        "--reference-pblh-dz-threshold", type=float, default=2.0,
        help="Tail median QNSE PBLH/dz threshold used by reference QC.",
    )
    parser.add_argument(
        "--output-dir", default="wrf_multislice_walkforward_category_balanced",
    )
    args = parser.parse_args()

    if not 0.0 <= args.s2_weight <= 1.0:
        parser.error("--s2-weight must lie in [0, 1].")
    if not 0.0 <= args.reference_k_floor_threshold <= 1.0:
        parser.error("--reference-k-floor-threshold must lie in [0, 1].")
    if args.reference_pblh_dz_threshold < 0.0:
        parser.error("--reference-pblh-dz-threshold must be non-negative.")

    POLICY = args.policy
    S2_WEIGHT = float(args.s2_weight)
    REFERENCE_K_FLOOR_FRACTION_THRESHOLD = float(
        args.reference_k_floor_threshold
    )
    REFERENCE_PBLH_DZ_THRESHOLD = float(args.reference_pblh_dz_threshold)

    validate_theta_reconstruction()
    install_category_balanced_revision()
    cfg = replace(legacy.WF, output_directory=args.output_dir)
    print_policy(cfg)

    if args.dry_run:
        legacy.dry_run(cfg, quick=args.quick)
        return

    output_dir = legacy.run_experiment(cfg, quick=args.quick)
    save_revision_metadata(output_dir, cfg)
    print(f"Category-balanced metadata: {(output_dir / 'experiment_metadata.json').resolve()}")
    print(f"Reference-target QC: {(output_dir / 'reference_target_qc.csv').resolve()}")


if __name__ == "__main__":
    main()
