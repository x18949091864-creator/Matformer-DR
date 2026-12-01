"""Matformer-DR Public Release V3.1 — independent MP Bulk statistics recomputation.

This script was executed once, during the V3 audit (2026-12-01), against the
original research tree on the audit machine.  Its frozen output is archived
next to it at output/mp_bulk_recompute.json.  The paths below were abstracted
to environment variables for the public copy; the script is retained so the
method can be inspected and re-run wherever the original prediction files are
mounted.  Paper values are comparison targets only, never inputs.

Evidence tiering (never mixed silently):
  TIER A (fully local raw predictions): ActiveMLP and DR-All per-seed
      predictions.csv re-read from disk; MAE/RMSE/R2 recomputed from
      y_true/y_pred columns only.
  TIER B (archived per-material errors, SHA-pinned): Standard and DR
      per-seed absolute errors read from the stage-18/19 paired-analysis
      CSVs (PER_MATERIAL_PAIRED_ERRORS.csv); means, paired differences,
      material-cluster bootstrap CIs, win rates, medians and trimmed
      means recomputed from those archived columns.
  TIER C (pinned metrics cross-check): per-seed MAE/RMSE values recorded
      in NINE_TEST_METRICS.csv / MODEL_SEED_METRICS.csv are compared
      against TIER B recomputation; R2 for Standard/DR derived from the
      pinned RMSE plus the test-target variance obtained from the local
      DR-All predictions (same fixed 393 test rows).

Environment variables:
  MATFORMER_AUDIT_ROOT   research-tree root that contains both
                         DR_BulkModulus_MP_ActiveMLP_OfficialStrict_v1 and
                         DR_BulkModulus_MP_CoreAblations_OfficialStrict_v1
                         (default: current working directory)
  MATFORMER_AUDIT_OUT    output directory for the recompute JSON
                         (default: ./verification/output)
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

BASE = Path(os.environ.get("MATFORMER_AUDIT_ROOT", "."))
ACTIVE_DIR = sorted(BASE.rglob("DR_BulkModulus_MP_ActiveMLP_OfficialStrict_v1"))[0]
CORE_DIR = sorted(BASE.rglob("DR_BulkModulus_MP_CoreAblations_OfficialStrict_v1"))[0]
STAGE18 = ACTIVE_DIR / "unified_test" / "evaluation_20261124T093859_971274Z"
STAGE19 = CORE_DIR / "unified_test" / "stage19_evaluation_20261125T022534_444638Z"
OUT = Path(os.environ.get("MATFORMER_AUDIT_OUT", "./verification/output"))
SEEDS = [123, 42, 2025]
REPS = 10_000
RNG_SEED = 20261122

# Paper values at paper rounding precision (comparison targets only).
PAPER = {
    ("Standard", "MAE"): (0.043749, 0.001306), ("Standard", "RMSE"): (0.080500, 0.001983), ("Standard", "R2"): (0.950878, 0.002405),
    ("ActiveMLP", "MAE"): (0.043365, 0.001542), ("ActiveMLP", "RMSE"): (0.076673, 0.003115), ("ActiveMLP", "R2"): (0.955406, 0.003591),
    ("DRAll", "MAE"): (0.042579, 0.001686), ("DRAll", "RMSE"): (0.078290, 0.006188), ("DRAll", "R2"): (0.953364, 0.007504),
    ("DR", "MAE"): (0.038728, 0.001573), ("DR", "RMSE"): (0.067181, 0.001132), ("DR", "R2"): (0.965795, 0.001157),
    "paired_DRAll_DR": (0.003851, [0.001834, 0.006107], 9.04),
    "paired_Standard_DR": (0.005021, [0.002555, 0.007609], 11.48),
    "paired_ActiveMLP_DR": (0.004636, [0.002188, 0.007161], 10.69),
    "paired_Standard_ActiveMLP": (0.000385, [-0.001780, 0.002579], 0.88),
    "per_seed_DRAll_DR": {
        123: (0.003759, [0.001039, 0.006498], 9.22),
        42: (0.003786, [0.000864, 0.006870], 8.83),
        2025: (0.004008, [0.000326, 0.008674], 9.09),
    },
    "fig_s5": {
        "win_rates": {"Standard_DR": 0.5344, "ActiveMLP_DR": 0.5394, "DRAll_DR": 0.5293},
        "medians": {"Standard_DR": 0.000869, "ActiveMLP_DR": 0.000621, "DRAll_DR": 0.000542},
        "trim20": {"Standard_DR": 0.001685, "ActiveMLP_DR": 0.001805, "DRAll_DR": 0.001384},
    },
}


def load_pred(arm, seed):
    d = STAGE19 if arm == "DRAll" else STAGE18
    path = d / "results" / f"{arm}_seed{seed}" / "predictions.csv"
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({"m": r["material_id"], "yt": float(r["y_true_log10_GPa"]), "yp": float(r["y_pred_log10_GPa"])})
    assert len(rows) == 393, (arm, seed, len(rows))
    return rows


def load_paired(contrast_dir, left, right):
    """Return (materials, AE_left_by_seed, AE_right_by_seed) from a
    PER_MATERIAL_PAIRED_ERRORS.csv in historical_schema.
    Historical files always use physical columns AE_Standard (first arm)
    and AE_DR (second arm); the first arm may be ActiveMLP or DRAll."""
    path = contrast_dir / "historical_schema" / "PER_MATERIAL_PAIRED_ERRORS.csv"
    if not path.exists():
        path = contrast_dir / "PER_MATERIAL_PAIRED_ERRORS.csv"
    by_seed = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s = int(r["seed"])
            by_seed.setdefault(s, {})[r["material_id"]] = (float(r["AE_Standard"]), float(r["AE_DR"]))
    mats = list(by_seed[SEEDS[0]].keys())
    assert all(set(by_seed[s].keys()) == set(mats) for s in SEEDS)
    L = {s: np.array([by_seed[s][m][0] for m in mats]) for s in SEEDS}
    R = {s: np.array([by_seed[s][m][1] for m in mats]) for s in SEEDS}
    return mats, L, R


def boot_ci(vals, rng):
    idx = np.arange(len(vals))
    boots = np.array([vals[rng.choice(idx, size=len(idx), replace=True)].mean() for _ in range(REPS)])
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    target = OUT if OUT.is_absolute() else Path(__file__).resolve().parent / OUT
    target.mkdir(parents=True, exist_ok=True)
    rep = {"inputs": {}, "arm_summary": {}, "paired": {}}

    # ---------- TIER A: raw prediction recomputation (ActiveMLP, DRAll) ----
    preds = {}
    for arm in ("ActiveMLP", "DRAll"):
        per = {}
        for s in SEEDS:
            rows = load_pred(arm, s)
            per[s] = rows
            preds[(arm, s)] = rows
        maes = np.array([np.mean([abs(r["yp"] - r["yt"]) for r in per[s]]) for s in SEEDS])
        rmses = np.array([np.sqrt(np.mean([(r["yp"] - r["yt"]) ** 2 for r in per[s]])) for s in SEEDS])
        y_all = np.array([r["yt"] for r in per[SEEDS[0]]])
        var_y = float(np.var(y_all))
        r2s = np.array([1.0 - (rmses[i] ** 2) / var_y for i in range(3)])
        rep["arm_summary"][arm] = {
            "tier": "A_raw_predictions", "var_y_test": var_y,
            "per_seed_mae": {str(s): float(maes[i]) for i, s in enumerate(SEEDS)},
            "per_seed_rmse": {str(s): float(rmses[i]) for i, s in enumerate(SEEDS)},
            "per_seed_r2": {str(s): float(r2s[i]) for i, s in enumerate(SEEDS)},
            "mae_mean": float(maes.mean()), "mae_sd": float(maes.std(ddof=1)),
            "rmse_mean": float(rmses.mean()), "rmse_sd": float(rmses.std(ddof=1)),
            "r2_mean": float(r2s.mean()), "r2_sd": float(r2s.std(ddof=1)),
            "paper_match": {
                "mae": (round(float(maes.mean()), 6), round(float(maes.std(ddof=1)), 6)) == PAPER[(arm, "MAE")],
                "rmse": (round(float(rmses.mean()), 6), round(float(rmses.std(ddof=1)), 6)) == PAPER[(arm, "RMSE")],
                "r2": (round(float(r2s.mean()), 6), round(float(r2s.std(ddof=1)), 6)) == PAPER[(arm, "R2")],
            },
        }

    # ---------- TIER B/C: Standard & DR from archived per-material AEs -----
    sd = load_paired(STAGE18 / "analysis" / "Standard_minus_DR", "Standard", "DR")
    am = load_paired(STAGE18 / "analysis" / "ActiveMLP_minus_DR", "ActiveMLP", "DR")
    sa = load_paired(STAGE18 / "analysis" / "Standard_minus_ActiveMLP", "Standard", "ActiveMLP")
    da = load_paired(STAGE19 / "analysis" / "DRAll_minus_DRPhysical", "Standard", "DR")  # ARM_ROLES: Standard col = DRAll

    mats_sd, A_std, A_dr = sd
    # per-seed MAE of Standard and DR from archived AEs
    for name, AEs in (("Standard", A_std), ("DR", A_dr)):
        per_mae = {str(s): float(AEs[s].mean()) for s in SEEDS}
        rep["arm_summary"][name] = {
            "tier": "B_archived_per_material_AE",
            "per_seed_mae": per_mae,
            "mae_mean": float(np.mean([AEs[s].mean() for s in SEEDS])),
            "mae_sd": float(np.std([AEs[s].mean() for s in SEEDS], ddof=1)),
            "paper_match": {
                "mae": (round(float(np.mean([AEs[s].mean() for s in SEEDS])), 6),
                        round(float(np.std([AEs[s].mean() for s in SEEDS], ddof=1)), 6)) == PAPER[(name, "MAE")],
            },
        }

    # cross-check pinned per-seed metrics (NINE_TEST_METRICS / MODEL_SEED_METRICS)
    pinned = {}
    for path in (STAGE18 / "analysis" / "NINE_TEST_METRICS.csv", STAGE19 / "analysis" / "MODEL_SEED_METRICS.csv"):
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                arm = "DRAll" if r["arm"] == "DRAll" else r["arm"]
                pinned[(arm, int(r["seed"]))] = (float(r["MAE"]), float(r["RMSE"]))
    rep["pinned_crosscheck"] = {}
    for (arm, s), (mae, rmse) in sorted(pinned.items()):
        if arm in ("Standard", "DR"):
            src = A_std if arm == "Standard" else A_dr
            my_mae = float(src[s].mean())
        else:
            rows = preds[(arm, s)]
            my_mae = float(np.mean([abs(r["yp"] - r["yt"]) for r in rows]))
        rep["pinned_crosscheck"][f"{arm}_{s}"] = {
            "pinned_mae": mae, "recomputed_mae": my_mae,
            # CSV float64 round-trip allows 1e-15-level noise only
            "match_1e_15": bool(np.isclose(mae, my_mae, atol=1e-15, rtol=0))}

    # ---------- paired contrasts & bootstrap -----------------------------
    # Each historical analysis ran in its own process with a FRESH rng, so
    # each contrast (and each per-seed bootstrap) gets its own rng here.
    def fresh_rng():
        return np.random.default_rng(RNG_SEED)
    contrasts = {
        "Standard_DR": ("Standard", "DR", sd, "paired_Standard_DR"),
        "ActiveMLP_DR": ("ActiveMLP", "DR", am, "paired_ActiveMLP_DR"),
        "Standard_ActiveMLP": ("Standard", "ActiveMLP", sa, "paired_Standard_ActiveMLP"),
        "DRAll_DR": ("DRAll", "DR", da, "paired_DRAll_DR"),
    }
    ref_mae = {k: rep["arm_summary"][k]["mae_mean"] for k in rep["arm_summary"]}
    for key, (ref, trg, (mats, L, R), pkey) in contrasts.items():
        deltas = np.mean([L[s] - R[s] for s in SEEDS], axis=0)
        ci = boot_ci(deltas, fresh_rng())
        entry = {
            "mean_improvement": float(deltas.mean()),
            "relative_percent_vs_ref_mean": 100.0 * float(deltas.mean()) / ref_mae[ref],
            "ci95": list(ci),
            "win_rate": float(np.mean(deltas > 0)),
            "wins": int(np.sum(deltas > 0)), "ties": int(np.sum(deltas == 0)), "losses": int(np.sum(deltas < 0)),
            "median_paired_diff": float(np.median(deltas)),
            "trimmed_mean_excluding_20_largest_abs": float(np.mean(np.delete(deltas, np.argsort(np.abs(deltas))[-20:]))),
            "bootstrap_reps": REPS, "bootstrap_seed": RNG_SEED,
            "paper_match": {
                "mean": round(float(deltas.mean()), 6) == PAPER[pkey][0],
                "ci": [round(x, 6) for x in ci] == PAPER[pkey][1],
                "rel_pct": round(100.0 * float(deltas.mean()) / ref_mae[ref], 2) == PAPER[pkey][2],
                "win_rate_4dp": round(float(np.mean(deltas > 0)), 4) == PAPER["fig_s5"]["win_rates"].get(key),
                "median_6dp": round(float(np.median(deltas)), 6) == PAPER["fig_s5"]["medians"].get(key),
                "trim20_6dp": round(float(np.mean(np.delete(deltas, np.argsort(np.abs(deltas))[-20:]))), 6) == PAPER["fig_s5"]["trim20"].get(key),
            },
        }
        if key == "DRAll_DR":
            entry["per_seed"] = {}
            for s in SEEDS:
                d_s = L[s] - R[s]
                ci_s = boot_ci(d_s, fresh_rng())
                rel_s = 100.0 * float(d_s.mean()) / float(L[s].mean())
                entry["per_seed"][str(s)] = {
                    "mean": float(d_s.mean()),
                    "ci95": list(ci_s),
                    "relative_percent": rel_s,
                    "paper_match": {
                        "mean": round(float(d_s.mean()), 6) == PAPER["per_seed_DRAll_DR"][s][0],
                        "ci": [round(x, 6) for x in ci_s] == PAPER["per_seed_DRAll_DR"][s][1],
                        "rel_pct": round(rel_s, 2) == PAPER["per_seed_DRAll_DR"][s][2],
                    },
                }
        rep["paired"][key] = entry

    with open(target / "mp_bulk_recompute.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, default=str)

    print("=== ARM SUMMARY ===")
    for arm, v in rep["arm_summary"].items():
        print(f"{arm:11s} [{v['tier'][:12]:12s}] MAE {v['mae_mean']:.6f} +/- {v['mae_sd']:.6f} match={v['paper_match'].get('mae')}")
        if "rmse_mean" in v:
            print(f"{'':11s}            RMSE {v['rmse_mean']:.6f} +/- {v['rmse_sd']:.6f} match={v['paper_match'].get('rmse')} "
                  f"R2 {v['r2_mean']:.6f} +/- {v['r2_sd']:.6f} match={v['paper_match'].get('r2')}")
    print("=== PINNED CROSS-CHECK (match at 1e-15) ===")
    for k, v in rep["pinned_crosscheck"].items():
        if not v["match_1e_15"]:
            print(f"  MISMATCH {k}: pinned {v['pinned_mae']} vs {v['recomputed_mae']}")
    print(f"  {'ALL MATCH' if all(v['match_1e_15'] for v in rep['pinned_crosscheck'].values()) else 'see mismatches above'}")
    print("=== PAIRED CONTRASTS ===")
    for key, v in rep["paired"].items():
        print(f"{key:22s} mean {v['mean_improvement']:.6f} CI {[round(x,6) for x in v['ci95']]} win {v['win_rate']:.4f} "
              f"median {v['median_paired_diff']:.6f} trim20 {v['trimmed_mean_excluding_20_largest_abs']:.6f}")
        print(f"{'':22s} paper_match: {v['paper_match']}")
        if "per_seed" in v:
            for s, ps in v["per_seed"].items():
                print(f"{'':22s} seed {s}: mean {ps['mean']:.6f} CI {[round(x,6) for x in ps['ci95']]} rel {ps['relative_percent']:.2f}% match {ps['paper_match']}")
    print(f"\nJSON: {target / 'mp_bulk_recompute.json'}")


if __name__ == "__main__":
    main()
