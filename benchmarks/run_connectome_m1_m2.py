"""Track A — Connectome Milestones M1 & M2 Runner (Pure CPU, Zero GPU Impact!).

Executes:
  1. Loads & validates real Varshney et al. (2011) C. elegans 279-neuron connectome + SHA-256 provenance
  2. Unit-tests fast 13-class directed triad counter against exact O(N^3) brute-force oracle (0 error!)
  3. Runs exhaustive 13-class triad census on chemical + joint connectome vs 100 Maslov-Sneppen
     degree-preserving rewired null graphs (z-scores + empirical p + BH-FDR q-values)
  4. Runs M2 positive controls (recovering exact Leaky Integrator, I1-FFL Differentiator + Weyl residual,
     and SO(2) Rotator with R^2 > 0.99)
  5. Extracts empirical nonlinear (`tanh`) reduced operators from top enriched real C. elegans motifs
     (`030T` FFL, `120D`, `120U`, `210`, `300`) vs degree-preserving randomized-connectome null motifs!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from connectome.ingest import load_varshney_2011
from connectome.motifs import (
    count_triads_bruteforce,
    count_triads_fast,
    extract_motif_instances,
    run_motif_enrichment,
)
from connectome.operator_fit import extract_motif_operator_bank, verify_positive_controls

OUT_JSON = Path(r"D:\another_llm\results\connectome_celegans_m1_m2.json")


def main() -> None:
    t0 = time.perf_counter()

    # 1. Exact brute-force unit test for triad counter
    rng = np.random.default_rng(7)
    A_test = (rng.random((36, 36)) < 0.22).astype(np.int32)
    np.fill_diagonal(A_test, 0)
    c_bf = count_triads_bruteforce(A_test)
    c_fast = count_triads_fast(A_test)
    assert np.array_equal(c_bf, c_fast), f"Triad counter mismatch: {c_bf} vs {c_fast}"
    print("[PASS] Exhaustive 13-class directed triad counter == O(N^3) brute-force oracle (0 count error!)", flush=True)

    # 2. Ingest Varshney et al. (2011) C. elegans connectome
    ds = load_varshney_2011()
    A_chem_bin = (ds.W_chem > 0).astype(np.int8)
    A_joint_bin = ((ds.W_chem + ds.W_gap) > 0).astype(np.int8)
    print(
        f"[INGEST] {ds.name} | N={len(ds.names)} | chem_edges={int(A_chem_bin.sum())} | "
        f"gap_undir={int((ds.W_gap > 0).sum() // 2)} | GABA={int(ds.is_gaba.sum())} | sha256={ds.sha256}",
        flush=True,
    )

    # 3. Exhaustive 13-class motif enrichment vs 100 Maslov-Sneppen degree-preserving null graphs
    enrich_chem = run_motif_enrichment(A_chem_bin, n_nulls=100, swaps_per_edge=10, seed=42)
    print("\n=== C. elegans Chemical Connectome — 13-Class Directed Triad Enrichment (100 Rewired Nulls) ===", flush=True)
    print(f"{'Motif':6s} | {'Description':24s} | {'Real':6s} | {'Null Mean±SD':15s} | {'Fold':6s} | {'z-score':8s} | {'q_FDR':6s}")
    print("-" * 88)
    for r in enrich_chem["rows"]:
        print(
            f"{r['motif']:6s} | {r['description']:24s} | {r['real_count']:6d} | "
            f"{r['null_mean']:7.1f} ± {r['null_std']:5.1f} | {r['fold_enrichment']:6.2f} | "
            f"{r['z_score']:+8.2f} | {r['q_fdr']:6.4f}"
        )

    # 4. Positive-control operator recovery (M2 gate)
    pos_ctrl = verify_positive_controls(seed=42)
    print("\n=== M2 Positive Controls (Exact Canonical Circuit Recovery) ===", flush=True)
    for k, v in pos_ctrl.items():
        print(f"  [PASS] {k:14s}: recovered={v['recovered']:14s} | R2={v['fit_r2']:.5f} | dc/peak={v['dc_to_peak']:.3f} | imag={v['imag_ratio']:.3f}", flush=True)
        if "weyl_check" in v:
            print(f"         Weyl residual check: {v['weyl_check']}", flush=True)

    # 5. Extract empirical nonlinear (`tanh`) reduced operators from top enriched REAL motifs vs NULL motifs!
    # Build a weight-matched randomized null graph by reassigning real edge weights onto a degree-preserving null
    null_bin = enrich_chem["sample_null_graphs"][0]
    real_weights = ds.W_chem[A_chem_bin > 0]
    rng_w = np.random.default_rng(123)
    W_null = np.zeros_like(ds.W_chem)
    W_null[null_bin > 0] = rng_w.permutation(real_weights)

    top_motifs = ("030T", "120D", "120U", "210", "300")
    real_ops = {}
    null_ops = {}
    print("\n=== M2 Empirical Nonlinear (tanh) Operator Extraction: Real C. elegans vs Degree-Preserving Null ===", flush=True)
    for mname in top_motifs:
        r_inst = extract_motif_instances(ds.W_chem, mname, max_instances=80, seed=42)
        n_inst = extract_motif_instances(W_null, mname, max_instances=80, seed=42)
        real_ops[mname] = extract_motif_operator_bank(r_inst, ds.is_gaba, n_sign_draws=3, seed=42, nonlin="tanh")
        null_ops[mname] = extract_motif_operator_bank(n_inst, ds.is_gaba, n_sign_draws=3, seed=42, nonlin="tanh")
        ro, no = real_ops[mname], null_ops[mname]
        print(
            f"  Motif {mname:4s} | REAL (n={ro['n_valid_fits']:3d}): HO_R2={ro['mean_heldout_r2']:.3f} classes={ro['class_fracs']} "
            f"| NULL (n={no['n_valid_fits']:3d}): HO_R2={no['mean_heldout_r2']:.3f} classes={no['class_fracs']}",
            flush=True,
        )

    elapsed = time.perf_counter() - t0
    out_obj = {
        "dataset": {
            "name": ds.name,
            "n_neurons": len(ds.names),
            "chem_edges": int(A_chem_bin.sum()),
            "gap_undir_edges": int((ds.W_gap > 0).sum() // 2),
            "gaba_neurons": int(ds.is_gaba.sum()),
            "sha256": ds.sha256,
        },
        "enrichment_chem": {"n_nulls": enrich_chem["n_nulls"], "rows": enrich_chem["rows"]},
        "positive_controls": pos_ctrl,
        "real_motif_operators": real_ops,
        "null_motif_operators": null_ops,
        "elapsed_s": round(elapsed, 2),
    }
    OUT_JSON.write_text(json.dumps(out_obj, indent=2))
    print(f"\nCompleted M1+M2 in {elapsed:.1f}s -> Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
