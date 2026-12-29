"""Nested prefix sweep. Estimate conditional order statistics from independent holdout draws."""
import argparse
from pathlib import Path
import json
import sys

sys.dont_write_bytecode = True
from diagnostics.density_matching import N, TAUS, REF4, ROWS, CROP_SEED, replay, totals, np

KS = (1, 2, 4, 8, 16, 32)


def theory(pilot):
    # If H of L pilot scores are < m, (H)_d/(L)_d estimates F_X(m-1)^d without
    # the plug-in power bias. d=K-1. The individual transforms are not pooled across X.
    L = 128
    h = np.arange(L+1, dtype=float)
    unbiased = np.ones(L+1)
    kernel = []
    for d in range(max(KS)):
        if d:
            unbiased *= np.maximum(h-d+1, 0)/(L-d+1)
        if d+1 in KS:
            kernel.append([1-(h/L)**d, 1-unbiased.copy()])
    lookup = np.asarray(kernel).transpose(2, 0, 1)
    assert (lookup[:, 0] == 0).all() and (lookup[L] == 0).all()
    np.testing.assert_allclose(lookup[:, 1, 0], lookup[:, 1, 1])
    # A controlled Bernoulli example with j0=0, Pr(J=1)=.5.
    np.testing.assert_allclose(lookup[L//2, :, 0], 1-.5**(np.array(KS)-1))
    expected = np.zeros((N, len(KS), 2))
    for i, lower in pilot:
        expected[i] = lookup[lower].sum(axis=0)
    return expected


def sweep(r):
    scores = r["scores"]
    delta = scores[:, :, REF4]
    initial = delta[:, 0]
    proxy = theory(r["pilot"])
    curve, thresholds = [], []
    previous = None
    for column, k in enumerate(KS):
        picks = delta[:, :k].argmax(axis=1)
        best = delta[ROWS, picks]
        gain = best - initial
        assert (gain >= 0).all()
        if previous is not None:
            assert (best >= previous).all()
        applied = r["stats"][ROWS, picks]
        plugin, corrected = proxy[:, column].T
        residual = gain - corrected
        se = float(residual.std(ddof=1)/np.sqrt(N))
        curve.append(dict(k=k, **totals(applied), score_total=int(best.sum()), score_mean=float(best.mean()),
                          score_affine_mismatch=int(np.count_nonzero(best != applied[:, 1])),
                          gain=float(gain.mean()), marginal=float((best-previous).mean()) if k > 1 else 0.,
                          improvement_pct=100*float(np.mean(gain > 0)), plugin=float(plugin.mean()),
                          expected=float(corrected.mean()), error=float(residual.mean()), mc_se=se,
                          mc_z=float(residual.mean()/se) if se else 0.))
        previous = best
    for j, tau in enumerate(TAUS):
        picks = scores[:, :8, j].argmax(axis=1)
        thresholds.append(dict(tau=tau, **totals(r["stats"][ROWS, picks]),
                               score_total=int(scores[ROWS, picks, j].sum()),
                               vs_tiny8_disagreement_pct=100*float(np.mean(picks != r["tiny"]))))
    for key in ("boxes", "ref4", "in4", "gt16", "score_total"):
        assert thresholds[REF4][key] == curve[KS.index(8)][key]
    pred = np.array([x["expected"] for x in curve])
    assert (np.diff(pred) >= 0).all()
    assert (np.diff(np.diff(pred)/np.diff(KS)) <= 1e-12).all()
    err = np.array([x["error"] for x in curve[1:]])
    return dict(k_curve=curve, tau_curve=thresholds, n=N, frozen_seed=CROP_SEED, extension_seed=2026122101,
                pilot_seed=2026122102, pilot_draws=128, max_abs_error=float(np.abs(err).max()),
                rmse_nontrivial=float(np.sqrt(np.mean(err**2))), max_abs_z=max(abs(x["mc_z"]) for x in curve),
                max_relative_error_pct=100*float(np.max(np.abs(err)/pred[1:])),
                k8_fraction_of_k32_gain_pct=100*curve[3]["gain"]/curve[-1]["gain"],
                checks="All frozen C/Tiny8/All8 counts and 2x6471 picks, nested J, K8/tau4, Bernoulli identity")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="K and threshold sweep")
    parser.add_argument("--visdrone-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pool", required=True, type=Path, help="m2_all8_sim_report.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    result = sweep(replay(args.visdrone_root, args.pool, sweep=True))
    with args.output.open("x", encoding="utf8") as out:
        json.dump(result, out, ensure_ascii=False, allow_nan=False, indent=2)
