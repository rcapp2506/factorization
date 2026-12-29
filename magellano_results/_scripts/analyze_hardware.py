"""Analisi dei job hardware (hardware_results/iqm/*.json): segni per base, contrazione,
confronto grezzo/mitigato, righe per la Tab. hardware del paper.

Uso:  python magellano_results/_scripts/analyze_hardware.py hardware_results/iqm/<file>.json [...]
"""
import json
import sys

import numpy as np


def contraction(zm, ze):
    return float(np.dot(zm, ze) / np.dot(ze, ze))


def report(fn):
    d = json.load(open(fn))
    print(f"\n=== {fn}: backend {d['backend']}, parallel {d.get('parallel')}, calib {d.get('calibration_set_id', '?')} ===")
    for r in d["runs"]:
        if "z_measured" not in r:
            continue
        m, k = r["m"], r["m"] // 3
        ze, zm = np.array(r["z_exact"]), np.array(r["z_measured"])
        basis = ["X"] * k + ["Y"] * k + ["Z"] * (m - 2 * k)
        shots = r.get("shots_per_basis", d["shots_per_basis"] if isinstance(d["shots_per_basis"], int) else None)
        sigma = 1 / np.sqrt(shots) if shots else float("nan")
        print(f"\nN={r['N']} seed={r['seed']} n={r['n_qubits']} shots={shots} twirl={r.get('twirl_copies', 0)} readout_cal={r.get('readout_cal', False)}"
              f" | segni {r['signs_correct']}/{m}" + (f" (grezzi {r['signs_correct_raw']}/{m})" if "signs_correct_raw" in r else "")
              + f" | contrazione {contraction(zm, ze):.3f}" + (f" (grezza {contraction(np.array(r['z_measured_raw']), ze):.3f})" if "z_measured_raw" in r else "")
              + f" | {r['p']} x {r['q']} -> {'OK' if r['success'] else 'fallita'}")
        per_basis = []
        for b in "XYZ":
            idx = [i for i in range(m) if basis[i] == b]
            c = contraction(zm[idx], ze[idx])
            wrong = [i for i in idx if np.sign(ze[i]) != np.sign(zm[i])]
            per_basis.append(c)
            print(f"  {b}: contrazione {c:.2f}, sbagliati {wrong}")
        for i in [i for i in range(m) if np.sign(ze[i]) != np.sign(zm[i])]:
            extra = f", grezzo {r['z_measured_raw'][i]:+.4f}" if "z_measured_raw" in r else ""
            print(f"    #{i} ({basis[i]}): esatto {ze[i]:+.4f}, misurato {zm[i]:+.4f}{extra}  [{abs(ze[i]-zm[i])/sigma:.0f} sigma]")
        if "readout_assignment_error" in r:
            e = np.array(r["readout_assignment_error"])
            print(f"  readout: P(1|0) medio {e[:,0].mean():.3f} (max {e[:,0].max():.3f}), P(0|1) medio {e[:,1].mean():.3f} (max {e[:,1].max():.3f})")
        wrong_mag = [abs(ze[i]) for i in range(m) if np.sign(ze[i]) != np.sign(zm[i])]
        flipped = "---" if not wrong_mag else f"{min(wrong_mag):.2f}--{max(wrong_mag):.2f}"
        fact = f"${r['p']}\\times{r['q']}$" if r["success"] else "trivial"
        cz = "/".join(str(t["cz"]) for t in r.get("transpiled", []))
        fest = min(r["fidelity_estimate"]) if isinstance(r.get("fidelity_estimate"), list) else r.get("fidelity_estimate")
        print(f"  riga LaTeX: {r['N']} & {r['n_qubits']} & {cz} & {fest:.2f} & {shots} & {contraction(zm, ze):.3f} & "
              f"{per_basis[0]:.2f}/{per_basis[1]:.2f}/{per_basis[2]:.2f} & {r['signs_correct']}/{m} & {flipped} & {fact} \\\\")


for fn in sys.argv[1:]:
    report(fn)
