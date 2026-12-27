"""Quanto costerebbe eseguire PCE/DoTS su una QPU reale? Stima dai run di simulazione.

Uso (dalla radice del repo):
    conda run -n PNLQ python magellano_results/_scripts/qpu_shots_estimate.py [TAG]

Per ogni run RIUSCITO della campagna prende i parametri finali, ricalcola i
correlatori esatti <Pi_i> e stima:
  - quanto sono grandi (il bit e' il SEGNO di <Pi_i>: un correlatore piccolo
    richiede molti shot per avere il segno giusto);
  - gli shot per base S necessari perche' TUTTI gli m segni escano giusti con
    probabilita' >= 90% (approssimazione gaussiana, correlatori indipendenti);
  - lo stesso con rumore: depolarizzazione globale, <Pi> -> f * <Pi>, con f la
    fedelta' del circuito stimata come (1 - e2)^(numero di porte a 2 qubit).
Un'esecuzione "replay" (solo il circuito finale) costa 3 * S shot; una
ottimizzazione intera costa 3 * S shot per OGNI valutazione.
"""
import glob
import json
import math
import os
import re
import statistics as st
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "FAO_DoTS", "PCE"))

from src.auxiliar import num_qubits                      # noqa: E402
from src.circuit_builder import Circuit                  # noqa: E402
from src.fast_sim import PauliRotationSim                # noqa: E402
from src.tensor_exp_value import (build_probability_tensor, build_sign_tensor,   # noqa: E402
                                  run_with_probabilities, select_nodes_from_aux)

TAG = sys.argv[1] if len(sys.argv) > 1 else "cesga_k4_it10000"
K = 4
P_TARGET = 0.90


def phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def p_all_signs(z, shots):
    """Probabilita' che tutti i segni stimati con `shots` shot per base siano giusti."""
    p = 1.0
    for v in z:
        sigma = math.sqrt(max(1e-12, 1.0 - v * v) / shots)
        p *= phi(abs(v) / sigma)
    return p


def shots_needed(z, target=P_TARGET):
    lo, hi = 1, 1
    while p_all_signs(z, hi) < target:
        hi *= 2
        if hi > 1e13:
            return float("inf")
    while lo < hi:
        mid = (lo + hi) // 2
        if p_all_signs(z, mid) >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


_setup = {}


def setup(N):
    if N not in _setup:
        m = 2 * N.bit_length()
        q = num_qubits(m, K)
        L = int(np.ceil(1.5 * (q ** (np.floor(K / 2)))))
        cb = Circuit(size=q, p=L, entanglement="Taylor_efficient", rotation="Taylor_efficient",
                     connectivity="brickwork_single_rotating", mode="custom")
        cb.compile_circuit()
        qc = cb.get_circuit()
        ops = qc.count_ops()
        n2 = sum(ops.get(g, 0) for g in ("rxx", "ryy", "rzz"))
        _setup[N] = (m, q, PauliRotationSim(qc), build_sign_tensor(3, q, K), n2)
    return _setup[N]


def correlators(N, params):
    m, q, sim, d_t, _ = setup(N)
    p_t = build_probability_tensor(sim.probabilities(np.array(params)), 1, q)
    aux = run_with_probabilities(d_t, p_t)["reshaped_result"]
    return np.array(list(select_nodes_from_aux(aux, m, m // 3).values()))


rows = {}
for f in glob.glob(os.path.join(REPO, "magellano_results", TAG, "N*", "seed_*", "**", "*.json"), recursive=True):
    N = int(re.search(r"/N(\d+)/seed_", f)[1])
    for r in json.load(open(f))["resultados"]:
        if not (r["p_int"] * r["q_int"] == N and 1 < r["p_int"] < N):
            continue
        z = correlators(N, r["params"])
        rows.setdefault(N, []).append(dict(z=z, nfev=r["function_evaluations"]))

fmt = lambda x: "inf" if x == float("inf") else (f"{x:.0f}" if x < 1e4 else f"{x:.1e}")
print(f"Campagna {TAG}: run riusciti analizzati = {sum(len(v) for v in rows.values())}\n")
print("A) Correlatori alla soluzione e shot per base (S) per avere tutti i segni giusti al 90%")
print(f"{'bit':>3} {'q':>2} {'m':>3} {'2q':>4} {'run':>3} | {'|z| mediana':>11} {'|z| min (med)':>13} | "
      f"{'S ideale (med)':>14} {'S ideale (max)':>14} | {'nfev mediana':>12}")
summary = {}
for N in sorted(rows):
    m, q, _, _, n2 = setup(N)
    R = rows[N]
    med = st.median(float(np.median(np.abs(r["z"]))) for r in R)
    mn = st.median(float(np.min(np.abs(r["z"]))) for r in R)
    S = [shots_needed(r["z"]) for r in R]
    nfev = st.median(r["nfev"] for r in R)
    summary[N] = dict(q=q, n2=n2, S=S, nfev=nfev, R=R)
    print(f"{N.bit_length():>3} {q:>2} {m:>3} {n2:>4} {len(R):>3} | {med:>11.3f} {mn:>13.4f} | "
          f"{fmt(st.median(S)):>14} {fmt(max(S)):>14} | {fmt(nfev):>12}")

print("\nB) Con rumore: fedelta' f = (1-e2)^G, correlatori ridotti di f; S mediano per base")
HW = [("ioni, porta nativa, e2=1e-3", 1e-3, 1), ("ioni, porta nativa, e2=4e-3", 4e-3, 1),
      ("supercond., porta frazionaria, e2=3e-3", 3e-3, 1), ("supercond., 2 CZ per rotazione, e2=3e-3", 3e-3, 2)]
print(f"{'bit':>3} | " + " | ".join(f"{h[0]:>38}" for h in HW))
for N in sorted(rows):
    s = summary[N]
    cells = []
    for _, e2, per in HW:
        fid = (1 - e2) ** (s["n2"] * per)
        Sm = st.median(shots_needed(fid * r["z"]) for r in s["R"])
        cells.append(f"f={fid:.2f}  S={fmt(Sm):>8}")
    print(f"{N.bit_length():>3} | " + " | ".join(f"{c:>38}" for c in cells))

print("\nC) Shot totali (ideale, senza rumore): replay del solo circuito finale e ottimizzazione intera")
print(f"{'bit':>3} | {'replay 3*S':>11} | {'ottimizzazione 3*S*nfev':>24} | {'giorni QPU a 5000 shot/s':>25}")
for N in sorted(rows):
    s = summary[N]
    Sm = st.median(s["S"])
    tot = 3 * Sm * s["nfev"]
    print(f"{N.bit_length():>3} | {fmt(3*Sm):>11} | {fmt(tot):>24} | {tot/5000/86400:>25.2f}")
print("\nNota: l'ottimizzazione su QPU userebbe S shot a OGNI valutazione, anche lontano dalla soluzione;"
      "\nla stima C usa l'S della soluzione finale ed e' quindi solo un ordine di grandezza.")
