"""Funzioni comuni per le stime di costo di misura su QPU (fig_qpu.py, iqm_*.py).

- setup(N, K): dimensioni del circuito PCE (m, n qubit, L layer), simulatore
  esatto, tensore dei segni, numero di rotazioni a due qubit;
- correlators(N, K, params): i 2*bit(N) correlatori <Pi_i> esatti alla soluzione;
- shots_needed(z, target): shot per base perche' tutti i segni escano giusti
  con probabilita' >= target (approssimazione gaussiana, correlatori indipendenti).
"""
import math
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "FAO_DoTS", "PCE"))
from src.auxiliar import num_qubits                      # noqa: E402
from src.circuit_builder import Circuit                  # noqa: E402
from src.fast_sim import PauliRotationSim                # noqa: E402
from src.tensor_exp_value import (build_probability_tensor, build_sign_tensor,   # noqa: E402
                                  run_with_probabilities, select_nodes_from_aux)


def phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def p_all_signs(z, shots):
    """Probabilita' che tutti i segni stimati con `shots` shot per base siano giusti."""
    p = 1.0
    for v in z:
        sigma = math.sqrt(max(1e-12, 1.0 - v * v) / shots)
        p *= phi(abs(v) / sigma)
    return p


def p_each_sign(z, shots):
    """Probabilita' per ciascun correlatore che il segno stimato sia giusto."""
    return np.array([phi(abs(v) / math.sqrt(max(1e-12, 1.0 - v * v) / shots)) for v in z])


def shots_needed(z, target=0.90):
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


def build_circuit(N, K):
    """Il circuito Qiskit parametrico dell'ansatz PCE per N (bit) e K."""
    m = 2 * N.bit_length()
    q = num_qubits(m, K)
    L = int(np.ceil(1.5 * (q ** (np.floor(K / 2)))))
    cb = Circuit(size=q, p=L, entanglement="Taylor_efficient", rotation="Taylor_efficient",
                 connectivity="brickwork_single_rotating", mode="custom")
    cb.compile_circuit()
    return m, q, L, cb.get_circuit()


def setup(N, K):
    key = (N.bit_length(), K)
    if key not in _setup:
        m, q, L, qc = build_circuit(N, K)
        ops = qc.count_ops()
        n2 = sum(ops.get(g, 0) for g in ("rxx", "ryy", "rzz"))
        _setup[key] = (m, q, L, PauliRotationSim(qc), build_sign_tensor(3, q, K), n2)
    return _setup[key]


def correlators(N, K, params):
    m, q, _, sim, d_t, _ = setup(N, K)
    p_t = build_probability_tensor(sim.probabilities(np.array(params)), 1, q)
    aux = run_with_probabilities(d_t, p_t)["reshaped_result"]
    return np.array(list(select_nodes_from_aux(aux, m, m // 3).values()))
