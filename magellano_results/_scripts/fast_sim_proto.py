"""Prototipo: simulatore numpy per l'ansatz DoTS (solo rotazioni di Pauli) al posto di Aer.

Ogni porta del circuito è exp(-i θ/2 P), P stringa di Pauli su 1 o 2 qubit:
    ψ' = cos(θ/2) ψ - i sin(θ/2) Pψ ,   (Pψ)[j] = c[j] ψ[f[j]]
con f permutazione (flip dei bit X/Y) e c fasi, precalcolate una volta per porta.
Basi di misura come in loss_functions.py (Simulation):
    X: H⊗n ψ          Y: H⊗n (S†)⊗n ψ          Z: ψ
Convenzione qiskit little-endian: il qubit q è il bit q dell'indice.

Uso (da FAO_DoTS/PCE):  python fast_sim_proto.py [n_valutazioni]
Verifica contro loss_func_estimator (Aer) e misura i tempi.
"""
import sys, time
import numpy as np

sys.path.insert(0, ".")
from qiskit import transpile
from qiskit_aer import AerSimulator
from src.auxiliar import bits_required, num_qubits, kron_delta, alt_extract_primes, extract_factors
from src.circuit_builder import Circuit
from src.tensor_exp_value import (build_sign_tensor, build_probability_tensor,
                                  run_with_probabilities, select_nodes_from_aux)
from src.loss_functions import loss_func_estimator

PAULI = {"rx": "X", "ry": "Y", "rz": "Z", "rxx": "XX", "ryy": "YY", "rzz": "ZZ"}


class PauliRotationSim:
    def __init__(self, qc):
        n = qc.num_qubits
        self.n, dim = n, 2 ** n
        idx = np.arange(dim)
        pos = {p: i for i, p in enumerate(qc.parameters)}   # stesso ordine del bind in loss_functions
        self.gates = []
        for inst in qc.data:
            name = inst.operation.name
            if name not in PAULI:
                raise ValueError(f"porta non supportata: {name}")
            qs = [qc.find_bit(q).index for q in inst.qubits]
            f = idx.copy(); ph = np.ones(dim, dtype=complex)
            for pl, q in zip(PAULI[name], qs):
                b = (idx >> q) & 1
                if pl in "XY":
                    f = f ^ (1 << q)
                if pl == "Z":
                    ph = ph * np.where(b == 0, 1, -1)
                if pl == "Y":                       # Y|0> = i|1>, Y|1> = -i|0>
                    ph = ph * np.where(b == 0, 1j, -1j)
            # (Pψ)[j] = ph[f[j]] ψ[f[j]]  (f è un'involuzione)
            self.gates.append((pos[inst.operation.params[0]], f, ph[f]))
        H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        Hn = np.array([[1.0]])
        for _ in range(n):
            Hn = np.kron(Hn, H)
        self.Hn = Hn.astype(complex)
        pop = np.array([bin(i).count("1") for i in idx])
        self.sdg = (-1j) ** pop                    # (S†)⊗n diagonale

    def probabilities(self, x):
        psi = np.zeros(2 ** self.n, dtype=complex); psi[0] = 1.0
        for k, f, c in self.gates:
            h = 0.5 * x[k]
            psi = np.cos(h) * psi - 1j * np.sin(h) * (c * psi[f])
        px = np.abs(self.Hn @ psi) ** 2
        py = np.abs(self.Hn @ (self.sdg * psi)) ** 2
        pz = np.abs(psi) ** 2
        return [px, py, pz]


class FusedPauliSim(PauliRotationSim):
    """Come PauliRotationSim, ma uno strato di rotazioni dello stesso tipo è
    W† exp(-i/2 Σ_g θ_g z_g) W, con W cambio di base locale precalcolato.
    Si lavora nel riferimento ruotato: per strato un matvec (W_{l+1} W_l†) e una
    moltiplicazione diagonale."""

    def __init__(self, qc):
        super().__init__(qc)
        n, dim = self.n, 2 ** self.n
        idx = np.arange(dim)
        I2 = np.eye(2, dtype=complex)
        H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
        Sdg = np.diag([1, -1j])
        V = {"Z": I2, "X": H, "Y": H @ Sdg}        # V P V† = Z
        for pl, Vm in V.items():                    # controllo della diagonalizzazione
            P = {"X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]),
                 "Z": np.diag([1, -1])}[pl]
            assert np.allclose(Vm @ P @ Vm.conj().T, np.diag([1, -1]))
        layers = []                                 # (tipo, [(param_idx, qubits)])
        for inst in qc.data:
            t = PAULI[inst.operation.name]
            qs = tuple(qc.find_bit(q).index for q in inst.qubits)
            k = list(qc.parameters).index(inst.operation.params[0])
            if layers and layers[-1][0] == t and not (set(qs) & {q for _, g in layers[-1][1] for q in g}):
                layers[-1][1].append((k, qs))
            else:
                layers.append((t, [(k, qs)]))
        self.layers = []
        W_prev = np.eye(dim, dtype=complex)
        for t, gs in layers:
            per_q = [I2] * n
            for _, qs in gs:
                for pl, q in zip(t, qs):
                    per_q[q] = V[pl]
            W = np.array([[1.0 + 0j]])
            for q in reversed(range(n)):            # little-endian: qubit 0 è il fattore più a destra
                W = np.kron(W, per_q[q])
            Zm = np.stack([np.prod([1 - 2 * ((idx >> q) & 1) for q in qs], axis=0) for _, qs in gs], axis=1)
            self.layers.append((W @ W_prev.conj().T, np.array([k for k, _ in gs]), Zm.astype(float)))
            W_prev = W
        self.W_last_dag = W_prev.conj().T

    def probabilities(self, x):
        phi = np.zeros(2 ** self.n, dtype=complex); phi[0] = 1.0
        for M, ks, Zm in self.layers:
            phi = np.exp(-0.5j * (Zm @ x[ks])) * (M @ phi)
        psi = self.W_last_dag @ phi
        return [np.abs(self.Hn @ psi) ** 2, np.abs(self.Hn @ (self.sdg * psi)) ** 2, np.abs(psi) ** 2]


class FastPauliSim(PauliRotationSim):
    """Versione ottimizzata porta per porta:
    - cos/sin calcolati una volta per valutazione (vettoriali);
    - porte diagonali (Z, ZZ) senza permutazione;
    - porte diagonali CONSECUTIVE fuse in un'unica fase exp(-i/2 Σ θ z) (commutano sempre)."""

    def __init__(self, qc):
        super().__init__(qc)
        idx = np.arange(2 ** self.n)
        self.ops = []           # ("diag", ks, Zm) | ("perm", k, f, c)
        for inst, (k, f, c) in zip(qc.data, self.gates):
            t = PAULI[inst.operation.name]
            if set(t) == {"Z"}:
                qs = [qc.find_bit(q).index for q in inst.qubits]
                z = np.prod([1 - 2 * ((idx >> q) & 1) for q in qs], axis=0).astype(float)
                if self.ops and self.ops[-1][0] == "diag":
                    self.ops[-1][1].append(k); self.ops[-1][2].append(z)
                else:
                    self.ops.append(["diag", [k], [z]])
            else:
                self.ops.append(["perm", k, f, c])
        for op in self.ops:
            if op[0] == "diag":
                op[1] = np.array(op[1]); op[2] = np.stack(op[2], axis=1)

    def probabilities(self, x):
        h = 0.5 * np.asarray(x, dtype=float)
        cs, sn = np.cos(h), np.sin(h)
        psi = np.zeros(2 ** self.n, dtype=complex); psi[0] = 1.0
        for op in self.ops:
            if op[0] == "diag":
                psi *= np.exp(-1j * (op[2] @ h[op[1]]))
            else:
                _, k, f, c = op
                psi = cs[k] * psi - (1j * sn[k]) * (c * psi[f])
        px = np.abs(self.Hn @ psi) ** 2
        py = np.abs(self.Hn @ (self.sdg * psi)) ** 2
        return [px, py, np.abs(psi) ** 2]


def loss_from_probs(probs, N, nb, list_size, q, d_t):
    """Coda di loss_func_estimator (identica), a partire dalle probabilità X, Y, Z."""
    p_t = build_probability_tensor(probs, 1, q)
    aux = run_with_probabilities(d_t, p_t)["reshaped_result"]
    m = 2 * nb
    values = np.array(list(select_nodes_from_aux(aux, m, list_size, return_concatenated=True).values()))
    _, _, a, b = alt_extract_primes(values, nb, nb)
    D = (a - b) * (a + b)
    p, qq, _, _ = extract_factors(a, b, N)
    r = N ^ (p * qq)
    loss_pq = r.bit_count() ** 2 + N * (kron_delta(N, p) + kron_delta(N, qq) + kron_delta(1, p) + kron_delta(1, qq))
    loss_ab = (D % N) ** 2 + N * (kron_delta(a, b) + kron_delta(D, 0))
    base = loss_pq + loss_ab
    return base + 100.0 * np.mean(values ** 2) ** 2, base, values


CASES = [(3, 16668371), (3, 2956694171), (4, 3819047), (4, 16668371), (4, 446718216403)]
NEV = int(sys.argv[1]) if len(sys.argv) > 1 else 30
rng = np.random.default_rng(1)
print(f"{'k':>2} {'bit':>3} {'q':>2} {'par':>4} | {'Aer ms':>7} {'numpy ms':>8} {'speedup':>7} | "
      f"{'max|Δloss|/loss':>15} {'base uguali':>11} {'max|Δ<P>|':>10}")
for k, N in CASES:
    nb = bits_required(N); m = 2 * nb; q = num_qubits(m, k)
    L = int(np.ceil(1.5 * (q ** (np.floor(k / 2)))))
    cb = Circuit(size=q, p=L, entanglement="Taylor_efficient", rotation="Taylor_efficient",
                 connectivity="brickwork_single_rotating", mode="custom")
    cb.compile_circuit()
    sim = AerSimulator(method="statevector", seed_simulator=33)
    cz = transpile(cb.get_circuit().copy(), sim, optimization_level=0)
    d_t = build_sign_tensor(n_circuits=3, n_qubits=q, k_degree=k)
    fast = PauliRotationSim(cz)
    xs = [rng.uniform(0, 2 * np.pi, cz.num_parameters) for _ in range(NEV)]

    exp = []
    t0 = time.perf_counter()
    for x in xs:
        er = []
        tot, base = loss_func_estimator(x=x, alpha=0.0, beta=0.0, ansatz=[cz], sim=sim, N_int=N,
                                        num_a_bits=nb, num_b_bits=nb, list_size=m // 3, num_qubits=q,
                                        d_t=d_t, n_shots=1, experiment_result=er, CUNQA="Simulation")
        exp.append((tot, base, np.array(list(er[0]["exp_map"].values()))))
    t_aer = (time.perf_counter() - t0) / NEV * 1e3

    got = []
    t0 = time.perf_counter()
    for x in xs:
        got.append(loss_from_probs(fast.probabilities(x), N, nb, m // 3, q, d_t))
    t_np = (time.perf_counter() - t0) / NEV * 1e3

    dl = max(abs(a[0] - b[0]) / max(1.0, abs(a[0])) for a, b in zip(exp, got))
    same_base = all(a[1] == b[1] for a, b in zip(exp, got))
    dv = max(np.max(np.abs(a[2] - b[2])) for a, b in zip(exp, got))
    print(f"{k:>2} {nb:>3} {q:>2} {cz.num_parameters:>4} | {t_aer:>7.2f} {t_np:>8.3f} {t_aer/t_np:>6.1f}x | "
          f"{dl:>15.2e} {str(same_base):>11} {dv:>10.2e}", flush=True)
