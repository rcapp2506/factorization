"""Micro-benchmark del costo di UNA valutazione della loss DoTS (modalità Simulation).

Replica il setup di src/exe_fact.py (circuito, transpile, sign tensor) e misura:
  full   : loss_func_estimator completo (quello che conta per i giorni di calcolo)
  bind   : solo assign_parameters
  sv_aer : solo i 3 run Aer (Z, poi X e Y da set_statevector)
  sv_qi  : statevector Z con qiskit.quantum_info.Statevector (alternativa senza Aer)
Uso: python bench_eval.py   (dalla cartella FAO_DoTS/PCE)
"""
import math, sys, time
import numpy as np

sys.path.insert(0, ".")
from qiskit import transpile, QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from src.auxiliar import bits_required, num_qubits
from src.circuit_builder import Circuit
from src.tensor_exp_value import build_sign_tensor
from src.loss_functions import loss_func_estimator

CASES = [(3, 16668371), (3, 2956694171), (4, 3819047), (4, 16668371), (4, 446718216403)]
NEVAL = int(sys.argv[1]) if len(sys.argv) > 1 else 30
rng = np.random.default_rng(0)

print(f"{'k':>2} {'N bit':>5} {'qubit':>5} {'layer':>5} {'param':>5} | "
      f"{'full ms':>8} {'bind ms':>8} {'sv_aer ms':>9} {'sv_qi ms':>8}")
for k, N in CASES:
    nb = bits_required(N); m = 2 * nb
    q = num_qubits(m, k)
    L = int(np.ceil(1.5 * (q ** (np.floor(k / 2)))))
    cb = Circuit(size=q, p=L, entanglement="Taylor_efficient", rotation="Taylor_efficient",
                 connectivity="brickwork_single_rotating", mode="custom")
    cb.compile_circuit(); qc = cb.get_circuit()
    sim = AerSimulator(method="statevector", seed_simulator=33)
    cz = transpile(qc.copy(), sim, optimization_level=0)
    d_t = build_sign_tensor(n_circuits=3, n_qubits=q, k_degree=k)
    P = cz.num_parameters
    xs = [rng.uniform(0, 2 * np.pi, P) for _ in range(NEVAL + 3)]

    def full(x):
        loss_func_estimator(x=x, alpha=0.0, beta=0.0, ansatz=[cz], sim=sim, N_int=N,
                            num_a_bits=nb, num_b_bits=nb, list_size=m // 3, num_qubits=q,
                            d_t=d_t, n_shots=1, experiment_result=[], CUNQA="Simulation")

    def bind(x):
        return cz.assign_parameters({p: v for p, v in zip(cz.parameters, x)})

    def sv_aer(x):
        b = bind(x).remove_final_measurements(inplace=False)
        for c in list(b.cregs):
            b.remove_register(c)
        b.save_statevector()
        s = sim.run(b).result().get_statevector(b)
        for rot in ("x", "y"):
            c2 = QuantumCircuit(q); c2.set_statevector(s)
            for i in range(q):
                if rot == "y":
                    c2.sdg(i)
                c2.h(i)
            c2.save_statevector(); sim.run(c2).result().get_statevector(c2)

    def sv_qi(x):
        b = bind(x).remove_final_measurements(inplace=False)
        Statevector(b)

    res = []
    for fn in (full, bind, sv_aer, sv_qi):
        for x in xs[:3]:
            fn(x)                      # warm-up
        t0 = time.perf_counter()
        for x in xs[3:]:
            fn(x)
        res.append(1e3 * (time.perf_counter() - t0) / NEVAL)
    print(f"{k:>2} {nb:>5} {q:>5} {L:>5} {P:>5} | {res[0]:>8.2f} {res[1]:>8.2f} {res[2]:>9.2f} {res[3]:>8.2f}",
          flush=True)
