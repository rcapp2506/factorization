"""Replay su hardware IQM dei circuiti finali di PCE/DoTS (k=3).

Per ogni coppia (N, seed) prende i parametri finali del run riuscito della
campagna curato_k3_it3000, costruisce i tre circuiti di misura (basi X, Y, Z,
stessa convenzione del codice originale: H, S^dag H, nessuna), li esegue e
ricostruisce i 2*bit(N) correlatori, i segni, i bit, (a, b) e i fattori.
Confronta con i correlatori esatti.

Backend:
  --backend aer     simulatore locale (shot finiti, senza rumore): verifica della pipeline
  --backend garnet  IQM Resonance; SENZA --submit si limita a trascrivere i circuiti,
                    scegliere la catena di qubit e stampare il costo stimato (nessun job);
                    con --submit sottomette e consuma crediti.

Uso (radice del repo, env iqm):
  conda run -n iqm python magellano_results/_scripts/iqm_replay.py --runs 35:9 899:19 --shots 20000 --backend aer
  conda run -n iqm python magellano_results/_scripts/iqm_replay.py --runs 35:9 --shots 20000 --backend garnet [--submit]
I risultati vanno in hardware_results/iqm/<timestamp>_<backend>.json.
"""
import argparse
import datetime as dt
import glob
import json
import math
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qpu_common import REPO, build_circuit, correlators, setup, p_each_sign  # noqa: E402
from src.tensor_exp_value import (build_probability_tensor, build_sign_tensor,   # noqa: E402
                                  run_with_probabilities, select_nodes_from_aux)

from qiskit import ClassicalRegister, transpile  # noqa: E402

K, TAG = 3, "curato_k3_it3000"


def load_params(N, seed):
    fn = glob.glob(os.path.join(REPO, "magellano_results", TAG, f"N{N}", f"seed_{seed}", "**", "*.json"), recursive=True)
    assert fn, f"nessun record per N={N} seed={seed}"
    r = json.load(open(fn[0]))["resultados"][-1]
    assert r["p_int"] * r["q_int"] == N and 1 < r["p_int"] < N, "il run non e' riuscito"
    return np.array(r["params"]), r


def measurement_circuits(N, params):
    """[qc_x, qc_y, qc_z] con misure, parametri assegnati."""
    m, q, L, qc = build_circuit(N, K)
    qc = qc.assign_parameters(params) if qc.parameters else qc
    out = []
    for basis in "xyz":
        c = qc.copy()
        if basis == "x":
            for i in range(q):
                c.h(i)
        elif basis == "y":
            for i in range(q):
                c.sdg(i)
                c.h(i)
        c.add_register(ClassicalRegister(q))
        c.measure(range(q), range(q))
        out.append(c)
    return m, q, out


def counts_to_probs(counts, q, shots):
    """Stessa convenzione di build_probability_tensor: indice = int(bitstring Qiskit, 2)."""
    p = np.zeros(2 ** q)
    for bits, c in counts.items():
        p[int(bits.replace(" ", ""), 2)] += c
    return p / shots


def decode(N, z):
    m = 2 * N.bit_length()
    ell = N.bit_length()
    x = [(1 + (1 if v > 0 else -1)) // 2 for v in z]
    a = sum(x[i] << i for i in range(ell))
    b = sum(x[ell + i] << i for i in range(ell))
    p = math.gcd(a - b, N) if a != b else 0
    return a, b, p, (N // p if p else 0)


def correlators_from_probs(N, q, probs_xyz):
    m = 2 * N.bit_length()
    p_t = build_probability_tensor(probs_xyz, 1, q)
    aux = run_with_probabilities(build_sign_tensor(3, q, K), p_t)["reshaped_result"]
    return np.array(list(select_nodes_from_aux(aux, m, m // 3).values()))


def best_chain(backend, q, metrics, pairs):
    """Disposizione di q qubit fisici (un cammino semplice del reticolo) che massimizza
    la fedelta' stimata del circuito. L'ansatz accoppia i qubit ad anello (coppia (q-1, 0)
    inclusa): un anello di 4 o 6 qubit esiste sul reticolo quadrato di Garnet, uno di 5 no
    (reticolo bipartito) e la coppia (4, 0) richiede uno SWAP (3 CZ) per ogni rotazione.
    Costo: 2 CZ per rotazione su coppia adiacente, 2 + 3 (d - 1) CZ a distanza d; ogni CZ
    pesa la fedelta' IRB dell'arco (mediana per gli archi non misurati), piu' il readout.
    metrics: {('QB1','QB2'): f_cz, 'QB1': f_readout}; pairs: coppie logiche (i, j) del circuito."""
    import networkx as nx
    G = nx.Graph()
    G.add_edges_from(map(tuple, backend.coupling_map.get_edges()))
    names = {i: f"QB{i + 1}" for i in range(backend.num_qubits)}
    cz = {k: v for k, v in metrics.items() if isinstance(k, tuple)}
    f_med = sorted(cz.values())[len(cz) // 2] if cz else 0.99
    dist = dict(nx.all_pairs_shortest_path_length(G))

    def f_edge(a, b):
        return cz.get((names[a], names[b]), cz.get((names[b], names[a]), f_med))

    def score(path):
        s, n_cz = 0.0, 0
        for i, j in pairs:
            a, b = path[i], path[j]
            d = dist[a].get(b)
            if d is None:            # componenti sconnesse (sottoinsieme di qubit liberi)
                return -1e9, 0
            if d == 1:
                s += 2 * math.log(f_edge(a, b)); n_cz += 2
            else:
                route = nx.shortest_path(G, a, b)
                f_route = min(f_edge(x, y) for x, y in zip(route, route[1:]))
                s += (2 + 3 * (d - 1)) * math.log(f_route); n_cz += 2 + 3 * (d - 1)
        for a in path:
            s += math.log(max(metrics.get(names[a], 0.98), 1e-6))
        return s, n_cz

    best, best_s, best_cz = None, -1e9, None
    def dfs(path):
        nonlocal best, best_s, best_cz
        if len(path) == q:
            s, n_cz = score(path)
            if s > best_s:
                best, best_s, best_cz = list(path), s, n_cz
            return
        for nxt in G[path[-1]]:
            if nxt not in path:
                path.append(nxt); dfs(path); path.pop()
    for start in G.nodes:
        dfs([start])
    return best, math.exp(best_s), best_cz


def disjoint_layouts(backend, q, metrics, pairs, k):
    """k disposizioni disgiunte (greedy: la migliore sui qubit ancora liberi) con fedelta' e CZ stimati."""
    free, out = set(range(backend.num_qubits)), []
    for _ in range(k):
        edges = [e for e in backend.coupling_map.get_edges() if e[0] in free and e[1] in free]

        class _Sub:
            num_qubits = backend.num_qubits

            class coupling_map:  # noqa: N801
                @staticmethod
                def get_edges():
                    return edges
        chain, f, ncz = best_chain(_Sub, q, metrics, pairs)
        if chain is None:
            break
        out.append((chain, f, ncz))
        free -= set(chain)
    return out


def compose_parallel(tcs, q):
    """Compone circuiti trascritti (tutti sui qubit fisici del backend, su qubit disgiunti) in uno solo;
    ritorna il circuito e, per ciascuna copia, gli indici dei suoi bit classici."""
    from qiskit import QuantumCircuit
    base = QuantumCircuit(tcs[0].num_qubits)
    clbit_idx = []
    for i, t in enumerate(tcs):
        creg = ClassicalRegister(q, f"c{i}")
        base.add_register(creg)
        base.compose(t, qubits=range(t.num_qubits), clbits=list(creg), inplace=True)
        clbit_idx.append([base.find_bit(b).index for b in creg])
    return base, clbit_idx


def garnet_metrics(backend):
    """Estrae fedelta' CZ per coppia e readout per qubit dal set di metriche corrente."""
    out, info = {}, {}
    try:
        dqa = backend.client.get_dynamic_quantum_architecture()
        qm = backend.client.get_quality_metric_set(dqa.calibration_set_id).model_dump(mode="json")
        info["calibration_set_id"] = str(dqa.calibration_set_id)
        info["metrics_created"] = str(qm.get("created_timestamp"))
        # campi osservati il 29/12/2026 su Garnet:
        #   metrics.irb.cz.slepian_crf.QB10__QB11.fidelity:par=d2   (fedelta' CZ, IRB)
        #   metrics.ssro.measure.constant.QB2.assignment_error      (errore di readout)
        #   metrics.model.QB1.t1_time, .t2_echo_time, ...
        for o in qm.get("observations", []):
            field, val = o.get("dut_field", ""), o.get("value")
            if not isinstance(val, (int, float)) or o.get("invalid"):
                continue
            parts = field.split(".")
            if ".irb.cz." in field and parts[-1].startswith("fidelity"):
                loc = next(p for p in parts if "__" in p)
                a, b = loc.split("__")
                out[(a, b)] = float(val)
            elif ".ssro." in field and parts[-1] == "assignment_error":
                out[parts[-2]] = 1.0 - float(val)
            elif parts[-1] in ("t1_time", "t2_echo_time"):
                out.setdefault("_coherence", {})[(parts[-2], parts[-1])] = float(val)
    except Exception as e:  # noqa: BLE001
        info["metrics_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="coppie N:seed")
    ap.add_argument("--shots", type=int, nargs="+", default=[20000], help="shot per base: uno per tutti o uno per ogni run")
    ap.add_argument("--backend", choices=["aer", "garnet", "emerald"], default="aer")
    ap.add_argument("--submit", action="store_true", help="sottomette davvero i job (consuma crediti)")
    ap.add_argument("--chain", type=str, default=None, help="qubit fisici, es. 0,1,4,9,14,18 (altrimenti scelta automatica)")
    ap.add_argument("--parallel", action="store_true", help="le tre basi X, Y, Z in parallelo su tre anelli disgiunti (un job per N)")
    ap.add_argument("--simulate", action="store_true", help="esegue su Aer il circuito trascritto per il backend IQM (verifica, nessun job)")
    args = ap.parse_args()

    runs = [(int(a), int(b)) for a, b in (s.split(":") for s in args.runs)]
    out = dict(backend=args.backend, shots_per_basis=args.shots, parallel=args.parallel,
               timestamp=dt.datetime.now(dt.timezone.utc).isoformat(), runs=[])

    if args.backend == "aer":
        from qiskit_aer import AerSimulator
        backend = AerSimulator(seed_simulator=1)
        metrics, info = {}, {}
    else:
        from iqm.qiskit_iqm import IQMProvider, transpile_to_IQM
        backend = IQMProvider(url="https://resonance.iqm.tech", quantum_computer=args.backend).get_backend()
        metrics, info = garnet_metrics(backend)
        out.update(info)
        print("metriche: CZ note per", sum(1 for k in metrics if isinstance(k, tuple)), "coppie; readout per",
              sum(1 for k in metrics if isinstance(k, str)), "qubit;", info)

    total_shots = 0
    pending = []   # fase 1: preparazione e sottomissione di tutti i job; fase 2: raccolta in ordine
    shots_of = dict(zip(runs, args.shots if len(args.shots) == len(runs) else [args.shots[0]] * len(runs)))
    for N, seed in runs:
        shots = shots_of[(N, seed)]
        params, rec = load_params(N, seed)
        z_exact = correlators(N, K, params)
        m, q, circs = measurement_circuits(N, params)
        entry = dict(N=N, seed=seed, p_exact=rec["p_int"], q_exact=rec["q_int"], n_qubits=q, m=m, shots_per_basis=shots,
                     z_exact=z_exact.tolist(), zmin_exact=float(np.min(np.abs(z_exact))),
                     expected_wrong_signs_noiseless=float(m - p_each_sign(z_exact, shots).sum()))
        if args.backend == "aer":
            tc = transpile(circs, backend)
        else:
            pairs = [tuple(circs[2].find_bit(b).index for b in g.qubits) for g in circs[2].data if len(g.qubits) == 2]
            if args.parallel:
                lay = disjoint_layouts(backend, q, metrics, pairs, 3)
                assert len(lay) == 3, f"solo {len(lay)} anelli disgiunti disponibili"
                chains = [c for c, _, _ in lay]
                entry["physical_qubits"] = [[f"QB{i + 1}" for i in c] for c in chains]
                entry["fidelity_estimate"] = [f for _, f, _ in lay]
                cz_est = [n for _, _, n in lay]
            else:
                if args.chain:
                    chain, f_est, cz_est = [int(x) for x in args.chain.split(",")], None, None
                else:
                    chain, f_est, cz_est = best_chain(backend, q, metrics, pairs)
                chains = [chain] * 3
                entry["physical_qubits"] = [f"QB{i + 1}" for i in chain]
                entry["fidelity_estimate"] = f_est
            tc = [transpile_to_IQM(c, backend=backend, initial_layout=ch, optimization_level=3) for c, ch in zip(circs, chains)]
            ops = [dict(t.count_ops()) for t in tc]
            entry["transpiled"] = [dict(cz=o.get("cz", 0), r=o.get("r", 0), depth=t.depth()) for o, t in zip(ops, tc)]
            print(f"N={N} seed={seed}: {q} qubit su {entry['physical_qubits']}; CZ per circuito {[o['cz'] for o in entry['transpiled']]} "
                  f"(stima {cz_est}), profondita' {[o['depth'] for o in entry['transpiled']]}, fedelta' stimata {entry['fidelity_estimate']}")
            if args.parallel:
                tc_par, clbits = compose_parallel(tc, q)
                entry["parallel"] = dict(cz_total=int(tc_par.count_ops().get("cz", 0)), depth=tc_par.depth(), n_qubits_used=3 * q)
                print(f"   circuito parallelo: {entry['parallel']}")
        total_shots += (shots if args.parallel else 3 * shots)
        if args.backend != "aer" and not (args.submit or args.simulate):
            out["runs"].append(entry)
            continue
        t0 = time.time()
        if args.simulate and args.backend != "aer":
            from qiskit_aer import AerSimulator
            sim = AerSimulator(seed_simulator=1)
            circuits = [tc_par] if args.parallel else tc
            job = sim.run(transpile(circuits, sim), shots=shots)
            entry["simulated_transpiled"] = True
        else:
            job = backend.run([tc_par] if args.parallel else tc, shots=shots)
            jid = getattr(job, "job_id", lambda: None)()
            print(f"   job sottomesso: id={jid} ({dt.datetime.now(dt.timezone.utc):%H:%M:%S} UTC)", flush=True)
            os.makedirs(os.path.join(REPO, "hardware_results", "iqm"), exist_ok=True)
            with open(os.path.join(REPO, "hardware_results", "iqm", "submitted_jobs.log"), "a") as fh:
                fh.write(f"{dt.datetime.now(dt.timezone.utc).isoformat()} {args.backend} N={N} seed={seed} shots={shots} parallel={args.parallel} job_id={jid}\n")
        pending.append((entry, job, q, m, shots, z_exact, clbits if args.parallel else None, t0))

    for entry, job, q, m, shots, z_exact, clbits, t0 in pending:
        N, seed = entry["N"], entry["seed"]
        res = job.result()
        entry["job_id"] = getattr(job, "job_id", lambda: None)()
        entry["wall_s"] = time.time() - t0
        if clbits is not None:
            from qiskit.result import marginal_counts
            allc = res.get_counts(0)
            counts = [marginal_counts(allc, indices=idx) for idx in clbits]
        else:
            counts = [res.get_counts(i) for i in range(3)]
        probs = [counts_to_probs(c, q, shots) for c in counts]
        z = correlators_from_probs(N, q, probs)
        a, b, p, qq = decode(N, z)
        ok = (p * qq == N and 1 < p < N)
        entry.update(z_measured=z.tolist(), signs_correct=int(np.sum(np.sign(z) == np.sign(z_exact))),
                     a=a, b=b, p=p, q=qq, success=bool(ok),
                     shrink_factor=float(np.dot(z, z_exact) / np.dot(z_exact, z_exact)),
                     counts=[{k: int(v) for k, v in c.items()} for c in counts])
        print(f"N={N} seed={seed}: segni giusti {entry['signs_correct']}/{m}, |z|min esatto {entry['zmin_exact']:.4f}, "
              f"fattore di contrazione {entry['shrink_factor']:.3f}, decodifica {p} x {qq} -> {'OK' if ok else 'fallita'}", flush=True)
        out["runs"].append(entry)
        if args.submit:   # salvataggio incrementale: un job perso non perde gli altri
            os.makedirs(os.path.join(REPO, "hardware_results", "iqm"), exist_ok=True)
            json.dump(out, open(os.path.join(REPO, "hardware_results", "iqm", "_partial_latest.json"), "w"), indent=1)

    out["total_shots"] = total_shots
    print(f"\nshot totali: {total_shots}")
    os.makedirs(os.path.join(REPO, "hardware_results", "iqm"), exist_ok=True)
    suffix = "" if args.submit or args.backend == "aer" else ("_sim" if args.simulate else "_dryrun")
    fn = os.path.join(REPO, "hardware_results", "iqm", f"{dt.datetime.now():%Y%m%d_%H%M%S}_{args.backend}{'_par' if args.parallel else ''}{suffix}.json")
    json.dump(out, open(fn, "w"), indent=1)
    print("scritto", os.path.relpath(fn, REPO))


if __name__ == "__main__":
    main()
