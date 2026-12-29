"""Selezione dei circuiti candidati per il replay su hardware IQM.

Per ogni N richiesto elenca i run riusciti della campagna k=3 (curato_k3_it3000)
ordinati per correlatore minimo |z|_min decrescente (= shot necessari crescenti),
con gli shot per base S per leggere tutti i segni al 90%, e il numero atteso di
segni sbagliati (su m) con S = 10^4 e 2*10^4 shot per base, ideale e con
fedelta' f = (1 - 3.5e-3)^(2*G2) (IQM: 2 CZ per rotazione, errore mediano Emerald).

Uso (radice del repo, env PNLQ):
    python magellano_results/_scripts/iqm_candidates.py [N ...]
"""
import glob, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qpu_common import REPO, setup, correlators, shots_needed, p_each_sign  # noqa: E402

K, TAG = 3, "curato_k3_it3000"
NS = [int(a) for a in sys.argv[1:]] or [35, 899, 2047, 16379, 59989, 881851]
E2, CZ_PER_ROT = 3.5e-3, 2

for N in NS:
    m, q, L, _, _, n2 = setup(N, K)
    f = (1 - E2) ** (n2 * CZ_PER_ROT)
    rows = []
    for fn in sorted(glob.glob(os.path.join(REPO, "magellano_results", TAG, f"N{N}", "seed_*", "**", "*.json"), recursive=True)):
        seed = int(re.search(r"/seed_(\d+)/", fn)[1])
        r = json.load(open(fn))["resultados"][-1]
        if not (r["p_int"] * r["q_int"] == N and 1 < r["p_int"] < N):
            continue
        z = correlators(N, K, r["params"])
        rows.append((seed, float(np.min(np.abs(z))), shots_needed(z),
                     [m - p_each_sign(z, S).sum() for S in (1e4, 2e4)],
                     [m - p_each_sign(f * z, S).sum() for S in (1e4, 2e4)], r["Number of iterations"]))
    rows.sort(key=lambda t: -t[1])
    print(f"\nN={N} ({N.bit_length()} bit): n={q} qubit, L={L} layer, G2={n2} rotazioni a 2 qubit, m={m} segni, f_IQM={f:.3f}; run riusciti {len(rows)}")
    print(f"{'seed':>4} {'gen':>5} {'|z|min':>8} {'S90':>9} | segni sbagliati attesi: ideale 1e4 / 2e4 | IQM 1e4 / 2e4")
    for seed, zmin, S, ideal, noisy, gen in rows[:6]:
        print(f"{seed:>4} {gen:>5} {zmin:>8.4f} {S:>9.3g} | {ideal[0]:>6.2f} {ideal[1]:>6.2f}            | {noisy[0]:>6.2f} {noisy[1]:>6.2f}")
