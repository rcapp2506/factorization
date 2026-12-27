"""Stima del costo di una campagna con la variante "parallel" (FAO_DoTS/PCE_parallel).

Uso (dalla radice del repo):
    python magellano_results/_scripts/estimate_parallel_campaign.py [eff8] [eff16] [eff32]

Generazioni per run: distribuzione dei run k=4 del CESGA, prodotti con la
variante parallela (tutte le taglie tranne 24 bit; per 24 bit si usano i nostri
run seriali, che sono l'unico dato disponibile). Ogni run campionato per N
contribuisce con le sue generazioni (+1 per la popolazione iniziale).
Tempo per valutazione su 1 core Magellano (backend numpy), misurato nei nostri
run seriali: 1.8 ms con 6 qubit, 2.5 ms con 7 qubit.
Efficienze parallele: argomenti (default 0.9, 0.85, 0.75 per 8, 16, 32 core).
"""
import glob
import json
import re
import statistics as st
import sys

EFF = dict(zip((8, 16, 32), [float(a) for a in sys.argv[1:4]] or (0.9, 0.85, 0.75)))
MS = {6: 1.8e-3, 7: 2.5e-3}
PLAN = {10: 20, 12: 20, 14: 20, 16: 20, 18: 20, 20: 20, 22: 20, 24: 20, 26: 20,
        30: 50, 32: 50, 34: 20, 36: 20, 39: 20}

ces, ours = {}, {}
for f in glob.glob("FAO_DoTS/Results/Resultados/Factorization/k_4/**/*.json", recursive=True):
    N = int(re.search(r"num_(\d+)", f)[1])
    ces[N] = json.load(open(f))["resultados"]
for f in glob.glob("magellano_results/cesga_k4_it10000/N*/seed_*/**/*.json", recursive=True):
    N = int(re.search(r"/N(\d+)/seed_", f)[1])
    ours.setdefault(N, []).extend(json.load(open(f))["resultados"])

tot_ch = 0.0
longest = {}
print(f"{'bit':>3} {'q':>2} {'run':>4} {'gen medie':>9} {'a budget':>8} | {'ore-core':>9} | "
      f"{'durata max run (ore) con 1 / 8 / 16 / 32 core':>48}")
for N in sorted(ces):
    b = N.bit_length()
    src = ours[N] if b == 24 else ces[N]
    q = src[0]["qubits"]; evals_gen = 10 * src[0]["num_params"]
    gens = [min(r["Number of iterations"], 10000) + 1 for r in src]
    mean_g = st.mean(gens)
    frac_budget = sum(g > 10000 for g in gens) / len(gens)
    runs = PLAN[b]
    core_h = runs * mean_g * evals_gen * MS[q] / 3600
    tot_ch += core_h
    full_h = 10001 * evals_gen * MS[q] / 3600
    longest[b] = full_h
    print(f"{b:>3} {q:>2} {runs:>4} {mean_g:>9.0f} {frac_budget:>7.0%} | {core_h:>9.0f} | "
          f"{full_h:>10.1f} / {full_h/(8*EFF[8]):>6.1f} / {full_h/(16*EFF[16]):>6.1f} / {full_h/(32*EFF[32]):>6.1f}")
print(f"\nTotale campagna ({sum(PLAN.values())} run): {tot_ch:,.0f} ore-core a efficienza 100%;")
for w, e in EFF.items():
    print(f"  con {w:>2} core per run (efficienza {e:.0%}): {tot_ch/e:,.0f} ore-core allocate")
print("\nNota: il CESGA a 24 bit non ha dati della variante parallela; per quella taglia si usano"
      "\ni nostri run seriali, che convergono in modo simile alle taglie vicine.")
