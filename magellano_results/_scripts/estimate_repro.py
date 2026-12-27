"""Stima dei giorni-core per riprodurre gli esperimenti DoTS del CESGA (FAO_DoTS/Results)."""
import glob, json, re, statistics as st
import sys
COSTS = {
 'aer': {(3, 5): (3.0, 5.4), (3, 6): (5.0, 5.4), (3, 7): (5.9, 6.3), (4, 6): (13.7, 15.0), (4, 7): (18.6, 19.1)},
 'numpy': {(3, 5): (0.8, 1.0), (3, 6): (1.0, 1.0), (3, 7): (0.6, 0.7), (4, 6): (1.9, 1.9), (4, 7): (2.8, 2.8)}}
COST = COSTS[sys.argv[1]]
_OLD = {  # ms per valutazione su un core Magellano (bench 23 nov; k=3 anche da run di produzione)
    (3, 5): (3.0, 5.0), (3, 6): (5.5, 8.8), (3, 7): (6.3, 9.3),
    (4, 6): (15.0, 20.0), (4, 7): (20.0, 25.0)}
rows = []
for f in glob.glob("FAO_DoTS/Results/Resultados/**/*.json", recursive=True):
    k = int(re.search(r"k_(\d+)", f)[1]); N = int(re.search(r"num_(\d+)", f)[1])
    R = json.load(open(f))["resultados"]
    q = R[0]["qubits"]; nf = [r["function_evaluations"] for r in R]
    ok = sum(r["p_int"] * r["q_int"] == N and 1 < r["p_int"] < N for r in R)
    full = 10001 * 10 * R[0]["num_params"]
    rows.append(dict(k=k, N=N, bit=N.bit_length(), q=q, runs=len(R), ok=ok, mean_nf=st.mean(nf), full=full,
                     t_cesga=sum(r["elapsed_time"] for r in R)))
def est(sel, runs_fn):
    lo = hi = cesga = 0.0; longest = 0.0
    for r in sel:
        n = runs_fn(r); c = COST[(r["k"], r["q"])]
        ev = r["mean_nf"] * n
        lo += ev * c[0] / 1e3; hi += ev * c[1] / 1e3
        cesga += r["t_cesga"] * n / r["runs"]
        longest = max(longest, r["full"] * c[1] / 1e3)
    return lo / 86400, hi / 86400, cesga / 86400, longest / 86400
k4 = [r for r in rows if r["k"] == 4]; k3 = [r for r in rows if r["k"] == 3]
print(f"{'k':>2} {'bit':>3} {'q':>2} {'run CESGA':>9} {'ok reali':>8} {'run pieno (giorni, 1 core)':>27}")
for r in sorted(rows, key=lambda r: (r['k'], r['bit'])):
    c = COST[(r["k"], r["q"])]
    print(f"{r['k']:>2} {r['bit']:>3} {r['q']:>2} {r['runs']:>9} {r['ok']:>4}/{r['runs']:<4} "
          f"{r['full']*c[0]/86400e3:>12.1f} - {r['full']*c[1]/86400e3:<5.1f}")
for name, sel, fn in [("A) Fig.8: k=4, 50 run per N (14 N)", k4, lambda r: 50),
                      ("B) k=4 con lo stesso numero di run del CESGA", k4, lambda r: r["runs"]),
                      ("C) k=3 con lo stesso numero di run del CESGA (11 N)", k3, lambda r: r["runs"])]:
    lo, hi, ce, lg = est(sel, fn)
    print(f"\n{name}\n   giorni-core stimati su Magellano: {lo:,.0f} - {hi:,.0f}   (CESGA, dai loro tempi: {ce:,.0f})"
          f"\n   run piu' lungo (1 core, 10000 generazioni): {lg:.1f} giorni")
