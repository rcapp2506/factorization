import json, glob, re, statistics as st, sys
sys.path.insert(0, "/home/cappu/code/factorization")
from benchmark.mapping import load_semiprimes
sps = load_semiprimes("/home/cappu/code/factorization/Numbers_test.txt")
idx = {N:i for i,(N,_,_) in enumerate(sps)}
sub = sys.argv[1]; MAXIT = int(re.search(r"it(\d+)", sub)[1])
base = "/home/cappu/code/factorization/magellano_results/" + sub
BUD = [b for b in (300, 1000, 2000) if b < MAXIT]
rows = {}
for f in glob.glob(base + "/N*/seed_*/**/*.json", recursive=True):
    m = re.search(r"/N(\d+)/seed_(\d+)/", f); N = int(m[1])
    r = json.load(open(f))["resultados"][-1]; p, q = r["p_int"], r["q_int"]
    ok = p*q == N and 1 < p < N
    rows.setdefault(N, []).append(dict(ok=ok, nit=r["Number of iterations"], t=r["elapsed_time"], flag=r["Sol_Reached"]=="True"))
print(f"maxiter={MAXIT}. Arresto anticipato = indicatore DoTS 0 prima di maxiter (vale per ogni budget >= nit);")
print(f"solo-decodifica = fattori giusti dal gcd dello stato di loss minima a fine run (osservabile solo a {MAXIT}).")
print(f"ps@B per B<{MAXIT} conta solo gli arresti anticipati: e' un limite inferiore.\n")
h = " ".join(f"ps@{b}>=" for b in BUD)
print(f"{'riga':>4} {'bit':>3} {h}  ps@{MAXIT}  (anticip.+decod.)  gen. arresto (med)  t max  flag==reale")
for N in sorted(rows, key=lambda n: idx[n]):
    R = rows[N]; n = len(R)
    early = [r for r in R if r["ok"] and r["nit"] < MAXIT]
    dec = [r for r in R if r["ok"] and r["nit"] >= MAXIT]
    cols = " ".join(f"{sum(r['nit'] <= b for r in early):>4}/{n:<4}" for b in BUD)
    med = f"{st.median(r['nit'] for r in early):.0f}" if early else "-"
    agree = "sì" if all(r["ok"] == r["flag"] for r in R) else "NO"
    print(f"{idx[N]:>4} {N.bit_length():>3} {cols}  {len(early)+len(dec):>3}/{n:<3}  ({len(early):>2} + {len(dec):>2})  {med:>18}  {max(r['t'] for r in R):>5.0f}s  {agree}")
