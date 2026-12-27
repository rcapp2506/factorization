"""Confronto campagna Magellano (DoTS k=4, maxiter 10000) con i risultati originali CESGA.

Uso (dalla radice del repo):
    python magellano_results/_scripts/analyze_cesga.py [TAG]        # default cesga_k4_it10000
Legge i JSON locali in magellano_results/<TAG>/ e quelli CESGA in
FAO_DoTS/Results/Resultados/Factorization/k_4/. Successo = fattorizzazione non
banale (1 < p < N), NON il flag Sol_Reached degli originali (che conta anche i
fallimenti triviali). "anticip." = arresto anticipato (indicatore DoTS = 0 prima
di maxiter), "decod." = fattori giusti solo dal gcd dello stato finale.
"""
import glob, json, math, re, statistics as st, sys

TAG = sys.argv[1] if len(sys.argv) > 1 else "cesga_k4_it10000"
MAXIT = 10000


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    ph = k / n; d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def summarize(runs):
    n = len(runs)
    ok = [r for r in runs if r["ok"]]
    early = [r for r in ok if (r["nit"] or 0) < MAXIT]
    return dict(n=n, k=len(ok), early=len(early), dec=len(ok) - len(early),
                nit=st.median(r["nit"] for r in early) if early else None,
                t=st.mean(r["t"] for r in runs) if runs else None,
                flag=sum(r["flag"] for r in runs))


def load(pattern, key):
    out = {}
    for f in glob.glob(pattern, recursive=True):
        N = int(re.search(key, f)[1])
        for r in json.load(open(f))["resultados"]:
            p, q = r["p_int"], r["q_int"]
            out.setdefault(N, []).append(dict(
                ok=p * q == N and 1 < p < N, nit=r.get("Number of iterations"),
                t=r["elapsed_time"], flag=r["Sol_Reached"] == "True"))
    return out


ours = load(f"magellano_results/{TAG}/N*/seed_*/**/*.json", r"/N(\d+)/seed_")
cesga = load("FAO_DoTS/Results/Resultados/Factorization/k_4/**/*.json", r"num_(\d+)")

fmt_t = lambda s: "-" if s is None else (f"{s:.0f} s" if s < 120 else f"{s/60:.0f} min" if s < 7200 else f"{s/3600:.1f} h")
print(f"Campagna {TAG}: {sum(len(v) for v in ours.values())} run completati su {len(ours)} semiprimi\n")
print(f"{'bit':>3} | {'Magellano ps':>12} {'IC95':>11} {'antic+dec':>9} {'gen.med':>7} {'t medio':>8} | "
      f"{'CESGA ps':>9} {'IC95':>11} {'antic+dec':>9} {'flag':>7} | compatibili?")
for N in sorted(set(ours) | set(cesga)):
    a, b = summarize(ours.get(N, [])), summarize(cesga.get(N, []))
    la, ha = wilson(a["k"], a["n"]); lb, hb = wilson(b["k"], b["n"])
    comp = "-" if not a["n"] or not b["n"] else ("sì" if la <= hb and lb <= ha else "NO")
    sa = (f"{a['k']:>4}/{a['n']:<3} [{la:.2f},{ha:.2f}] {a['early']:>4}+{a['dec']:<4} "
          f"{(a['nit'] or 0):>7.0f} {fmt_t(a['t']):>8}") if a["n"] else f"{'(nessun run finito)':>52}"
    sb = (f"{b['k']:>4}/{b['n']:<4} [{lb:.2f},{hb:.2f}] {b['early']:>4}+{b['dec']:<4} "
          f"{b['flag']:>3}/{b['n']:<3}") if b["n"] else ""
    print(f"{N.bit_length():>3} | {sa} | {sb} | {comp}")
print("\ncompatibili = intervalli di Wilson al 95% sovrapposti (test indicativo, non formale)")
