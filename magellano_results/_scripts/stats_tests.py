"""Test statistici per le tabelle del paper (Fisher esatto e Mann-Whitney U).

Uso (dalla radice del repo, env PNLQ):
    python magellano_results/_scripts/stats_tests.py

Produce, in forma di righe LaTeX e di tabella leggibile:
  A) replica k=4 (Tab. V): per istanza, Fisher esatto successi/run di ciascuna
     campagna contro i record rilasciati, e Mann-Whitney U sulle generazioni
     all'arresto anticipato (solo successi con arresto anticipato) contro i
     record rilasciati;
  B) campagna k=3 a budget (Tab. VI): per istanza, Fisher 300 vs 3000 generazioni;
  C) campagna sui 40 numeri di Curato (Tab. VII): per istanza, Fisher tra i
     successi PCE (su 20 seed) e i successi impliciti di SQA-CE e A-PSA-CE
     (p_s * n_reads arrotondato, n_reads = 100, 200 o 400).
Tutti i test sono bilaterali.
"""
import csv, glob, json, re, statistics as st

from scipy.stats import fisher_exact, mannwhitneyu

ROOT = "/home/cappu/code/factorization"


def load(pattern, key, maxit):
    out = {}
    for f in glob.glob(pattern, recursive=True):
        N = int(re.search(key, f)[1])
        for r in json.load(open(f))["resultados"]:
            p, q = r["p_int"], r["q_int"]
            ok = p * q == N and 1 < p < N
            nit = r.get("Number of iterations") or 0
            out.setdefault(N, []).append(dict(ok=ok, early=ok and nit < maxit, nit=nit))
    return out


def fisher(k1, n1, k2, n2):
    return fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]


def fmt_p(p):
    if p is None:
        return "---"
    if p >= 0.995:
        return "1.00"
    if p < 0.001:
        return "$<10^{-3}$"
    return f"{p:.2f}" if p >= 0.01 else f"{p:.3f}"


def section_a():
    print("\n=== A) Replica k=4: Fisher (successi) e Mann-Whitney U (generazioni all'arresto anticipato) vs record rilasciati ===")
    rel = load(f"{ROOT}/FAO_DoTS/Results/Resultados/Factorization/k_4/**/*.json", r"num_(\d+)", 10000)
    camps = {"serial": "cesga_k4_it10000", "parallel": "cesga_k4_it10000_parallel", "l10": "cesga_k4_it10000_parallel_l10"}
    ours = {c: load(f"{ROOT}/magellano_results/{t}/N*/seed_*/**/*.json", r"/N(\d+)/seed_", 10000) for c, t in camps.items()}
    print(f"{'bit':>3} {'rel':>8} | " + " | ".join(f"{c:>8} {'p_F':>6} {'gen rel/ours':>14} {'p_U':>6}" for c in camps))
    rows, res = [], {}
    for N in sorted(rel):
        b = rel[N]; camp_res = {}
        kr, nr = sum(r["ok"] for r in b), len(b)
        gr = [r["nit"] for r in b if r["early"]]
        cells, texts = [f"{N.bit_length():>3} {kr:>3}/{nr:<4}"], [str(N.bit_length())]
        for c in camps:
            a = ours[c].get(N, [])
            if not a:
                cells.append(f"{'':>8} {'':>6} {'':>14} {'':>6}")
                texts += ["", ""]
                continue
            ka, na = sum(r["ok"] for r in a), len(a)
            pf = fisher(ka, na, kr, nr)
            ga = [r["nit"] for r in a if r["early"]]
            pu = mannwhitneyu(ga, gr, alternative="two-sided")[1] if len(ga) >= 2 and len(gr) >= 2 and (len(set(ga + gr)) > 1) else None
            gens = f"{st.median(gr):.0f}/{st.median(ga):.0f}" if ga and gr else "-"
            cells.append(f"{ka:>3}/{na:<4} {pf:>6.2f} {gens:>14} {('%.2f' % pu) if pu is not None else '-':>6}")
            texts += [fmt_p(pf), fmt_p(pu) if pu is not None else "---"]
            camp_res[c] = dict(ok=(ka, na), p_f=pf, p_u=pu, gen=st.median(ga) if ga else None)
        print(" | ".join(cells))
        rows.append(" & ".join(texts) + r" \\")
        res[N] = dict(bits=N.bit_length(), rel=(kr, nr), gen_rel=st.median(gr) if gr else None, camps=camp_res)
    print("\nrighe LaTeX (bits & serial p_F & p_U & parallel p_F & p_U & lambda=10 p_F & p_U):")
    print("\n".join(rows))
    return res


def section_b():
    print("\n=== B) k=3 a budget: Fisher 300 vs 3000 generazioni ===")
    a300 = load(f"{ROOT}/magellano_results/k3_DIFFERENTIALEVOLUTION_it300/N*/seed_*/**/*.json", r"/N(\d+)/seed_", 300)
    a3000 = load(f"{ROOT}/magellano_results/k3_DIFFERENTIALEVOLUTION_it3000/N*/seed_*/**/*.json", r"/N(\d+)/seed_", 3000)
    rows = []
    for N in sorted(set(a300) & set(a3000)):
        k1, n1 = sum(r["ok"] for r in a300[N]), len(a300[N])
        k2, n2 = sum(r["ok"] for r in a3000[N]), len(a3000[N])
        p = fisher(k1, n1, k2, n2)
        print(f"{N.bit_length():>3} {N:>14} {k1:>2}/{n1:<2} vs {k2:>2}/{n2:<2}  p_F={p:.3f}")
        rows.append((N, fmt_p(p)))
    print("\nLaTeX: " + ", ".join(f"{N}: {p}" for N, p in rows))
    return {N: p for N, p in rows}


def section_c():
    print("\n=== C) Curato: Fisher PCE (20 seed) vs SQA-CE e A-PSA-CE (p_s * n_reads) ===")
    ours = load(f"{ROOT}/magellano_results/curato_k3_it3000/N*/seed_*/**/*.json", r"/N(\d+)/seed_", 3000)
    best = {}
    with open(f"{ROOT}/benchmark/curato_table3.csv", encoding="utf-8") as f:
        for row in csv.DictReader(l for l in f if not l.startswith("#")):
            N = int(row["N"]); reads = int(row["n_reads"])
            b = best.setdefault(N, dict(sqa=(0.0, reads), apsa=(0.0, reads)))
            for key, col in (("sqa", "SQA_CE"), ("apsa", "APSA_CE")):   # p_s massimo; a parita', piu' letture
                v = float(row[col])
                if (v, reads) > b[key]:
                    b[key] = (v, reads)
    rows = []
    for N in sorted(ours):
        k, n = sum(r["ok"] for r in ours[N]), len(ours[N])
        (vs, Rs), (va, Ra) = best[N]["sqa"], best[N]["apsa"]
        ks, ka = round(vs * Rs), round(va * Ra)
        ps, pa = fisher(k, n, ks, Rs), fisher(k, n, ka, Ra)
        print(f"{N.bit_length():>3} {N:>9} PCE {k:>2}/{n}  SQA-CE {vs:.3g} ({ks}/{Rs}) p_F={ps:.3g}  A-PSA-CE {va:.3g} ({ka}/{Ra}) p_F={pa:.3g}")
        rows.append((N, fmt_p(ps), fmt_p(pa)))
    print("\nLaTeX (N: p_F SQA-CE, p_F A-PSA-CE):")
    for N, a, b in rows:
        print(f"{N} & {a} & {b}")
    return {N: (a, b) for N, a, b in rows}


if __name__ == "__main__":
    import sys
    out = dict(replication=section_a(), budget=section_b(), curato=section_c())
    if len(sys.argv) > 1:   # dump JSON per lo script che aggiorna le tabelle del paper
        json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
