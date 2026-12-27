"""PCE/DoTS sui 40 semiprimi di Curato et al. (APS Open Science 1, 000067, 2026)
a confronto con la loro Tabella III.

Uso (dalla radice del repo, env PNLQ):
    python magellano_results/_scripts/analyze_curato.py [TAG ...]

TAG = cartelle di magellano_results/ in cui cercare i run (default
curato_k3_it3000, poi k3_DIFFERENTIALEVOLUTION_it3000 e _it300 come ripiego per
i 13 N in comune con Numbers_test.txt). Per ogni N si usa la prima cartella che
contiene run di quel N.

Per ogni N:
  ps     = successi non banali / run, con IC di Wilson 95%
  t      = tempo medio per run (i falliti durano l'intero budget)
  TTS99  = t * ln(0.01) / ln(1 - ps)
  Curato = p_s ottimo (max su TPE/GP) di SQA-CE e A-PSA-CE a 20000 MCS/spin,
           n_reads = 100 (200/400 dove indicato); vedi benchmark/curato_table3.csv
Il confronto di p_s e' a budget *non* omogeneo (generazioni di DE vs MCS per
spin): e' un confronto di regime, non di costo. Il TTS di Curato (Fig. 5 e 10,
Xeon Gold 6242) non e' tabulato, quindi non e' riportato qui.
"""
import csv, glob, json, math, re, statistics as st, sys

sys.path.insert(0, "/home/cappu/code/factorization")
from benchmark.mapping import load_semiprimes

ROOT = "/home/cappu/code/factorization/magellano_results"
NUMBERS = "/home/cappu/code/factorization/magellano/numbers_curato.txt"
TABLE3 = "/home/cappu/code/factorization/benchmark/curato_table3.csv"
DEFAULT_TAGS = ["curato_k3_it3000", "k3_DIFFERENTIALEVOLUTION_it3000", "k3_DIFFERENTIALEVOLUTION_it300"]
R_EXPECTED = 20   # seed per N nella campagna curato_k3_it3000; sotto questa soglia la riga e' parziale


def load_runs(tag):
    rows = {}
    for f in glob.glob(f"{ROOT}/{tag}/N*/seed_*/**/*.json", recursive=True):
        N = int(re.search(r"/N(\d+)/seed_", f)[1])
        r = json.load(open(f))["resultados"][-1]
        p, q = r["p_int"], r["q_int"]
        rows.setdefault(N, []).append(dict(
            ok=p * q == N and 1 < p < N, t=r["elapsed_time"],
            nit=r["Number of iterations"], nfev=r["function_evaluations"], qubits=r["qubits"]))
    return rows


def load_table3():
    best = {}
    with open(TABLE3, encoding="utf-8") as f:
        rd = csv.DictReader(l for l in f if not l.startswith("#"))
        for row in rd:
            N = int(row["N"])
            b = best.setdefault(N, dict(sqa=0.0, apsa=0.0, reads=set()))
            b["sqa"] = max(b["sqa"], float(row["SQA_CE"]))
            b["apsa"] = max(b["apsa"], float(row["APSA_CE"]))
            b["reads"].add(int(row["n_reads"]))
    return best


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def tts(t, ps):
    if ps <= 0:
        return math.inf
    if ps >= 1:
        return t
    return t * math.log(0.01) / math.log(1 - ps)


def fmt_t(s):
    if math.isinf(s):
        return "∞"
    if s < 120:
        return f"{s:.0f} s"
    if s < 7200:
        return f"{s/60:.0f} min"
    if s < 172800:
        return f"{s/3600:.1f} h"
    return f"{s/86400:.0f} g"


def main(tags):
    runs = {tag: load_runs(tag) for tag in tags}
    table3 = load_table3()
    sps = load_semiprimes(NUMBERS)
    print(f"{'bit':>3} {'N':>8} {'p×q':>12} {'qb':>2} | {'ps PCE':>7} {'IC95':>11} {'t medio':>8} {'TTS99':>7} {'da':>8}"
          f" | {'SQA-CE':>6} {'A-PSA-CE':>8} {'reads':>5} | nota")
    tot_runs = 0
    for N, p, q in sps:
        src = next((tag for tag in tags if N in runs[tag]), None)
        c = table3.get(N)
        cs = f"{c['sqa']:>6.2f} {c['apsa']:>8.2f} {'/'.join(map(str, sorted(c['reads']))):>5}" if c else " " * 22
        unbal = "sbil." if p.bit_length() != q.bit_length() else ""
        if src is None:
            print(f"{N.bit_length():>3} {N:>8} {p:>5}×{q:<6} {'':>2} | {'-':>7} {'':>11} {'':>8} {'':>7} {'':>8} | {cs} | {unbal}")
            continue
        R = runs[src][N]
        n, k = len(R), sum(r["ok"] for r in R)
        tot_runs += n
        lo, hi = wilson(k, n)
        t = st.mean(r["t"] for r in R)
        short = src.replace("k3_DIFFERENTIALEVOLUTION_", "k3_").replace("curato_", "cur_")
        # con la campagna ancora in corso i run completati sono quelli finiti
        # prima (successi rapidi): ps e t sono distorti verso l'alto/il basso
        flag = "PARZIALE" if n < R_EXPECTED else ""
        if c:
            best = max(c["sqa"], c["apsa"])
            if lo > best:
                flag = "PCE > Curato"
            elif hi < best:
                flag = "PCE < Curato"
        print(f"{N.bit_length():>3} {N:>8} {p:>5}×{q:<6} {R[0]['qubits']:>2} | {k:>3}/{n:<3} [{lo:.2f},{hi:.2f}] "
              f"{fmt_t(t):>8} {fmt_t(tts(t, k / n)):>7} {short:>8} | {cs} | {' '.join(x for x in (unbal, flag) if x)}")
    print(f"\n{tot_runs} run in totale; 'da' = cartella di magellano_results usata; "
          f"'PCE >/< Curato' = IC95 di Wilson di PCE interamente sopra/sotto il p_s ottimo migliore di Curato.")


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT_TAGS)
