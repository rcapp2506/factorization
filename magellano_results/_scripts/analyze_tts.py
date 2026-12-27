"""TTS99 e ps con IC di Wilson al 95% per i run PCE/DoTS su Magellano.

Uso:  python analyze_tts.py   (dalla radice del repo, env PNLQ)

Per ogni semiprimo e budget (maxiter 300 e 3000):
  ps    = successi non banali / run, con IC di Wilson 95%
  t     = tempo medio per run (tutti i run: i falliti durano l'intero budget)
  TTS99 = t * ln(0.01) / ln(1 - ps)   (= t se ps = 1; infinito se ps = 0)
Le righe 0-8 non hanno run a 3000: lì tutti i run si fermano prima di 300
generazioni, quindi a parità di seed il run a 3000 è identico a quello a 300.
"""
import glob, json, math, re, statistics as st, sys
sys.path.insert(0, "/home/cappu/code/factorization")
from benchmark.mapping import load_semiprimes

ROOT = "/home/cappu/code/factorization/magellano_results"
sps = load_semiprimes("/home/cappu/code/factorization/Numbers_test.txt")
idx = {N: i for i, (N, _, _) in enumerate(sps)}


def load(sub):
    rows = {}
    for f in glob.glob(f"{ROOT}/{sub}/N*/seed_*/**/*.json", recursive=True):
        N = int(re.search(r"/N(\d+)/seed_", f)[1])
        r = json.load(open(f))["resultados"][-1]
        p, q = r["p_int"], r["q_int"]
        rows.setdefault(N, []).append(
            dict(ok=p * q == N and 1 < p < N, t=r["elapsed_time"], nit=r["Number of iterations"]))
    return rows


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


r300, r3000 = load("k3_DIFFERENTIALEVOLUTION_it300"), load("k3_DIFFERENTIALEVOLUTION_it3000")
for N in r300:          # righe senza run a 3000: run identici a quelli a 300
    if N not in r3000 and all(r["ok"] and r["nit"] < 300 for r in r300[N]):
        r3000[N] = r300[N]

pts = {300: [], 3000: []}
print(f"{'riga':>4} {'bit':>3} | {'ps@300':>6} {'IC95':>11} {'t medio':>8} {'TTS99':>14} | "
      f"{'ps@3000':>7} {'IC95':>11} {'t medio':>8} {'TTS99 [IC95]':>24}")
for N in sorted(r300, key=lambda n: idx[n]):
    out = []
    for B, R in ((300, r300.get(N)), (3000, r3000.get(N))):
        if not R:
            out.append(None); continue
        n, k = len(R), sum(r["ok"] for r in R)
        lo, hi = wilson(k, n)
        t = st.mean(r["t"] for r in R)
        T, Tlo, Thi = tts(t, k / n), tts(t, hi), tts(t, lo)   # ps alto -> TTS basso
        out.append((k, n, lo, hi, t, T, Tlo, Thi))
        if 0 < k:
            pts[B].append((N.bit_length(), math.log10(T)))
    a, b = out
    sa = (f"{a[0]:>3}/{a[1]:<2} [{a[2]:.2f},{a[3]:.2f}] {fmt_t(a[4]):>8} {fmt_t(a[5]):>14}"
          if a else " " * 42)
    sb = (f"{b[0]:>4}/{b[1]:<2} [{b[2]:.2f},{b[3]:.2f}] {fmt_t(b[4]):>8} "
          f"{fmt_t(b[5]):>8} [{fmt_t(b[6])}, {fmt_t(b[7])}]" if b else "")
    print(f"{idx[N]:>4} {N.bit_length():>3} | {sa} | {sb}")

print()
for B, P in pts.items():
    # fit log10(TTS) = a + s*bit sui punti con ps > 0 e sopra la soglia ps=1
    P = [(x, y) for x, y in P if x >= 15]
    if len(P) >= 3:
        mx, my = st.mean(x for x, _ in P), st.mean(y for _, y in P)
        s = sum((x - mx) * (y - my) for x, y in P) / sum((x - mx) ** 2 for x, _ in P)
        print(f"budget {B}: pendenza log10(TTS99) = {s:.3f} per bit  ->  x{10**s:.2f} per bit, "
              f"x{10**(10*s):.0f} ogni 10 bit  (fit su {len(P)} punti, {P[0][0]}-{P[-1][0]} bit)")
