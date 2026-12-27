"""Figura dell'articolo: frazioni di successo con IC di Wilson.

(a) replica del benchmark k=4 (record CESGA vs tre campagne Magellano);
(b) campagna sui 40 semiprimi di Curato et al. (PCE tutti i successi / solo
    early stop) contro il miglior p_s ottimo degli annealer (SQA-CE, A-PSA-CE).

Uso (dalla radice del repo, env PNLQ):
    python magellano_results/_scripts/fig_paper.py
Scrive figures/fig_success.pdf e .png.
"""
import csv, glob, json, math, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/cappu/code/factorization")
from benchmark.mapping import load_semiprimes

ROOT = "/home/cappu/code/factorization"
# palette di riferimento (dataviz): slot 1 blu, 2 arancio, 3 acqua, 4 giallo
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def wilson(k, n, z=1.96):
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load_runs(tag, budget):
    rows = {}
    for f in glob.glob(f"{ROOT}/magellano_results/{tag}/N*/seed_*/**/*.json", recursive=True):
        N = int(re.search(r"/N(\d+)/seed_", f)[1])
        r = json.load(open(f))["resultados"][-1]
        p, q = r["p_int"], r["q_int"]
        ok = p * q == N and 1 < p < N
        rows.setdefault(N, []).append((ok, ok and r["Number of iterations"] < budget))
    return rows


def load_cesga():
    rows = {}
    for f in glob.glob(f"{ROOT}/FAO_DoTS/Results/Resultados/Factorization/k_4/Simulation/num_*/DIFFERENTIALEVOLUTION/*.json"):
        N = int(re.search(r"num_(\d+)", f)[1])
        for r in json.load(open(f))["resultados"]:
            p, q = r["p_int"], r["q_int"]
            ok = p * q == N and 1 < p < N
            rows.setdefault(N, []).append((ok, ok and r["Number of iterations"] < 10000))
    return rows


def series(rows, early=False):
    out = []
    for N, R in sorted(rows.items()):
        n = len(R)
        k = sum(e for _, e in R) if early else sum(o for o, _ in R)
        lo, hi = wilson(k, n)
        out.append((N.bit_length(), N, k / n, lo, hi, n))
    return out


def errbar(ax, S, dx, color, label, marker="o", mfc=None):
    x = [b + dx for b, *_ in S]
    y = [v for _, _, v, *_ in S]
    yerr = [[v - lo for _, _, v, lo, _, _ in S], [hi - v for _, _, v, _, hi, _ in S]]
    ax.errorbar(x, y, yerr=yerr, fmt=marker, color=color, mfc=mfc or color, mec=color,
                ms=5, lw=1.4, capsize=2, elinewidth=1, label=label, zorder=3)


def style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.03, 1.08)
    ax.set_ylabel("success fraction $p_s$", color=INK2, fontsize=9)
    ax.set_xlabel("bits of $N$", color=INK2, fontsize=9)


fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9))
fig.patch.set_facecolor("white")

# (a) replica k=4
ces = series(load_cesga())
ser = series(load_runs("cesga_k4_it10000", 10000))
par = series(load_runs("cesga_k4_it10000_parallel", 10000))
l10 = series(load_runs("cesga_k4_it10000_parallel_l10", 10000))
errbar(a, ces, -0.45, ORANGE, "released records (Alonso et al.)", marker="s")
errbar(a, ser, -0.15, BLUE, "this work, serial, $\\lambda=N$")
errbar(a, par, 0.15, AQUA, "this work, parallel, $\\lambda=N$", marker="D")
errbar(a, l10, 0.45, YELLOW, "this work, parallel, $\\lambda=10$", marker="^")
style(a)
a.set_xticks([10, 14, 18, 22, 26, 30, 34, 39])
a.set_title("(a) replication of the $k=4$ benchmark (10 000 generations)", fontsize=9.5, color=INK, loc="left")
a.legend(fontsize=7.5, frameon=False, loc="lower left", labelcolor=INK2)

# (b) campagna Curato
cur_all = series(load_runs("curato_k3_it3000", 3000))
cur_early = series(load_runs("curato_k3_it3000", 3000), early=True)
best = {}
with open(f"{ROOT}/benchmark/curato_table3.csv", encoding="utf-8") as f:
    for row in csv.DictReader(l for l in f if not l.startswith("#")):
        N = int(row["N"])
        best[N] = max(best.get(N, 0.0), float(row["SQA_CE"]), float(row["APSA_CE"]))
ann = [(N.bit_length(), N, best[N], best[N], best[N], 0) for N in sorted(best)]
# piccolo offset orizzontale per istanze con lo stesso numero di bit
def spread(S):
    out, seen = [], {}
    for bits, N, v, lo, hi, n in S:
        j = seen.get(bits, 0); seen[bits] = j + 1
        out.append((bits + (j - 0.5) * 0.22 if bits >= 16 else bits + j * 0.22, N, v, lo, hi, n))
    return out
errbar(b, spread(cur_all), -0.12, BLUE, "PCE/DoTS $k=3$: all successes")
errbar(b, spread(cur_early), 0.12, AQUA, "PCE/DoTS $k=3$: early stops only", marker="D", mfc="white")
b.plot([x for x, *_ in spread(ann)], [v for _, _, v, *_ in ann], "s", color=ORANGE, ms=5,
       label="best annealer (Curato et al.): max(SQA-CE, A-PSA-CE)", zorder=2)
style(b)
b.set_xticks([4, 8, 12, 16, 20, 23])
b.set_title("(b) 40 semiprimes of Curato et al. (PCE: 3 000 generations, 20 seeds)", fontsize=9.5, color=INK, loc="left")
b.legend(fontsize=7.5, frameon=False, loc="lower left", labelcolor=INK2)
# etichette dirette sulle istanze notevoli
for bits, N, v, *_ in ann:
    if N in (59989, 8219999):
        b.annotate(f"{N:,}".replace(",", " "), (bits, v), xytext=(4, -9 if N == 59989 else 4),
                   textcoords="offset points", fontsize=7, color=INK2)
for bits, N, v, lo, hi, n in spread(cur_all):
    if N in (2093809, 3819047):
        b.annotate(f"{N:,}".replace(",", " "), (bits, v), xytext=(-4, 6), ha="right",
                   textcoords="offset points", fontsize=7, color=INK2)

fig.tight_layout(w_pad=2.0)
import os
os.makedirs(f"{ROOT}/figures", exist_ok=True)
fig.savefig(f"{ROOT}/figures/fig_success.pdf")
fig.savefig(f"{ROOT}/figures/fig_success.png", dpi=170)
print("scritto figures/fig_success.pdf e .png")
