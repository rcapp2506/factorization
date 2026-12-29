"""Figura: stima delle risorse di misura su QPU, ideale e con rumore.

Per ogni run RIUSCITO delle campagne (k=4 replica CESGA, k=3 Curato) ricalcola
i correlatori esatti alla soluzione e stima gli shot per base S necessari per
leggere tutti gli m segni giusti con probabilita' 0.9 (stessa procedura di
qpu_shots_estimate.py). Con rumore: depolarizzazione globale <Pi> -> f <Pi>,
f = (1 - e2)^(G2 * c), G2 = porte a due qubit, c = porte native per rotazione
(1: ZZ/MS nativa; 2: due CZ). Poiche' S ~ gamma^-2, il rumore moltiplica S per f^-2.

Uso (radice del repo, env PNLQ):
    python magellano_results/_scripts/fig_qpu.py
Scrive figures/fig_qpu.{pdf,png} e stampa la tabella usata nel testo.
"""
import glob, json, math, os, re, sys
import statistics as st
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "FAO_DoTS", "PCE"))
from src.auxiliar import num_qubits                      # noqa: E402
from src.circuit_builder import Circuit                  # noqa: E402
from src.fast_sim import PauliRotationSim                # noqa: E402
from src.tensor_exp_value import (build_probability_tensor, build_sign_tensor,   # noqa: E402
                                  run_with_probabilities, select_nodes_from_aux)

P_TARGET = 0.90
CAMPAIGNS = [("cesga_k4_it10000", 4), ("curato_k3_it3000", 3)]
HW_TABLE = [("ions, native ZZ, e2=1e-3", 1e-3, 1), ("supercond., 2 CZ/rotation, e2=3e-3", 3e-3, 2)]
# dispositivi attuali (errore mediano/medio a due qubit dichiarato, porte native per rotazione)
DEVICES = [("Helios (ions)", 7.9e-4, 1), ("Heron r3", 1.17e-3, 2),
           ("Willow", 3.3e-3, 2), ("IQM Emerald", 3.5e-3, 2)]
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
SHOT_RATE = 5000.0  # shot/s, ordine di grandezza per un dispositivo attuale


def phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def p_all_signs(z, shots):
    p = 1.0
    for v in z:
        sigma = math.sqrt(max(1e-12, 1.0 - v * v) / shots)
        p *= phi(abs(v) / sigma)
    return p


def shots_needed(z, target=P_TARGET):
    lo, hi = 1, 1
    while p_all_signs(z, hi) < target:
        hi *= 2
        if hi > 1e13:
            return float("inf")
    while lo < hi:
        mid = (lo + hi) // 2
        if p_all_signs(z, mid) >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


_setup = {}


def setup(N, K):
    key = (N.bit_length(), K)
    if key not in _setup:
        m = 2 * N.bit_length()
        q = num_qubits(m, K)
        L = int(np.ceil(1.5 * (q ** (np.floor(K / 2)))))
        cb = Circuit(size=q, p=L, entanglement="Taylor_efficient", rotation="Taylor_efficient",
                     connectivity="brickwork_single_rotating", mode="custom")
        cb.compile_circuit()
        qc = cb.get_circuit()
        ops = qc.count_ops()
        n2 = sum(ops.get(g, 0) for g in ("rxx", "ryy", "rzz"))
        _setup[key] = (m, q, L, PauliRotationSim(qc), build_sign_tensor(3, q, K), n2)
    return _setup[key]


def correlators(N, K, params):
    m, q, _, sim, d_t, _ = setup(N, K)
    p_t = build_probability_tensor(sim.probabilities(np.array(params)), 1, q)
    aux = run_with_probabilities(d_t, p_t)["reshaped_result"]
    return np.array(list(select_nodes_from_aux(aux, m, m // 3).values()))


def load(tag, K):
    rows = {}
    for f in glob.glob(os.path.join(REPO, "magellano_results", tag, "N*", "seed_*", "**", "*.json"), recursive=True):
        N = int(re.search(r"/N(\d+)/seed_", f)[1])
        for r in json.load(open(f))["resultados"]:
            if not (r["p_int"] * r["q_int"] == N and 1 < r["p_int"] < N):
                continue
            rows.setdefault(N, []).append(dict(z=correlators(N, K, r["params"]), nfev=r["function_evaluations"]))
    return rows


def summarize(rows, K):
    out = {}
    for N in sorted(rows):
        m, q, L, _, _, n2 = setup(N, K)
        b = N.bit_length()
        d = out.setdefault(b, dict(q=q, L=L, n2=n2, m=m, S=[], nfev=[], Snoisy=[[] for _ in HW_TABLE]))
        for r in rows[N]:
            d["S"].append(shots_needed(r["z"]))
            d["nfev"].append(r["nfev"])
            for j, (_, e2, c) in enumerate(HW_TABLE):
                d["Snoisy"][j].append(shots_needed((1 - e2) ** (n2 * c) * r["z"]))
    return out


def q(v, p):
    return float(np.quantile(v, p))


def style(ax, xlabel="bits of $N$"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, labelsize=6.5)
    ax.yaxis.grid(True, color=GRID, lw=0.6, which="major")
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=INK2, fontsize=7)


summ = {K: summarize(load(tag, K), K) for tag, K in CAMPAIGNS}

# --- tabella per il testo -------------------------------------------------
print(f"{'k':>1} {'bit':>3} {'n':>2} {'L':>3} {'G2':>3} {'runs':>4} | {'S med':>9} {'S q25':>9} {'S q75':>9} {'S max':>9} | "
      + " | ".join(f"{'f':>5} {'S med':>9}" for _ in HW_TABLE) + f" | {'nfev':>9} {'3S nfev':>9} {'giorni':>7}")
for K in (4, 3):
    for b, d in sorted(summ[K].items()):
        cells = [f"{(1-e2)**(d['n2']*c):>5.2f} {q(d['Snoisy'][j], .5):>9.3g}" for j, (_, e2, c) in enumerate(HW_TABLE)]
        tot = 3 * q(d["S"], .5) * st.median(d["nfev"])
        print(f"{K:>1} {b:>3} {d['q']:>2} {d['L']:>3} {d['n2']:>3} {len(d['S']):>4} | {q(d['S'], .5):>9.3g} {q(d['S'], .25):>9.3g} "
              f"{q(d['S'], .75):>9.3g} {max(d['S']):>9.3g} | " + " | ".join(cells)
              + f" | {st.median(d['nfev']):>9.3g} {tot:>9.3g} {tot/SHOT_RATE/86400:>7.3g}")

# --- figura ---------------------------------------------------------------
fig = plt.figure(figsize=(6.5, 5.4), layout="constrained")
fig.patch.set_facecolor("white")
gs = fig.add_gridspec(2, 2)
a = fig.add_subplot(gs[0, 0])
b = fig.add_subplot(gs[0, 1])
c = fig.add_subplot(gs[1, 0])
leg_ax = fig.add_subplot(gs[1, 1])
leg_ax.axis("off")

# (a) shot per base alla soluzione, senza rumore: mediana e IQR
for K, color, marker, lab in ((4, BLUE, "o", "$k=4$: 6--7 qubits, 54--74 layers"),
                              (3, AQUA, "D", "$k=3$: 4--6 qubits, 6--9 layers")):
    xs = sorted(summ[K])
    a.fill_between(xs, [q(summ[K][x]["S"], .25) for x in xs], [q(summ[K][x]["S"], .75) for x in xs],
                   color=color, alpha=0.12, lw=0, zorder=2)
    a.plot(xs, [q(summ[K][x]["S"], .5) for x in xs], marker=marker, color=color, ms=3.2, lw=1.4, label=lab, zorder=3)
a.set_yscale("log")
style(a)
a.set_ylabel("shots per basis $S$ to read all $m$ signs (prob. 0.9)", color=INK2, fontsize=7)
a.set_title("(a) readout of the final circuit, noiseless", fontsize=7.5, color=INK, loc="left")
a.legend(title="median and interquartile range", title_fontsize=6, fontsize=6, frameon=False, loc="upper left", labelcolor=INK2)

# (b) shot totali per l'intera ottimizzazione (ideale), con righe di tempo
for K, color, marker, lab in ((4, BLUE, "o", "$k=4$, 10 000 gen."), (3, AQUA, "D", "$k=3$, 3 000 gen.")):
    xs = sorted(summ[K])
    tot = [3 * q(summ[K][x]["S"], .5) * st.median(summ[K][x]["nfev"]) for x in xs]
    rep = [3 * q(summ[K][x]["S"], .5) for x in xs]
    b.plot(xs, tot, marker=marker, color=color, ms=3.2, lw=1.4, label=lab + ": whole optimization, $3S\\,n_{\\rm eval}$", zorder=3)
    b.plot(xs, rep, marker=marker, mfc="white", color=color, ms=3.2, lw=1.0, ls="--",
           label=lab.split(",")[0] + ": final readout only, $3S$", zorder=3)
b.set_yscale("log")
style(b)
b.set_xlim(2, 34)
b.set_ylim(top=3e17)
for secs, txt in ((3600, "1 hour"), (86400, "1 day"), (365.25 * 86400, "1 year"), (100 * 365.25 * 86400, "100 years")):
    y = SHOT_RATE * secs
    b.axhline(y, color="#c2c2c2", lw=0.8, zorder=1)
    below = txt.startswith("100")
    b.annotate(f"{txt} at {SHOT_RATE:.0f} shots/s", (34, y), xytext=(0, -2 if below else 2), textcoords="offset points",
               fontsize=5.8, color=INK2, ha="right", va="top" if below else "bottom")
b.set_ylabel("total shots of one run (median run, noiseless)", color=INK2, fontsize=7)
b.set_title("(b) measurement budget of one run", fontsize=7.5, color=INK, loc="left")
b.legend(fontsize=6, frameon=False, loc="upper left", labelcolor=INK2)

# (c) fedelta' del circuito vs errore a due qubit, con i dispositivi attuali
e2 = np.logspace(-4, np.log10(2e-2), 200)
curves = [("$k=3$, $n=5$ (8 gates)", summ[3][10]["n2"], AQUA, "-"), ("$k=3$, $n=6$ (12 gates)", summ[3][20]["n2"], AQUA, "--"),
          ("$k=4$, $n=6$ (81 gates)", summ[4][10]["n2"], BLUE, "-"), ("$k=4$, $n=7$ (111 gates)", summ[4][24]["n2"], BLUE, "--")]
for lab, g, color, ls in curves:
    c.plot(e2, (1 - e2) ** g, color=color, ls=ls, lw=1.4, label=lab)
    c.plot(e2, (1 - e2) ** (2 * g), color=color, ls=ls, lw=0.8, alpha=0.55)
c.set_xscale("log")
c.set_ylim(0, 1.02)
style(c, xlabel="two-qubit gate error $\\epsilon_2$")
c.set_ylabel("circuit fidelity $f=(1-\\epsilon_2)^{G_2}$;  $S \\propto f^{-2}$", color=INK2, fontsize=7)
c.set_title("(c) depolarizing fidelity vs two-qubit error", fontsize=7.5, color=INK, loc="left")
for i, (name, e, cc) in enumerate(DEVICES):
    c.axvline(e, color=ORANGE, lw=0.8, ls=":", zorder=1)
    c.annotate(name, (e, 0.02 + 0.17 * (i % 2)), xytext=(2, 0), textcoords="offset points", fontsize=5.8,
               color=ORANGE, rotation=90, va="bottom", ha="left")
h, l = c.get_legend_handles_labels()
leg_ax.legend(h, l, title="thick lines: 1 native gate per rotation\nthin lines: 2 native gates per rotation (CZ-based)\n"
              "dotted: reported two-qubit error of current devices", title_fontsize=6.5, fontsize=6.5, frameon=False,
              loc="center left", labelcolor=INK2, alignment="left")

os.makedirs(os.path.join(REPO, "figures"), exist_ok=True)
fig.savefig(os.path.join(REPO, "figures", "fig_qpu.pdf"))
fig.savefig(os.path.join(REPO, "figures", "fig_qpu.png"), dpi=170)
print("\nscritto figures/fig_qpu.pdf e .png")
