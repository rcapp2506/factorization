import json, glob, re, statistics as st, sys
sys.path.insert(0, "/home/cappu/code/factorization")
from benchmark.mapping import load_semiprimes
sps = load_semiprimes("/home/cappu/code/factorization/Numbers_test.txt")
truth = {N:(p,q) for N,p,q in sps}
# elapsed slurm per task
def secs(t):
    d=0
    if "-" in t: d,t=t.split("-"); d=int(d)
    h,m,s=(["0"]+t.split(":"))[-3:]
    return d*86400+int(h)*3600+int(m)*60+float(s)
el={}
for line in open(sys.argv[1]):
    jid,e,_=line.strip().split("|")
    if "_" in jid: el[int(jid.split("_")[1])]=secs(e)
rows={}
for f in glob.glob("/home/cappu/code/factorization/magellano_results/k3_DIFFERENTIALEVOLUTION_it300/N*/seed_*/**/*.json", recursive=True):
    m=re.search(r"/N(\d+)/seed_(\d+)/", f); N,s=int(m[1]),int(m[2])
    r=json.load(open(f))["resultados"]; assert len(r)==1, f
    r=r[0]; p,q=r["p_int"],r["q_int"]
    nontriv = p*q==N and 1<p<N and 1<q<N
    rows.setdefault(N,[]).append(dict(seed=s, sol=r["Sol_Reached"]=="True", ok=nontriv, t=r["elapsed_time"],
        nfev=r["function_evaluations"], nit=r["Number of iterations"], qubits=r["qubits"], pq=(p,q)))
idx={N:i for i,(N,_,_) in enumerate(sps)}
print(f"{'riga':>4} {'N':>10} {'bit':>3} {'qubit':>5} {'ps':>6} {'sol(flag)':>9} {'t mediano':>10} {'t max':>8} {'nfev med':>9} {'slurm max':>9}")
fake=[]
for N in sorted(rows, key=lambda n: idx[n]):
    R=rows[N]; ok=sum(r["ok"] for r in R); fl=sum(r["sol"] for r in R)
    fake += [(N,r["seed"],r["pq"]) for r in R if r["sol"] and not r["ok"]]
    ts=[r["t"] for r in R]; nf=[r["nfev"] for r in R]
    sl=max(el[idx[N]*10+r["seed"]] for r in R)
    print(f"{idx[N]:>4} {N:>10} {N.bit_length():>3} {R[0]['qubits']:>5} {ok:>3}/{len(R):<2} {fl:>6}/{len(R):<2} {st.median(ts):>9.1f}s {max(ts):>7.0f}s {st.median(nf):>9.0f} {sl:>8.0f}s")
print("successi solo di flag (triviali):", fake if fake else "nessuno")
