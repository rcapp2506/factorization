"""Sonda READ-ONLY di IQM Resonance: non sottomette job, non consuma crediti.

Legge il token da IQM_TOKEN, si collega al computer scelto e stampa qubit,
connettivita', gate nativi e le metriche di calibrazione correnti (fedelta'
CZ e readout, T1/T2) del set di calibrazione in uso.

Uso:  conda run -n iqm python magellano_results/_scripts/iqm_probe.py [garnet|emerald]
"""
import json
import os
import sys

from iqm.qiskit_iqm import IQMProvider

name = sys.argv[1] if len(sys.argv) > 1 else "garnet"
assert os.environ.get("IQM_TOKEN"), "IQM_TOKEN non definito"

backend = None
for kw in (dict(url="https://resonance.iqm.tech", quantum_computer=name),
           dict(url=f"https://cocos.resonance.meetiqm.com/{name}")):
    try:
        backend = IQMProvider(**kw).get_backend()
        print("connessione ok:", kw)
        break
    except Exception as e:  # noqa: BLE001
        print(f"{kw}: {type(e).__name__}: {str(e)[:300]}")
assert backend is not None, "nessun URL ha risposto"

print("backend:", backend.name, "| qubit:", backend.num_qubits)
print("gate nativi:", backend.operation_names)
edges = sorted(backend.coupling_map.get_edges())
print("coupling map:", len(edges), "archi:", edges)
client = backend.client
dqa = client.get_dynamic_quantum_architecture()
print("calibration_set_id:", dqa.calibration_set_id)
cz_loci = dqa.gates["cz"].implementations[dqa.gates["cz"].default_implementation].loci
print("CZ calibrate:", len(cz_loci), "coppie")

for attr, args in (("get_quality_metric_set", (dqa.calibration_set_id,)), ("get_quality_metric_set", ()),
                   ("get_calibration_set", (dqa.calibration_set_id,))):
    fn = getattr(client, attr, None)
    if fn is None:
        continue
    try:
        res = fn(*args)
        d = res.model_dump(mode="json") if hasattr(res, "model_dump") else res
        txt = json.dumps(d, default=str)
        print(f"\n== {attr}{args}: {len(txt)} char; chiavi: {list(d)[:12] if isinstance(d, dict) else type(d)} ==")
        # stampa compatta delle metriche piu' utili
        metrics = d.get("metrics", d) if isinstance(d, dict) else {}
        keys = [k for k in metrics if any(s in k for s in ("fidelity", "t1", "t2", "cz", "readout", "measure"))]
        for k in sorted(keys)[:80]:
            v = metrics[k]
            print(f"  {k}: {str(v)[:160]}")
        break
    except Exception as e:  # noqa: BLE001
        print(f"\n== {attr}{args}: errore {type(e).__name__}: {str(e)[:300]}")
