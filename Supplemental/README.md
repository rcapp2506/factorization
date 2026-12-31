# Supplemental Material

Output records of the simulation campaigns and of the hardware jobs of
"A Benchmark Study of Pauli Correlation Encoding for Semiprime Factorization"
(G. Curato and R. Cappuccio). The same files are deposited on Zenodo, https://doi.org/10.5281/zenodo.25832125,
together with the k=3 budget campaign, and kept in the public repository
https://github.com/rcapp2506/factorization (directory `Supplemental/`), where the
code and the analysis scripts that produce every number of the paper live.

## Simulation campaigns (Magellano cluster, INFN Pisa)

Compressed archives (`tar.xz`). Each expands to
`<campaign>/N<semiprime>/seed_<s>/Resultados/Factorization/k_<k>/Simulation/num_<N>/DIFFERENTIALEVOLUTION/`
with, per run, the JSON record written by the released code
(`Fact_num_<N>_DIFFERENTIALEVOLUTION_<k>.json`: factors, iterations, function
evaluations, elapsed time, final parameters) and the per-generation cost trace
(`..._iter.csv`).

| archive | paper | runs | content |
|---|---|---|---|
| `cesga_k4_it10000.tar.xz` | Table V, serial cost, λ=N | 340 | k=4, 10 000 generations, 14 semiprimes of the original benchmark |
| `cesga_k4_it10000_parallel.tar.xz` | Table V, parallel cost, λ=N | 340 | idem, parallel objective |
| `cesga_k4_it10000_parallel_l10.tar.xz` | Table V, parallel cost, λ=10 | 120 | 26–32 bits only |
| `curato_k3_it3000.tar.xz` | Table VIII | 800 | k=3, 3 000 generations, 40 semiprimes of Curato et al., 20 seeds |

The k=3 budget campaigns of Table VII (`k3_DIFFERENTIALEVOLUTION_it300`,
`k3_DIFFERENTIALEVOLUTION_it3000`; 10 seeds, Aer backend) also store the whole
population cost per generation (7 GB uncompressed) and are deposited on Zenodo only (https://doi.org/10.5281/zenodo.25832125).

## Hardware jobs (IQM Emerald, 29 December 2026)

`hardware_results/iqm/` (Table IX): one JSON per submission with, per run, the
instance, seed, final parameters, physical qubits, transpiled circuit statistics,
measured counts per basis, exact and measured correlators, signs, decoded factors,
job identifiers and the calibration-set identifier; `submitted_jobs.log` lists the
job identifiers. Files `*_aer.json`, `*_sim.json` and `*_dryrun.json` are the
simulator checks and the dry runs (no job submitted).

## Reproducing the tables

From the root of the repository (Python 3.13, NumPy, SciPy), after extracting the
archives into `magellano_results/`:

```
tar -C magellano_results -xJf Supplemental/<campaign>.tar.xz
python magellano_results/_scripts/analyze_cesga.py                                     # Table V
python magellano_results/_scripts/analyze_curato.py                                    # Table VIII
python magellano_results/_scripts/analyze_budget.py k3_DIFFERENTIALEVOLUTION_it3000    # Table VII (Zenodo archive)
python magellano_results/_scripts/stats_tests.py                                       # Fisher and Mann-Whitney tests (Tables VI-VIII)
python magellano_results/_scripts/analyze_hardware.py hardware_results/iqm/*_emerald*.json   # Table IX
```
