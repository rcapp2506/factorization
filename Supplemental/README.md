# Run records of the paper

Compressed archives (`tar.xz`) of the output records of the simulation campaigns
run on the Magellano cluster (INFN Pisa). Each archive expands to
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
population cost per generation and are too large for the repository: they are
attached as release assets to the tag cited in the paper.

To reproduce the tables, extract the archives into `magellano_results/` and run,
from the repository root (see `magellano_results/_scripts/`):

```
tar -C magellano_results -xJf Supplemental/<campaign>.tar.xz
python magellano_results/_scripts/analyze_cesga.py            # Table V
python magellano_results/_scripts/analyze_curato.py           # Table VIII
python magellano_results/_scripts/analyze_budget.py k3_DIFFERENTIALEVOLUTION_it3000   # Table VII
python magellano_results/_scripts/stats_tests.py              # Fisher and Mann-Whitney tests (Tables VI-VIII)
```

Hardware records (IQM Emerald) are in `hardware_results/iqm/`.
