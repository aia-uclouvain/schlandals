# Performance reference instances

A handful of instances to time from commit to commit through the Python API (for instance
`python/examples/solve.py`, which prints the time of the search). They are not tests: the numbers
depend on the machine, so only compare runs made on the same one.

| Instance | Why |
| --- | --- |
| `bayesian_networks/insurance_14.cnf` | search with caching (about 3,000 OR nodes) |
| `bayesian_networks/pathfinder_19.cnf` | large input solved by preprocessing: parsing and memory |
| `Hungary.graph`, query `58 61` | probabilistic graph that splits into components (AND nodes) |
| `Serbia.graph`, query `58 61` | probabilistic graph, search with caching (about 50,000 OR nodes) |

`Hungary.graph` and `Serbia.graph` come from the probabilistic graph benchmarks built from Gridkit
(European extract). If you use them, cite:

- W. Medjroubi, U. P. Müller, M. Scharf, C. Matke and D. Kleinhans, "Open data in power grid
  modelling: new approaches towards transparent grid models", Energy Reports, 2017.
- B. Wiegmans, "Gridkit: European and North-American extracts", Zenodo, 2016,
  doi:10.5281/zenodo.47317 (Open Data Commons Open Database License 1.0).
