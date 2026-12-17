# QuTOHack 2026: IQM challenge "Witness My Entanglement!" (team 07)

Our team's submission to the IQM challenge at QuTOHack 2026 (Politecnico di Torino). We prepared
and certified multipartite entangled states (GHZ, W, graph and cluster states) on real IQM quantum
computers: Lagrange Spark (5 qubits) for Part 1, and IQM Resonance Garnet (20 qubits) and Emerald
(54 qubits) for Part 2, with entanglement witnesses and Mermin / Svetlichny inequalities.

Notebooks keep their outputs: they are the evidence of the hardware runs.

## Repository layout

```
part1_spark/        Part 1: Lagrange Spark, 5-qubit star
part2_resonance/    Part 2: IQM Resonance (Garnet, Emerald)
```

Rules followed everywhere: no post-selection or heralding, the raw result is always reported,
readout-error mitigation (REM) only in separate "processed" rows with the readout calibration measured
in the same job, at least 10 independent runs, error bar = standard deviation over runs,
margin = (result - threshold) / error bar.

## part1_spark/  (Part 1, Lagrange Spark, 5-qubit star)

| File | What it does | Hardware runs (results/) |
|---|---|---|
| part1_spark.ipynb | GHZ, star graph, linear cluster, orthogonal GHZ variants, negative controls | spark-20261212-213228 (main run, DD off), spark-20261212-211218 (repeat session), spark-dd-20261212-214802 (DD on, for the DD test) |
| part1_level45.ipynb + level45.py | Level 4: W state (fidelity witness + Huber criterion, fake-W control). Level 5: Mermin inequality, measured main error source. Writes the final Part 1 table | level45-spark-20261213-000042 |
| part1_svetlichny.ipynb | Level 5 bonus: Svetlichny inequality, appended to the final table | level45-spark-20261213-004921 |
| jumeau_spark.py | Digital twin of the Spark (noise model from the 12/12 calibration), used for free dry runs and predictions (BACKEND = "jumeau") | none |
| results/part1_table_final.csv | **Part 1 submission table** (30 rows) | |

## part2_resonance/  (Part 2, IQM Resonance: Garnet 20 qubits, Emerald 54 qubits)

| File | What it does | Hardware runs (results_part2/) |
|---|---|---|
| project.ipynb | Complete pipeline (Part 1 and Part 2 code); saved outputs show a free simulation (garnet_aer) | none |
| project_garnet.ipynb | Garnet, 12 qubits: 4 orthogonal GHZ, linear / 2D / tree / ring graph states and Z^a variants, negative controls | resonance-garnet-flex-N12-20261213-022647 |
| project_garnet_N14.ipynb | Garnet, 14 qubits: orthogonal GHZ states and control (copy of project_garnet_plus-Copy1.ipynb, renamed) | resonance-garnet-flex-N14-20261213-034222 |
| project_garnet_plus.ipynb | Garnet, 14 to 20 qubits, same code (saved outputs show the last run) | resonance-garnet-flex-N14-20261213-034509, resonance-garnet-scale-N12-20261213-033100, resonance-garnet-scale-N16-20261213-033920, resonance-garnet-flex-N16-20261213-040144, resonance-garnet-flex-N16-20261213-084013 |
| project_emerald_plus.ipynb | Emerald, GHZ-20 and GHZ-24 | resonance-emerald-scale-N24-20261213-083136 |
| project_emerald_N16.ipynb | Emerald, 16 qubits: GHZ (parity + DFE), control, 2D cluster, with readout-aware qubit choice | resonance-emerald-max-N16-20261213-092234 |
| project_emerald_N20.ipynb | Emerald, GHZ-20 and its control, same qubit choice | resonance-emerald-max-N20-20261213-093518 |
| calibration-data-2026-12-12T02_40_03.465115Z.json | Garnet calibration export used by the free garnet_aer simulation mode | |
| results_part2/table_part2_submission.csv | **Part 2 submission table** (81 rows) | |
| results_part2/table_part2_tri.csv | All 93 rows with the decision (submitted or not) and the reason | |
| results_part2/table_part2_final.csv | All 93 rows from the 10 hardware runs (10 runs each) | |

Readout-aware qubit choice (Emerald): qubits whose readout, measured in our own jobs, was poor are excluded
(QB26, QB43, QB35, QB33, QB27, QB45, coupler QB50-QB51). Same machine, same day: GHZ-20 raw 0.470 before, 0.569 after.

## How to run

* Part 1 needs iqm-client[qiskit]==33.0.4 (Spark); the Spark login (lagrangeclient) writes tokens.json, never commit it.
* Part 2 was run with iqm-client 37.1.1; the Resonance token is typed at run time (getpass) and never stored.
* Free dry runs: BACKEND = "jumeau" (Part 1), BACKEND2 = "pauli" or "garnet_aer" (Part 2). Hardware jobs only start with CONFIRM_HARDWARE / CONFIRM_HARDWARE2 = True.

## Presentation

Link to the presentation: https://poce-my.sharepoint.com/:p:/g/personal/francois_martinod_edu_ece_fr/IQDMOPSf2X40TpYNP9qOeu5CAc5-yN_fu9cZ3vs0NLoj7a8?e=NvrI5a

