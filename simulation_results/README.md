# QCMPS-VQE simulation results

All runs were done on UCloud with `qcmps_sweeps.py` in `exact` mode
(statevector of the circuit with a fresh qubit per orbital, equivalent to the
paper's measure-and-reset circuit), with the circuit of Fan et al. (Fig. 4) in
its LU and AU variants and the L-BFGS-B optimizer with the exact gradient.

Each run folder has:
- `results/`: the JSON files with all the data (redraw the figures with
  `python qcmps_sweeps.py --replot --results-dir <folder>/results --plots-dir <folder>/plots`);
- `plots/`: the figures (`vqe_results_*`, `vqe_layers_*`, `vqe_optimizers_*`, circuits);
- `logs/`: the output of each process.

| Folder | Models | Start | Seeds | D | Layers |
|---|---|---|---|---|---|
| `1_random_start_8_models/` | tfim, mixed_field_ising, heisenberg_xxz, j1j2_heisenberg, fermi_hubbard, h2, h2_stretched, h4 | random | 3 | 2–16 (LU), 2–8 (AU) | 1–3 |
| `2_dmrg_start_8_models/` | the same 8 | DMRG (`--init dmrg`) | 1 | 2–16 | 1–3 |
| `3_molecules/` | h2_631g, h2o_631g (random and DMRG), h6 (DMRG only) | see file name | 3 (random), 1 (DMRG) | 2–16 (h6: 2–8) | 1–3 |
| `comparisons/` | random vs DMRG figures (`compare_inits.py`): `compare_init_*` for the 8 models, `compare_molecules_*` for the molecules, and `compare_molecules_d_needed.png` (error vs D of the four molecules, DMRG start) | | | | |
| `4_noise_ion_trap/` | tfim, h2, h2o_631g | saved DMRG-start parameters, not re-optimized, evaluated with `qcmps_noise.py` on a generic trapped-ion model: 8192 shots per group, measure + reset circuit, 1 rzz per controlled-U (`_2rzz` = 2, for tfim and h2); h2o and h2 also post-selected on the electron number | 1 | tfim, h2o 2-8; h2 2-4 | 2 |

File names: `<type>_<model>_<LU|AU>_<optimizer>_exact[_init-dmrg]`.
Without `_init-dmrg` = random start.

## Notes

- `1_random_start_8_models`: the "best possible MPS (DMRG)" reference lines
  were recomputed after the run (`--refresh-dmrg`), because the first version
  of the DMRG reference stopped above the optimum for small D. The VQE values
  did not change.
- `3_molecules`: h2_631g and h2o_631g are the systems of MQS's TN-VQE campaign
  in qpubench (6-31G; water with a CAS(4,4) active space), 8 qubits each. h6 is
  the H6 chain in STO-3G, 12 qubits; run without D = 16 and without the
  optimizer comparison, because of the cost. The logs of this run were not
  downloaded.
- Errors below 1e-10 are exact up to numerical noise; in the comparison
  figures they are drawn as triangles on an "exact" row at the bottom of the axis.
- The chemical-accuracy line (1.6 mHa) is off; set `SHOW_CHEM_ACC = True` in
  `qcmps_sweeps.py` and redraw to show it in the molecule plots.
