#!/bin/bash
# All the noise runs on the generic superconducting model (IQM Star type, like VLQ),
# cheapest first, one at a time (Aer already uses every CPU). A run whose JSON already
# exists is skipped, so after a stop just start this script again: only the run in
# progress is lost.
#
#   nohup bash run_noise_vlq.sh > logs_noise_vlq.txt 2>&1 &
#   tail -f logs_noise_vlq.txt
#
# Environment (for tests): OUT = output folder, EXTRA = options added to every run
# (e.g. EXTRA="--device t1=80e-6 t2=60e-6"; then also change OUT, or the runs are
# skipped because the file names already exist).

OUT="${OUT:-simulation_results/4_noise_superconducting}"
EXTRA="${EXTRA:-}"
SMALL=simulation_results/2_dmrg_start_8_models/results
export PYTHONUNBUFFERED=1
mkdir -p "$OUT"
failed=0

# run <file name in OUT> <options of qcmps_noise_vlq.py>
# The name must be what qcmps_noise_vlq.py writes: noise_sc_<hamiltonian>_layers<L>[_reopt]
run() {
    local name=$1
    shift
    if [ -f "$OUT/$name.json" ]; then
        echo "=== skip $name: already done"
        return
    fi
    echo "=== start $name: $(date)"
    if python qcmps_noise_vlq.py "$@" --out-dir "$OUT" $EXTRA; then
        echo "=== done $name: $(date)"
    else
        echo "=== FAILED $name: $(date)"
        failed=$((failed + 1))
    fi
}

# Stop here, before any long run, if the environment or the code is wrong
if [ -z "$SKIP_CHECKS" ]; then
    python tests/noise_check.py || { echo "=== checks FAILED, nothing was run"; exit 1; }
    python -c "import qcmps_noise_vlq" || { echo "=== qcmps_noise_vlq.py does not import, nothing was run"; exit 1; }
    python qcmps_noise_vlq.py --smoke || { echo "=== smoke run FAILED, nothing was run"; exit 1; }
fi

# Same options for the fixed-angle runs and for VQE under noise
REOPT="--entanglers LU --bond-dims 2 --layers 2 --scales 1 --reoptimize --maxiter 3000"

# 1. Fermi-Hubbard and Heisenberg: a few groups
run noise_sc_fermi_hubbard_layers2       --hamiltonian fermi_hubbard --results-dir $SMALL --bond-dims 2 4 8 --layers 2
run noise_sc_heisenberg_xxz_layers2      --hamiltonian heisenberg_xxz --results-dir $SMALL --bond-dims 2 4 8 --layers 2
run noise_sc_fermi_hubbard_layers1       --hamiltonian fermi_hubbard --results-dir $SMALL --entanglers AU --bond-dims 2 4 8 16 --layers 1
run noise_sc_fermi_hubbard_layers3       --hamiltonian fermi_hubbard --results-dir $SMALL --entanglers LU --bond-dims 4 8 16 --layers 3
run noise_sc_fermi_hubbard_layers2_reopt --hamiltonian fermi_hubbard --results-dir $SMALL $REOPT

# 2. H2O CAS(4,4): 21 groups
run noise_sc_h2o_631g_layers2            --hamiltonian h2o_631g --bond-dims 2 4 8 --layers 2
run noise_sc_h2o_631g_layers1            --hamiltonian h2o_631g --entanglers AU --bond-dims 2 4 8 --layers 1
run noise_sc_h2o_631g_layers3            --hamiltonian h2o_631g --entanglers LU --bond-dims 4 8 16 --layers 3
run noise_sc_h2o_631g_layers2_reopt      --hamiltonian h2o_631g $REOPT

# 3. H2/6-31G: 68 groups
run noise_sc_h2_631g_layers2             --hamiltonian h2_631g --bond-dims 2 4 8 --layers 2
run noise_sc_h2_631g_layers1             --hamiltonian h2_631g --entanglers AU --bond-dims 2 4 8 --layers 1
run noise_sc_h2_631g_layers3             --hamiltonian h2_631g --entanglers LU --bond-dims 4 8 16 --layers 3

# 4. H4: 68 groups, strong correlation
run noise_sc_h4_layers2                  --hamiltonian h4 --results-dir $SMALL --bond-dims 2 4 8 --layers 2
run noise_sc_h4_layers1                  --hamiltonian h4 --results-dir $SMALL --entanglers AU --bond-dims 2 4 8 --layers 1
run noise_sc_h4_layers3                  --hamiltonian h4 --results-dir $SMALL --entanglers LU --bond-dims 4 8 16 --layers 3
run noise_sc_h4_layers2_reopt            --hamiltonian h4 --results-dir $SMALL $REOPT

echo "=== finished: $failed failed: $(date)"