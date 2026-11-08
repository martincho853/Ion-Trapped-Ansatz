#!/bin/bash
# All the noise runs on the generic trapped-ion model, cheapest first, one at a
# time (Aer already uses every CPU). A run whose JSON already exists is skipped,
# so after a stop just start this script again: only the run in progress is lost.
#
#   nohup bash run_noise_ucloud.sh > logs_noise.txt 2>&1 &
#   tail -f logs_noise.txt
#
# Environment (for tests): OUT = output folder, EXTRA = options added to every run.

OUT="${OUT:-simulation_results/4_noise_ion_trap}"
EXTRA="${EXTRA:-}"
SMALL=simulation_results/2_dmrg_start_8_models/results
export PYTHONUNBUFFERED=1
mkdir -p "$OUT"
failed=0

# run <file name in OUT> <options of qcmps_noise.py>
run() {
    local name=$1
    shift
    if [ -f "$OUT/$name.json" ]; then
        echo "=== skip $name: already done"
        return
    fi
    echo "=== start $name: $(date)"
    if python qcmps_noise.py "$@" --out-dir "$OUT" $EXTRA; then
        echo "=== done $name: $(date)"
    else
        echo "=== FAILED $name: $(date)"
        failed=$((failed + 1))
    fi
}

# Stop here, before any long run, if the environment or the code is wrong
if [ -z "$SKIP_CHECKS" ]; then
    python tests/noise_check.py || { echo "=== checks FAILED, nothing was run"; exit 1; }
fi

# Same options for the fixed-angle runs and for VQE under noise
REOPT="--entanglers LU --bond-dims 2 --layers 2 --scales 1 --reoptimize --maxiter 3000"

# 1. Fermi-Hubbard and Heisenberg: a few groups, about 1 credit each
run noise_fermi_hubbard_layers2       --hamiltonian fermi_hubbard --results-dir $SMALL --bond-dims 2 4 8 --layers 2
run noise_heisenberg_xxz_layers2      --hamiltonian heisenberg_xxz --results-dir $SMALL --bond-dims 2 4 8 --layers 2
run noise_fermi_hubbard_layers1       --hamiltonian fermi_hubbard --results-dir $SMALL --entanglers AU --bond-dims 2 4 8 16 --layers 1
run noise_fermi_hubbard_layers3       --hamiltonian fermi_hubbard --results-dir $SMALL --entanglers LU --bond-dims 4 8 16 --layers 3
run noise_fermi_hubbard_layers2_reopt --hamiltonian fermi_hubbard --results-dir $SMALL $REOPT

# 2. H2O CAS(4,4): 21 groups (the 1 rzz run with 2 layers is already done)
run noise_h2o_631g_layers2            --hamiltonian h2o_631g --bond-dims 2 4 8 --layers 2
run noise_h2o_631g_layers1            --hamiltonian h2o_631g --entanglers AU --bond-dims 2 4 8 --layers 1
run noise_h2o_631g_layers3            --hamiltonian h2o_631g --entanglers LU --bond-dims 4 8 16 --layers 3
run noise_h2o_631g_layers2_2rzz       --hamiltonian h2o_631g --bond-dims 2 4 8 --layers 2 --rzz-per-cu 2
run noise_h2o_631g_layers2_reopt      --hamiltonian h2o_631g $REOPT

# 3. H2/6-31G: 68 groups
run noise_h2_631g_layers2             --hamiltonian h2_631g --bond-dims 2 4 8 --layers 2
run noise_h2_631g_layers1             --hamiltonian h2_631g --entanglers AU --bond-dims 2 4 8 --layers 1
run noise_h2_631g_layers3             --hamiltonian h2_631g --entanglers LU --bond-dims 4 8 16 --layers 3
run noise_h2_631g_layers2_2rzz        --hamiltonian h2_631g --bond-dims 2 4 8 --layers 2 --rzz-per-cu 2

# 4. H4: 68 groups, strong correlation
run noise_h4_layers2                  --hamiltonian h4 --results-dir $SMALL --bond-dims 2 4 8 --layers 2
run noise_h4_layers1                  --hamiltonian h4 --results-dir $SMALL --entanglers AU --bond-dims 2 4 8 --layers 1
run noise_h4_layers3                  --hamiltonian h4 --results-dir $SMALL --entanglers LU --bond-dims 4 8 16 --layers 3
run noise_h4_layers2_2rzz             --hamiltonian h4 --results-dir $SMALL --bond-dims 2 4 8 --layers 2 --rzz-per-cu 2
run noise_h4_layers2_reopt            --hamiltonian h4 --results-dir $SMALL $REOPT

# 5. H6: 68 groups, strong correlation
run noise_h6_layers2                  --hamiltonian h6 --results-dir $SMALL --bond-dims 2 4 8 --layers 2
run noise_h6_layers1                  --hamiltonian h6 --results-dir $SMALL --entanglers AU --bond-dims 2 4 8 --layers 1
run noise_h6_layers3                  --hamiltonian h6 --results-dir $SMALL --entanglers LU --bond-dims 4 8 16 --layers 3
run noise_h6_layers2_2rzz             --hamiltonian h6 --results-dir $SMALL --bond-dims 2 4 8 --layers 2 --rzz-per-cu 2
run noise_h6_layers2_reopt            --hamiltonian h6 --results-dir $SMALL $REOPT



echo "=== finished: $failed failed: $(date)"
