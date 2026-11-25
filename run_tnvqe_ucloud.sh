#!/bin/bash
# TN-VQE sweeps (qcmps_tnvqe.py, exact statevector + exact joint gradient):
# for every model, the energy error vs the number of classical TN layers, one
# line per bond dimension D, cheapest first, one at a time. A sweep whose JSON
# already exists is skipped; a stopped sweep resumes from its .partial file,
# so after a stop just start this script again.
#
#   pip install -r requirements.txt          # quimb for the DMRG reference lines
#   nohup bash run_tnvqe_ucloud.sh > logs_tnvqe.txt 2>&1 &
#   tail -f logs_tnvqe.txt
#
# Environment: OUT = output folder, EXTRA = options added to every run,
# SKIP_CHECKS = 1 to skip tests/tnvqe_check.py.

OUT="${OUT:-simulation_results/6_tnvqe}"
EXTRA="${EXTRA:-}"
export PYTHONUNBUFFERED=1
mkdir -p "$OUT"
failed=0

# run <file name in OUT> <options of qcmps_tnvqe.py>
run() {
    local name=$1
    shift
    if [ -f "$OUT/$name.json" ]; then
        echo "=== skip $name: already done"
        return
    fi
    echo "=== start $name: $(date)"
    if python qcmps_tnvqe.py "$@" --name "$name" --out-dir "$OUT" $EXTRA; then
        echo "=== done $name: $(date)"
    else
        echo "=== FAILED $name: $(date)"
        failed=$((failed + 1))
    fi
}

# Stop here, before any long run, if the environment or the code is wrong
if [ -z "$SKIP_CHECKS" ]; then
    python tests/tnvqe_check.py || { echo "=== checks FAILED, nothing was run"; exit 1; }
fi

# Same sweep for every model: QCMPS with 2 layers (LU), D = 2 4 8, TN layers 0-3.
# TN layer 0 = the plain QCMPS; every deeper TN starts from the previous optimum.
SWEEP="--layers 2 --entangler LU --bond-dims 2 4 8 --tn-layers 0 1 2 3 --n-seeds 2 --maxiter 3000"

# 1. Spin chains, 8 sites (8 + 3 qubits at D = 8)
run tnvqe_tfim_n8                 --hamiltonian tfim              --n-orb 8 $SWEEP
run tnvqe_mixed_field_ising_n8    --hamiltonian mixed_field_ising --n-orb 8 $SWEEP
run tnvqe_heisenberg_xxz_n8       --hamiltonian heisenberg_xxz    --n-orb 8 $SWEEP
run tnvqe_j1j2_heisenberg_n8      --hamiltonian j1j2_heisenberg   --n-orb 8 $SWEEP

# 2. The cheaper TN gate (Rz x Rz + CU, 5 instead of 9 parameters per gate)
run tnvqe_tfim_n8_1param          --hamiltonian tfim              --n-orb 8 $SWEEP --tn-gate 1param
run tnvqe_heisenberg_xxz_n8_1param --hamiltonian heisenberg_xxz   --n-orb 8 $SWEEP --tn-gate 1param

# 3. Fermionic models, 8 spin orbitals (particle-number penalty, as in the QCMPS runs)
run tnvqe_fermi_hubbard_n8        --hamiltonian fermi_hubbard     --n-orb 8 $SWEEP
run tnvqe_h4                      --hamiltonian h4                          $SWEEP
run tnvqe_h2_631g                 --hamiltonian h2_631g                     $SWEEP
run tnvqe_h2o_631g                --hamiltonian h2o_631g                    $SWEEP

# 4. DMRG start for the QCMPS (needs quimb), then the TN on top
run tnvqe_h4_dmrg                 --hamiltonian h4                          $SWEEP --init dmrg --n-seeds 1
run tnvqe_h2o_631g_dmrg           --hamiltonian h2o_631g                    $SWEEP --init dmrg --n-seeds 1

# 5. Larger chains, 12 sites (12 + 2 qubits at D = 4): the TN light cone no
#    longer covers the whole chain after 2-3 layers
run tnvqe_tfim_n12                --hamiltonian tfim              --n-orb 12 --layers 2 --entangler LU \
                                  --bond-dims 2 4 --tn-layers 0 1 2 3 --n-seeds 2 --maxiter 3000
run tnvqe_heisenberg_xxz_n12      --hamiltonian heisenberg_xxz    --n-orb 12 --layers 2 --entangler LU \
                                  --bond-dims 2 4 --tn-layers 0 1 2 3 --n-seeds 2 --maxiter 3000

echo "=== finished: $failed failed: $(date)"
