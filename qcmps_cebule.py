"""
Run the QCMPS ansatz inside MQS Cebule's TN-VQE (task TN_QC_OPT).

TN_QC_OPT accepts its circuit as a parameterized OpenQASM 3.0 program
(`qasm_ansatz`, free `input float` angles = phi) and optimizes it jointly
with MQS's own tensor network U(theta). Field names and behaviour follow
qpubench's mirror of the task (src/qpubench/schemas/mirrors/mqsdk_cebule.py
in github.com/MQSdk/qpubench) and the notebook 8_TN_VQE_task_Cebule.ipynb.

What is sent
------------
* The circuit: qcmps_core.build_ansatz (fresh qubit per orbital, no reset;
  Cebule measures at the end, so the measure + reset circuit cannot be
  sent; both prepare the same state), on ONE register q[0..n_aux+n_orb-1]
  (aux = 0..n_aux-1, orbital k = n_aux + k, Qiskit order, as Cebule
  expects), rewritten in ry / rz / cx. Its parameters are declared in the
  same order as build_ansatz's theta, so phi_init = our angle vector.
* The Hamiltonian: the model on the orbital qubits of that register
  (get_model's H_full), as "X0 Z3"-style strings. The identity term is not
  sent; it is kept as `energy_offset` and added back when comparing.
* tn_ansatz: default "givens". The notebook's three_para_tn=true means
  "rotation_3param", which per qpubench cannot entangle (it only rotates
  each qubit's basis) and is therefore redundant with the last U layer of
  every QCMPS block. Cebule builds the network over the whole register, so
  it also acts on the aux qubits: still a variational upper bound, but not
  exactly qcmps_tnvqe's TN-on-orbitals model.

Workflow
--------
    python qcmps_cebule.py build  --hamiltonian tfim --n-orb 3 --n-aux 1 --n-layers 1 \
                                  --n-layers-tn 1 --init qcmps
    python qcmps_cebule.py submit simulation_results/5_cebule_tnvqe/<run>   # uses your account
    python qcmps_cebule.py fetch  simulation_results/5_cebule_tnvqe/<run>

`build` is offline: it writes input.json (what is sent), ansatz.qasm and
reference.json (exact energy, our QCMPS energy, and the energy at phi_init
with the TN at the identity, which must equal Cebule's first cost value
cost_history[0] when the circuit and qubit order were read correctly).
`submit` / `fetch` need `pip install mqsdk python-dotenv` (dotenv optional)
and CEBULE_EMAIL / CEBULE_PASSWORD (or EMAIL / PASSWORD, as in the
notebook) in the environment or in a .env file next to this script.
"""

import argparse
import hashlib
import gzip
import json
import os
import pathlib
import time

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, qasm3
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp

from qcmps_core import (_pauli_chars, build_ansatz, get_model, ground_energy,
                        make_energy_and_grad_fn, run_experiment)

HERE = pathlib.Path(__file__).resolve().parent
OUT_DIR = HERE / "simulation_results" / "5_cebule_tnvqe"

# params per network node and whether the family entangles (qpubench TN_ANSATZ_PROPERTIES)
# weight of the Z term that names each aux qubit in the Hamiltonian (see build_run):
# above OpenFermion's 1e-8 compression tolerance, far below the errors compared
AUX_WEIGHT = 1e-6

TN_ANSATZE = {"rotation_1param": (1, False), "rotation_3param": (3, False),
              "givens": (1, True), "number_preserving": (5, True)}


# ----------------------------------------------------------------------------
# Circuit -> OpenQASM 3
# ----------------------------------------------------------------------------
def _u(qc, th, ph, la, q):
    """U(th, ph, la) = Rz(ph) Ry(th) Rz(la) up to a global phase."""
    qc.rz(la, q)
    qc.ry(th, q)
    qc.rz(ph, q)


def _cu(qc, th, ph, la, c, t):
    """
    Controlled-U(th, ph, la) (gamma = 0) in ry / rz / cx, up to a global phase:
    A X B X C on the target with A = Rz(ph) Ry(th/2), B = Ry(-th/2) Rz(-(ph+la)/2),
    C = Rz((la-ph)/2), and the phase e^{i(ph+la)/2} of U as Rz((ph+la)/2) on the control.
    """
    qc.rz((la - ph) / 2, t)
    qc.cx(c, t)
    qc.rz(-(ph + la) / 2, t)
    qc.ry(-th / 2, t)
    qc.cx(c, t)
    qc.ry(th / 2, t)
    qc.rz(ph, t)
    qc.rz((ph + la) / 2, c)


def qcmps_flat_circuit(n_orb: int, n_aux: int, n_layers: int, entangler: str = "LU"):
    """build_ansatz on a single register q, in ry / rz / cx. Returns (qc, theta)."""
    src, theta = build_ansatz(n_orb, n_aux, n_layers, entangler)
    q = QuantumRegister(n_aux + n_orb, "q")
    qc = QuantumCircuit(q)
    for inst in src.data:
        op, idx = inst.operation, [src.find_bit(b).index for b in inst.qubits]
        if op.name == "u":
            _u(qc, *op.params, q[idx[0]])
        elif op.name == "cu":
            th, ph, la, ga = op.params
            assert float(ga) == 0.0, "the QCMPS controlled-U has gamma = 0"
            _cu(qc, th, ph, la, q[idx[0]], q[idx[1]])
        else:
            raise ValueError(f"unexpected gate {op.name}")
    # Cebule binds phi_init to the parameters sorted by NAME (t_0, t_1, t_10, ...),
    # so rename theta[i] -> p00000, p00001, ...: name order = theta order
    width = max(5, len(str(len(theta))))
    names = [Parameter(f"p{i:0{width}d}") for i in range(len(theta))]
    qc.assign_parameters(dict(zip(theta, names)), inplace=True)
    return qc, names


def qcmps_qasm(n_orb: int, n_aux: int, n_layers: int, entangler: str = "LU") -> str:
    """
    The QCMPS circuit as OpenQASM 3.0 with free `input float` angles p00000,
    p00001, ... in the order of build_ansatz's theta. Cebule binds phi_init in
    the parameters' name order, which the zero padding makes the same order
    (checked), so phi_init = our x.
    """
    qc, theta = qcmps_flat_circuit(n_orb, n_aux, n_layers, entangler)
    text = qasm3.dumps(qc)
    declared = [line.split()[-1].rstrip(";") for line in text.splitlines()
                if line.startswith("input float")]
    expected = [x.name for x in theta]
    if declared != expected or declared != sorted(declared):
        raise RuntimeError("QASM parameters must be declared in theta order, "
                           "and that order must also be their sorted-by-name order")
    return text


# ----------------------------------------------------------------------------
# Hamiltonian -> Cebule operator strings
# ----------------------------------------------------------------------------
def to_cebule_operators(H):
    """SparsePauliOp -> (coefficients, ["X0 Z3", ...], identity offset)."""
    coeffs, ops, offset = [], [], 0.0
    for pauli, c in zip(H.paulis, H.coeffs):
        if abs(c.imag) > 1e-12:
            raise ValueError(f"complex coefficient {c} for {pauli}")
        tokens = [f"{p}{i}" for i, p in enumerate(_pauli_chars(pauli)) if p != "I"]
        if tokens:
            ops.append(" ".join(tokens))
            coeffs.append(float(c.real))
        else:
            offset += float(c.real)
    return coeffs, ops, offset


def tn_theta_count(n_qubits: int, n_layers_tn: int, tn_ansatz: str) -> int:
    """Cebule's network: one even row + n_layers x (odd, even) rows of pair gates."""
    nodes = n_qubits // 2 + n_layers_tn * ((n_qubits - 1) // 2 + n_qubits // 2)
    return nodes * TN_ANSATZE[tn_ansatz][0]


# ----------------------------------------------------------------------------
# Build the task input (offline)
# ----------------------------------------------------------------------------
def build_run(hamiltonian: str, n_orb: int, n_aux: int, n_layers: int, n_layers_tn: int,
              entangler: str = "LU", tn_ansatz: str = "givens",
              optimization_mode: str = "both", init: str = "qcmps", seed: int = 0,
              n_iterations: int | None = None, opt_method: str = "COBYLA",
              opt_options: dict | None = None, backend: str = "default.qubit",
              n_shots: int | None = None, measurement_method: str = "pauli",
              conv_tol: float = 1e-6, model_params: dict | None = None,
              particle_penalty: float | None = None, n_seeds: int = 3, tag: str | None = None):
    """
    Returns (payload, reference, qasm). payload = the TN_QC_OPT input
    (key spelling of the notebook), reference = what to compare against.
    init: "qcmps" (optimize the QCMPS locally first, exact gradient, best of
    n_seeds random starts),
    "dmrg" (circuit fitted to the best MPS, needs quimb), "random".
    """
    if tn_ansatz not in TN_ANSATZE:
        raise ValueError(f"tn_ansatz must be one of {list(TN_ANSATZE)}")
    if not TN_ANSATZE[tn_ansatz][1] and n_layers_tn > 0:
        print(f"warning: {tn_ansatz} does not entangle; it cannot improve a QCMPS")

    model = get_model(hamiltonian, n_orb, n_aux, model_params, particle_penalty)
    n_el = model["n_electrons"] if model["penalty"] > 0 else None
    exact = ground_energy(model["H_small"], n_el)
    coeffs, ops, offset = to_cebule_operators(model["H_full"])
    # Cebule takes the register size from the distinct qubits the Hamiltonian
    # mentions, and drops zero-weight terms first. H never acts on the aux
    # qubits, so each gets a Z term of weight AUX_WEIGHT ("n_qubits does not
    # match with given QASM parametarized circuit" otherwise). It shifts the
    # energy by at most n_aux * AUX_WEIGHT; the expected first cost includes it.
    used = {int(tok[1:]) for op in ops for tok in op.split()}
    padded = [q for q in range(n_aux + n_orb) if q not in used]
    for q in padded:
        ops.append(f"Z{q}")
        coeffs.append(AUX_WEIGHT)
    qasm = qcmps_qasm(n_orb, n_aux, n_layers, entangler)

    qc, theta = build_ansatz(n_orb, n_aux, n_layers, entangler)
    f = make_energy_and_grad_fn(qc, theta, model["H_small"], n_spectator=n_aux)
    pad_energy = lambda x: 0.0                                  # noqa: E731
    if padded:
        H_pad = SparsePauliOp.from_sparse_list(
            [("Z", [q], AUX_WEIGHT) for q in padded], num_qubits=n_aux + n_orb)
        pad_energy = make_energy_and_grad_fn(qc, theta, H_pad).energy
    qcmps_energy = None
    reference_state = None
    if init == "qcmps":
        r = run_experiment(n_orb, n_aux, n_layers, entangler, seed=seed, n_seeds=n_seeds,
                           hamiltonian=hamiltonian,
                           model_params=model_params, particle_penalty=particle_penalty,
                           verbose=False)
        phi, qcmps_energy = np.asarray(r["params"]), r["vqe_energy"]
    elif init == "dmrg":
        from qcmps_init import dmrg_initial_params
        phi, _ = dmrg_initial_params(model["H_small"], n_orb, n_aux, n_layers, entangler)
    elif init == "reference":
        # the lowest-energy computational basis state (with the right electron
        # number for fermionic models; Hartree-Fock for the molecules), written
        # into the QCMPS: the classical-only floor of TN-VQE in network mode
        from qcmps_init import fit_circuit
        diagonal = model["H_small"].to_matrix(sparse=True).diagonal().real
        allowed = np.ones(2 ** n_orb, dtype=bool)
        if model["n_electrons"] is not None:
            ones = np.array([bin(i).count("1") for i in range(2 ** n_orb)])
            allowed = ones == model["n_electrons"]
        index = int(np.flatnonzero(allowed)[np.argmin(diagonal[allowed])])
        psi_ref = np.zeros(2 ** n_orb)
        psi_ref[index] = 1.0
        phi, _, fit_fidelity = fit_circuit(psi_ref, n_orb, n_aux, n_layers, entangler)
        reference_state = {"index": index, "bits_orbital_k": format(index, f"0{n_orb}b")[::-1],
                           "diagonal_energy": float(diagonal[index]),
                           "fit_fidelity": float(fit_fidelity)}
    elif init == "random":
        phi = np.random.default_rng(seed).normal(scale=0.5, size=len(theta))
    else:
        raise ValueError(f"init must be 'qcmps', 'dmrg', 'reference' or 'random' (got {init!r})")

    n_qubits = n_aux + n_orb
    n_theta = tn_theta_count(n_qubits, n_layers_tn, tn_ansatz)
    varied = {"both": len(theta) + n_theta, "circuit": len(theta),
              "network": n_theta}[optimization_mode]
    if n_iterations is None:
        n_iterations = 10 * varied
    if opt_method == "COBYLA" and n_iterations < varied + 2:
        raise ValueError(f"COBYLA needs n_iterations >= {varied + 2} "
                         f"({varied} varied parameters); got {n_iterations}")

    payload = {
        "H_coeff_values": coeffs,
        "H_operators": ops,
        "n_iterations": n_iterations,
        "n_layers_network": n_layers_tn,
        "n_layers_circuit": 1,            # the QASM is the whole circuit
        "qasm_ansatz": qasm,
        "tn_ansatz": tn_ansatz,
        "phi_init": [float(v) for v in phi],
        # theta_init left out: Cebule then starts the network at all zeros
        "conv_tol": conv_tol,
        "opt_method": opt_method,
        "optimization_mode": optimization_mode,
        "measurement_method": measurement_method,
        "backend": backend,
    }
    if n_shots is not None:
        payload["n_shots"] = n_shots
    if opt_options:
        payload["opt_options"] = opt_options

    reference = {
        "hamiltonian": hamiltonian, "model_params": model["params"],
        "n_orb": n_orb, "n_aux": n_aux, "n_layers": n_layers, "entangler": entangler,
        "bond_dim": 2 ** n_aux, "n_qubits": n_qubits, "n_layers_tn": n_layers_tn,
        "tn_ansatz": tn_ansatz, "optimization_mode": optimization_mode, "init": init,
        "seed": seed, "n_phi": len(theta), "n_theta": n_theta,
        "reference_state": reference_state,
        "energy_offset": offset,
        "exact_energy": exact,
        "qcmps_energy": qcmps_energy,
        # what Cebule should report as cost_history[0] (theta = 0, without the offset)
        "energy_at_phi_init": f.energy(phi),
        "expected_first_cost": f.energy(phi) - offset + pad_energy(phi),
        "aux_terms": [f"Z{q}" for q in padded], "aux_weight": AUX_WEIGHT,
        "opt_method": opt_method, "opt_options": opt_options or {},
        "backend": backend, "n_shots": n_shots, "measurement_method": measurement_method,
        "n_iterations": n_iterations, "n_iterations_default": 10 * varied, "tag": tag,
        "qasm_sha256": hashlib.sha256(qasm.encode()).hexdigest(),
    }
    return payload, reference, qasm


def run_name(ref) -> str:
    name = (f"{ref['hamiltonian']}_n{ref['n_orb']}_aux{ref['n_aux']}_L{ref['n_layers']}"
            f"_{ref['entangler']}_tn{ref['n_layers_tn']}-{ref['tn_ansatz']}"
            f"_{ref['optimization_mode']}_init-{ref['init']}")
    if ref.get("opt_method", "COBYLA") != "COBYLA":
        name += f"_{ref['opt_method']}"
    if ref.get("opt_options"):
        name += "_" + "_".join(f"{k}{v}" for k, v in sorted(ref["opt_options"].items()))
    if ref.get("backend", "default.qubit") != "default.qubit":
        name += f"_{ref['backend']}"
    if ref.get("n_shots"):
        name += f"_shots{ref['n_shots']}"
    # the settings below were added to the name later (2026-11-28): older run
    # folders do not carry them, even when their values differ from the default
    if ref.get("measurement_method", "pauli") != "pauli":
        name += f"_{ref['measurement_method']}"
    if ref.get("init") != "dmrg" and ref.get("seed", 0) != 0:
        name += f"_seed{ref['seed']}"
    if "n_iterations" in ref and ref["n_iterations"] != ref.get("n_iterations_default"):
        name += f"_it{ref['n_iterations']}"
    if ref.get("tag"):
        name += f"_{ref['tag']}"
    return name


def write_run(payload, reference, qasm, out_dir=OUT_DIR) -> pathlib.Path:
    d = pathlib.Path(out_dir) / run_name(reference)
    if d.exists():                      # never overwrite a run that may hold results
        raise SystemExit(f"{d} exists already; change a setting or move it first")
    d.mkdir(parents=True)
    (d / "input.json").write_text(json.dumps(payload, indent=1))
    (d / "reference.json").write_text(json.dumps(reference, indent=1))
    (d / "ansatz.qasm").write_text(qasm)
    return d


# ----------------------------------------------------------------------------
# Cebule session (needs your account)
# ----------------------------------------------------------------------------
def _session():
    import mqsdk
    try:
        from dotenv import load_dotenv
        load_dotenv(HERE / ".env", override=False)
        load_dotenv(override=False)
    except ImportError:
        pass
    email = os.environ.get("CEBULE_EMAIL") or os.environ.get("EMAIL")
    password = os.environ.get("CEBULE_PASSWORD") or os.environ.get("PASSWORD")
    if not (email and password):
        raise RuntimeError("set CEBULE_EMAIL and CEBULE_PASSWORD (or EMAIL / PASSWORD) "
                           f"in the environment or in {HERE / '.env'}")
    return mqsdk.Cebule(email, password)


def submit(run_dir, wait: bool = False, notify_minutes: int | None = None):
    from mqsdk.core.cebule import TaskType
    run_dir = pathlib.Path(run_dir)
    payload = json.loads((run_dir / "input.json").read_text())
    session = _session()
    # notify_minutes: Cebule's notification_minutes_threshold, "minutes before
    # expected completion when a notification should be sent" (mqsdk docstring)
    extra = {} if notify_minutes is None else {"notification_minutes_threshold": notify_minutes}
    task = session.cebule.create_task(run_dir.name, TaskType.TN_QC_OPT, json.dumps(payload),
                                      max_processors=1, **extra)
    info = {"task_id": str(task.id), "submitted": time.strftime("%Y-%m-%d %H:%M:%S")}
    if notify_minutes is not None:
        info["notification_minutes_threshold"] = notify_minutes
    (run_dir / "task.json").write_text(json.dumps(info, indent=1))
    print(f"submitted {run_dir.name}: task {task.id}")
    if wait:
        session.cebule.wait_for_result(task.id, "result")
        fetch(run_dir, session)


def fetch(run_dir, session=None):
    run_dir = pathlib.Path(run_dir)
    task_id = json.loads((run_dir / "task.json").read_text())["task_id"]
    session = session or _session()
    result = session.cebule.get_result(task_id, "result")
    text = json.dumps(result, indent=1, default=str)
    (run_dir / "result.json").write_text(text)
    # compressed copy for git (results reach ~120 MB; GitHub refuses files over 100 MB)
    with gzip.open(run_dir / "result.json.gz", "wt") as f:
        f.write(text)
    compare(run_dir)


def load_result(run_dir):
    """result.json, or its compressed copy result.json.gz (what git holds)."""
    run_dir = pathlib.Path(run_dir)
    if (run_dir / "result.json").exists():
        return json.loads((run_dir / "result.json").read_text())
    with gzip.open(run_dir / "result.json.gz", "rt") as f:
        return json.load(f)


def compare(run_dir):
    run_dir = pathlib.Path(run_dir)
    ref = json.loads((run_dir / "reference.json").read_text())
    res = load_result(run_dir)
    off, exact = ref["energy_offset"], ref["exact_energy"]
    history = res.get("cost_history") or []
    print(f"{run_dir.name}")
    if history:
        diff = history[0] - ref["expected_first_cost"]
        ok = abs(diff) < 1e-6
        print(f"  first cost: Cebule {history[0]:.10f}  ours {ref['expected_first_cost']:.10f}  "
              f"diff {diff:.1e}  {'OK' if ok else 'MISMATCH (order of params/qubits, theta=0 not identity, or shots)'}")
    e = res["VQE_energy"] + off
    print(f"  exact energy:      {exact:.10f}")
    if ref["qcmps_energy"] is not None:
        print(f"  QCMPS alone (ours): {ref['qcmps_energy']:.10f}  error {ref['qcmps_energy'] - exact:.2e}")
    if ref.get("aux_terms"):
        print(f"  (Cebule's energy includes {ref['aux_weight']:g} x <{'+'.join(ref['aux_terms'])}>, "
              f"at most {ref['aux_weight'] * len(ref['aux_terms']):.0e})")
    print(f"  Cebule TN-VQE:     {e:.10f}  error {e - exact:.2e}  "
          f"({res.get('function_calls', len(history))} evaluations)")


def pending_runs(out_dir=OUT_DIR):
    """Run folders that were submitted (task.json) but have neither result.json nor error.json."""
    return sorted(d for d in pathlib.Path(out_dir).iterdir()
                  if (d / "task.json").exists() and not (d / "result.json").exists()
                  and not (d / "result.json.gz").exists()
                  and not (d / "error.json").exists())


def watch(run_dirs=None, every: float = 300):
    """Poll Cebule every `every` seconds; fetch each run once done; return when none is left."""
    pending = [pathlib.Path(d) for d in run_dirs] if run_dirs else pending_runs()
    print(f"watching {len(pending)} runs", flush=True)
    while pending:
        try:
            session = _session()
            for d in list(pending):
                task = session.cebule.task_status(json.loads((d / "task.json").read_text())["task_id"])
                state = str(task.status)
                if any(k in state for k in ("done", "error", "fail", "cancel")):
                    print(time.strftime("%H:%M:%S"), d.name, state, task.error_message or "", flush=True)
                    if "done" in state:
                        fetch(d, session)
                    pending.remove(d)
            print(time.strftime("%H:%M:%S"), f"{len(pending)} still running", flush=True)
        except Exception as e:                      # network hiccup: try again next round
            print(time.strftime("%H:%M:%S"), "error:", repr(e), flush=True)
        if pending:
            time.sleep(every)
    print("ALL DONE", flush=True)


def status():
    print(_session().cebule.tasks())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the task input (offline)")
    b.add_argument("--hamiltonian", default="tfim")
    b.add_argument("--n-orb", type=int, default=3)
    b.add_argument("--n-aux", type=int, default=1)
    b.add_argument("--n-layers", type=int, default=1)
    b.add_argument("--entangler", default="LU")
    b.add_argument("--n-layers-tn", type=int, default=1)
    b.add_argument("--tn-ansatz", default="givens", choices=list(TN_ANSATZE))
    b.add_argument("--mode", default="both", choices=["both", "circuit", "network"])
    b.add_argument("--init", default="qcmps", choices=["qcmps", "dmrg", "reference", "random"])
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--n-seeds", type=int, default=3, help="local QCMPS starts for --init qcmps")
    b.add_argument("--n-iterations", type=int, default=None)
    b.add_argument("--opt-method", default="COBYLA")
    b.add_argument("--opt-options", type=json.loads, default=None,
                   help='JSON passed to scipy.optimize.minimize, e.g. \'{"rhobeg": 0.1}\'')
    b.add_argument("--backend", default="default.qubit")
    b.add_argument("--n-shots", type=int, default=None)
    b.add_argument("--measurement-method", default="pauli", choices=["pauli", "grouped"])
    b.add_argument("--out-dir", default=str(OUT_DIR))
    b.add_argument("--tag", default=None, help="extra suffix for the run folder name")
    for name in ("submit", "fetch", "compare"):
        p = sub.add_parser(name)
        p.add_argument("run_dir")
        if name == "submit":
            p.add_argument("--wait", action="store_true", help="wait and fetch the result")
            p.add_argument("--notify-minutes", type=int, default=None,
                           help="ask Cebule for a notification this many minutes before the "
                                "expected completion")
    sub.add_parser("status", help="list your Cebule tasks")
    w = sub.add_parser("watch", help="wait for submitted runs and fetch them (default: all without a result)")
    w.add_argument("run_dirs", nargs="*")
    w.add_argument("--every", type=float, default=300, help="seconds between checks")
    a = ap.parse_args()

    if a.cmd == "build":
        payload, ref, qasm = build_run(
            a.hamiltonian, a.n_orb, a.n_aux, a.n_layers, a.n_layers_tn, a.entangler,
            a.tn_ansatz, a.mode, a.init, a.seed, a.n_iterations, a.opt_method,
            opt_options=a.opt_options, backend=a.backend, n_shots=a.n_shots, measurement_method=a.measurement_method,
            n_seeds=a.n_seeds, tag=a.tag)
        d = write_run(payload, ref, qasm, a.out_dir)
        print(f"wrote {d}")
        print(f"  {ref['n_qubits']} qubits, {ref['n_phi']} circuit + {ref['n_theta']} network "
              f"parameters, {len(payload['H_operators'])} Pauli terms, "
              f"n_iterations {payload['n_iterations']}")
        print(f"  exact {ref['exact_energy']:.10f}   at phi_init {ref['energy_at_phi_init']:.10f}"
              f"   expected cost_history[0] {ref['expected_first_cost']:.10f}")
    elif a.cmd == "submit":
        if (pathlib.Path(a.run_dir) / "task.json").exists():
            raise SystemExit(f"{a.run_dir} already has task.json (submitted before); "
                             "use a new folder to run it again")
        submit(a.run_dir, a.wait, a.notify_minutes)
    elif a.cmd == "fetch":
        fetch(a.run_dir)
    elif a.cmd == "compare":
        compare(a.run_dir)
    elif a.cmd == "watch":
        watch(a.run_dirs, a.every)
    else:
        status()


if __name__ == "__main__":
    main()
