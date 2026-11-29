"""
Summary figures of the trapped-ion noise runs (qcmps_noise.py), from the saved JSON
results only (no computation):

  summary_threshold.png    best error over all circuits / classical reference vs p2
  summary_gates.png        error vs number of rzz gates, without noise and at p2 = 1e-3
  summary_gates_ratio.png  best circuit per gate count / classical reference, 4 noise levels
  summary_scaling.png      simulation time per point vs measurement groups, and the
                           two-qubit gates per orbital and layer vs D
  summary_vqe_history.png  VQE under noise: energy at every evaluation
  summary_vqe_result.png   VQE under noise: error before and after, with error bars
  summary_devices.png      trapped ions vs superconducting (qcmps_noise_vlq.py results)
  summary_vqe_history_devices.png  the VQE-under-noise history on both devices
  summary_gates_ratio_sc.png  the gates-ratio figure for the superconducting runs
  summary_gates_sc.png     the summary_gates figure for the superconducting runs

Every figure except the two VQE ones uses the fixed-angle runs with 1 rzz per
controlled-U (noise_<system>_layers<L>.json).

  python noise_summary.py
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from qcmps_sweeps import GRID, INK, INK_MUTED, SERIES, _style

RESULTS_DIR = "simulation_results/4_noise_ion_trap"
SC_DIR = "simulation_results/4_noise_superconducting"
DEVICE_SYSTEMS = ("h2o_631g", "h2_631g", "h4")
SC_GATE_PANELS = ("h2o_631g", "h2_631g", "h4", "fermi_hubbard", "heisenberg_xxz")
NAMES = {"h2o_631g": "H2O / 6-31G CAS(4,4)", "h2_631g": "H2 / 6-31G", "h4": "H4 chain",
         "h2": "H2 / STO-3G", "tfim": "TFIM", "fermi_hubbard": "Fermi-Hubbard",
         "heisenberg_xxz": "Heisenberg"}
MOLECULES = ("h2o_631g", "h2_631g", "h4", "h2")
THRESHOLD_SYSTEMS = ("h2o_631g", "h2_631g", "h4", "h2", "tfim")      # with a classical reference
GATE_PANELS = ("h2o_631g", "h2_631g", "h4", "h2", "tfim", "fermi_hubbard")
TIME_SYSTEMS = ("heisenberg_xxz", "fermi_hubbard", "h2o_631g", "h2_631g", "h4")
VQE_SYSTEMS = ("fermi_hubbard", "h2o_631g")
SURFACE = "#fcfcfb"
COLORS = dict(zip(NAMES, SERIES))       # one fixed colour per system, in every figure


def _runs(folder, name, prefix="noise_"):
    """Fixed-angle runs of one system with 1 rzz per controlled-U, all layer counts."""
    out = []
    for path in sorted(glob.glob(os.path.join(folder, f"{prefix}{name}_layers?.json"))):
        with open(path) as f:
            out.append(json.load(f))
    return out


def _reference(d):
    """Classical reference error: Hartree-Fock for molecules, best product state for the TFIM."""
    if d["hamiltonian"] in MOLECULES:
        return d["hartree_fock_error"], "Hartree-Fock"
    if d.get("product_state_error") is not None:
        return d["product_state_error"], "best product state"
    return None, None


def _unit(name):
    return "Ha" if name in MOLECULES else "J" if name != "fermi_hubbard" else "t"


def _figure(rows=1, cols=1, width=9.0, height=5.4):
    fig, axes = plt.subplots(rows, cols, figsize=(width, height), facecolor=SURFACE,
                             squeeze=False)
    for ax in axes.flat:
        ax.set_facecolor(SURFACE)
    return fig, axes


def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(f"plot saved to {path}")


def plot_threshold(folder):
    """Lowest error over all circuits (post-selected when possible) / reference, vs p2."""
    fig, axes = _figure()
    ax = axes[0, 0]
    x_zero, ticks = None, set()
    for name in THRESHOLD_SYSTEMS:
        runs = _runs(folder, name)
        if not runs:
            continue
        ref, ref_name = _reference(runs[0])
        curves = [c for d in runs for c in d["curves"]]
        p2 = [p["p2"] for p in curves[0]["points"]]
        ticks |= {v for v in p2 if v > 0}
        x_zero = x_zero or min(v for v in p2 if v > 0) / 3
        best, err = [], []
        for i in range(len(p2)):
            b = min((c["points"][i].get("post", c["points"][i]) for c in curves),
                    key=lambda q: abs(q["error"]))
            best.append(abs(b["error"]) / ref)
            err.append(b["stderr"] / ref)
        x = [v or x_zero for v in p2]
        label = NAMES[name] + ("" if ref_name == "Hartree-Fock" else f" (vs {ref_name})")
        ax.errorbar(x, best, yerr=err, color=COLORS[name], linewidth=2, marker="o",
                    markersize=8, capsize=2, label=label)
        ax.annotate(NAMES[name], (x[-1], best[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=9)
    ax.axhline(1, color=INK, linewidth=1, linestyle=":",
               label="classical reference (Hartree-Fock; product state for TFIM)")
    ax.set_xscale("log")
    _style(ax, "two-qubit gate error p2 (other errors scaled with it)",
           "best |energy error| / classical reference error",
           "Below 1 the circuit beats the classical reference (best circuit at every noise level)")
    ticks = sorted(ticks)
    ax.set_xticks([x_zero, *ticks], ["0", *[f"{t:g}" for t in ticks]])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper center",
              bbox_to_anchor=(0.5, -0.14), ncol=2)
    _save(fig, os.path.join(folder, "summary_threshold.png"))


def plot_gates(folder, prefix="noise_", panels=GATE_PANELS, gate="rzz", out_dir=None,
               name_out="summary_gates.png", noisy_label="p2 = 1e-3, 8192 shots",
               device="Trapped ions. ",
               ref_label="classical reference (Hartree-Fock; product state for TFIM)"):
    """
    Error vs two-qubit gate count: hollow without noise, filled at scale 1; one panel per
    system. gate: "rzz" for the ions, "cz" for superconducting.
    """
    cols = 3
    rows = -(-len(panels) // cols)
    fig, axes = _figure(rows, cols, width=4.4 * cols, height=4.2 * rows)
    for ax, name in zip(axes.flat, panels):
        runs = _runs(folder, name, prefix)
        gates = set()
        for d in runs:
            for c in d["curves"]:
                p = next(p for p in c["points"] if p["scale"] == 1)
                color = SERIES[0] if c["entangler"] == "LU" else SERIES[1]
                marker = "o" if c["entangler"] == "LU" else "s"
                g = p["gates"][gate]
                gates.add(g)
                exact = max(c["noiseless_error"], 1e-9)
                ax.plot([g, g], [exact, abs(p["error"])], color=GRID, linewidth=1.5, zorder=1)
                ax.plot(g, exact, marker=marker, markersize=8, color=color,
                        markerfacecolor=SURFACE, markeredgewidth=1.5, zorder=2)
                ax.plot(g, abs(p["error"]), marker=marker, markersize=8, color=color, zorder=3)
        ref = _reference(runs[0])[0] if runs else None
        if ref is not None:
            ax.axhline(ref, color=INK, linewidth=1, linestyle=":")
        ax.set_xscale("log")
        _style(ax, f"{gate} gates in the circuit", f"|energy error| ({_unit(name)})", NAMES[name])
        ticks = sorted(gates)
        ax.set_xticks(ticks, [str(t) for t in ticks], fontsize=8)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    handles = [
        Line2D([], [], color=SERIES[0], marker="o", linestyle="none", markersize=8, label="LU"),
        Line2D([], [], color=SERIES[1], marker="s", linestyle="none", markersize=8, label="AU"),
        Line2D([], [], color=INK_MUTED, marker="o", linestyle="none", markersize=8,
               markerfacecolor=SURFACE, markeredgewidth=1.5,
               label="no noise (exact; below 1e-9 drawn at 1e-9)"),
        Line2D([], [], color=INK_MUTED, marker="o", linestyle="none", markersize=8,
               label=noisy_label),
        Line2D([], [], color=INK, linewidth=1, linestyle=":", label=ref_label),
    ]
    fig.suptitle(f"{device}Every circuit (D = 2-16, 1-3 layers): error vs number of two-qubit "
                 "gates", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               labelcolor=INK, fontsize=10, bbox_to_anchor=(0.5, 0.0))
    _save(fig, os.path.join(out_dir or folder, name_out))


def plot_gates_ratio(folder, prefix="noise_", systems=THRESHOLD_SYSTEMS, gate="rzz",
                     out_dir=None, name_out="summary_gates_ratio.png", device="",
                     ticks=(8, 16, 32, 48, 72, 96, 192), top=200):
    """
    One line per system: the best circuit at every gate count, error / classical
    reference, without noise and at three noise levels (one panel each).
    gate: the two-qubit gate counted ("rzz" for the ions, "cz" for superconducting).
    """
    scales = (0, 0.1, 0.3, 1)
    floor = 1e-4
    fig, axes = _figure(1, len(scales), width=4.0 * len(scales), height=4.8)
    for ax, scale in zip(axes.flat, scales):
        title = "no noise (exact)"
        for name in systems:
            runs = _runs(folder, name, prefix)
            if not runs:
                continue
            ref = _reference(runs[0])[0]
            best = {}
            for d in runs:
                for c in d["curves"]:
                    p = next(p for p in c["points"] if p["scale"] == scale)
                    err = c["noiseless_error"] if scale == 0 else abs(p["error"])
                    g = p["gates"][gate]
                    if scale:
                        title = f"p2 = {p['p2']:.1e}" + (" (typical device)" if scale == 1 else "")
                    best[g] = min(best.get(g, np.inf), err / ref)
            g = np.array(sorted(best))
            y = np.array([best[k] for k in g])
            ax.plot(g, np.maximum(y, floor), color=COLORS[name], linewidth=2, marker="o",
                    markersize=7, label=NAMES[name])
            low = y < floor
            ax.plot(g[low], [floor] * low.sum(), linestyle="none", marker="v", markersize=9,
                    color=COLORS[name])
        ax.axhline(1, color=INK, linewidth=1, linestyle=":")
        ax.set_xscale("log")
        _style(ax, f"{gate} gates in the circuit", "best |energy error| / classical reference",
               title)
        ax.set_xticks(list(ticks), [str(t) for t in ticks])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_ylim(floor / 2, top)
    for ax in list(axes.flat)[1:]:
        ax.set_ylabel("")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles += [Line2D([], [], color=INK, linewidth=1, linestyle=":"),
                Line2D([], [], color=INK_MUTED, linestyle="none", marker="v", markersize=9)]
    labels += ["classical reference (Hartree-Fock; product state for TFIM)",
               f"below {floor:g} (drawn at {floor:g})"]
    fig.suptitle(f"{device}Best circuit for every number of two-qubit gates: below 1 it beats "
                 "the classical reference", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, labelcolor=INK,
               fontsize=10, bbox_to_anchor=(0.5, 0.0))
    _save(fig, os.path.join(out_dir or folder, name_out))


def _best_ratio(runs):
    """Two-qubit gate error and best post-selected |error| / Hartree-Fock error, per level."""
    curves = [c for d in runs for c in d["curves"]]
    ref = runs[0]["hartree_fock_error"]
    out = []
    for i, p in enumerate(curves[0]["points"]):
        b = min((c["points"][i].get("post", c["points"][i]) for c in curves),
                key=lambda q: abs(q["error"]))
        out.append((p["p2"], p["scale"], abs(b["error"]) / ref, b["stderr"] / ref))
    return out


def plot_devices(folder, sc_folder):
    """Trapped ions vs superconducting: best error / Hartree-Fock vs two-qubit gate error."""
    devices = (("trapped ions (1 rzz per controlled-U)", folder, "noise_", SERIES[0], "o", "-"),
               ("superconducting, IQM Star type (2 CZ + 4 MOVE)", sc_folder, "noise_sc_",
                SERIES[1], "s", "--"))
    fig, axes = _figure(1, len(DEVICE_SYSTEMS), width=5.2 * len(DEVICE_SYSTEMS), height=5.0)
    for ax, name in zip(axes.flat, DEVICE_SYSTEMS):
        x_zero = None
        for label, path, prefix, color, marker, style in devices:
            runs = _runs(path, name, prefix)
            if not runs:
                continue
            rows = [r for r in _best_ratio(runs) if r[0] > 0]
            x_zero = x_zero or rows[0][0] / 3
            x, y, e = (np.array([r[i] for r in rows]) for i in (0, 2, 3))
            ax.errorbar(x, y, yerr=e, color=color, linewidth=2, linestyle=style, marker=marker,
                        markersize=8, capsize=2, label=label)
            typical = [r for r in rows if r[1] == 1]
            if typical:
                ax.plot(typical[0][0], typical[0][2], marker="o", markersize=20, color=color,
                        markerfacecolor="none", markeredgewidth=2)
        ax.axhline(1, color=INK, linewidth=1, linestyle=":")
        ax.set_xscale("log")
        _style(ax, "two-qubit gate error", "best |energy error| / Hartree-Fock error",
               NAMES[name])
    for ax in list(axes.flat)[1:]:
        ax.set_ylabel("")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles += [Line2D([], [], color=INK_MUTED, marker="o", markersize=14, linestyle="none",
                       markerfacecolor="none", markeredgewidth=2),
                Line2D([], [], color=INK, linewidth=1, linestyle=":")]
    labels += ["typical device today (scale = 1)", "Hartree-Fock (below 1: the circuit wins)"]
    fig.suptitle("Trapped ions vs superconducting: best circuit at every noise level",
                 fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, labelcolor=INK,
               fontsize=10, bbox_to_anchor=(0.5, 0.0))
    _save(fig, os.path.join(folder, "summary_devices.png"))


def plot_scaling(folder):
    """Simulation time per point vs measurement groups; gates per orbital and layer vs D."""
    fig, axes = _figure(1, 2, width=12.5, height=5.0)
    ax, ax_g = axes[0]
    groups_all, times_all, seen = [], [], []
    for name in TIME_SYSTEMS:
        pts = [(p["n_groups"], p["seconds"]) for d in _runs(folder, name) for c in d["curves"]
               for p in c["points"] if "seconds" in p and p["scale"] > 0]
        if not pts:
            continue
        g, t = np.array(pts).T
        groups_all += list(g)
        times_all += list(t)
        shift = 1.08 ** sum(n == g[0] for n in seen)      # systems with the same group count
        seen.append(g[0])
        jitter = shift * g * np.exp(np.linspace(-0.03, 0.03, len(g)))   # spread overlapping dots
        ax.plot(jitter, t, linestyle="none", marker="o", markersize=8, color=COLORS[name],
                alpha=0.6, markeredgecolor=SURFACE, markeredgewidth=1, label=NAMES[name])
    if groups_all:
        g, t = np.array(groups_all), np.array(times_all)
        slope, intercept = np.polyfit(np.log(g), np.log(t), 1)
        grid = np.geomspace(g.min() * 0.8, g.max() * 1.25, 50)
        ax.plot(grid, np.exp(intercept) * grid ** slope, color=INK, linewidth=1, linestyle="--",
                label=f"fit: time ~ groups^{slope:.2f}")
    ax.set_xscale("log")
    _style(ax, "measurement groups of the Hamiltonian", "seconds per energy (8192 shots per group)",
           "Simulation time grows with the number of measurement groups")
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper left")

    dims = np.array([2, 4, 8, 16])
    n_q = 1 + np.log2(dims)
    lu, au = n_q - 1, n_q * (n_q - 1)
    ax_g.plot(dims, lu, color=SERIES[0], linewidth=2, marker="o", markersize=8, label="LU")
    ax_g.plot(dims, au, color=SERIES[1], linewidth=2, marker="s", markersize=8, label="AU")
    for D, a, b in zip(dims, lu, au):
        ax_g.annotate(f"{int(b)}", (D, b), xytext=(0, 8), textcoords="offset points",
                      ha="center", color=INK, fontsize=9)
        ax_g.annotate(f"{int(a)}", (D, a), xytext=(0, -16), textcoords="offset points",
                      ha="center", color=INK, fontsize=9)
    ax_g.set_xscale("log", base=2)
    _style(ax_g, "bond dimension D (qubits on hardware = 1 + log2 D)",
           "two-qubit gates per orbital and per layer",
           "Circuit size: total = orbitals x layers x this", logy=False)
    ax_g.set_xticks(dims, [f"{D}\n({int(q)} qubits)" for D, q in zip(dims, n_q)])
    ax_g.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax_g.set_ylim(0, au.max() * 1.15)
    ax_g.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper left")
    fig.tight_layout()
    _save(fig, os.path.join(folder, "summary_scaling.png"))


def _vqe_runs(folder):
    out = {}
    for name in VQE_SYSTEMS:
        path = os.path.join(folder, f"noise_{name}_layers2_reopt.json")
        if os.path.exists(path):
            with open(path) as f:
                out[name] = json.load(f)
    return out


def plot_vqe_history(folder):
    """Energy (with the particle penalty, the optimized quantity) at every evaluation."""
    runs = _vqe_runs(folder)
    if not runs:
        return
    fig, axes = _figure(1, len(runs), width=6.2 * len(runs), height=4.8)
    for ax, (name, d) in zip(axes.flat, runs.items()):
        p = d["curves"][0]["points"][0]
        o = p["reoptimized"]
        e = np.array(o["history"]) - d["exact_energy"]
        n = np.arange(1, len(e) + 1)
        window = 50
        smooth = np.convolve(e, np.ones(window) / window, mode="valid")
        ax.plot(n, e, color=COLORS[name], alpha=0.25, linewidth=0.8,
                label=f"each evaluation ({1024} shots per group)")
        ax.plot(n[window - 1:], smooth, color=COLORS[name], linewidth=2,
                label=f"moving average of {window}")
        ax.axhline(p["energy_with_penalty"] - d["exact_energy"], color=INK, linewidth=1,
                   linestyle="--", label="start: fixed angles (8192 shots)")
        ax.axhline(o["energy_with_penalty"] - d["exact_energy"], color=INK, linewidth=1,
                   linestyle=":", label="end: re-optimized (3 x 8192 shots)")
        _style(ax, "energy evaluation", f"energy with penalty - exact ({_unit(name)})",
               f"{NAMES[name]}: LU, D = 2, 2 layers, p2 = 1e-3", logy=False)
        ax.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper right")
    fig.suptitle("VQE under noise (COBYLA) from the noiseless optimum",
                 fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, os.path.join(folder, "summary_vqe_history.png"))


def plot_vqe_history_devices(folder, sc_folder):
    """The VQE-under-noise history on both devices: rows = device, columns = system."""
    devices = (("Trapped ions, p2 = 1e-3", folder, "noise_"),
               ("Superconducting, typical device", sc_folder, "noise_sc_"))
    fig, axes = _figure(len(devices), len(VQE_SYSTEMS), width=6.2 * len(VQE_SYSTEMS),
                        height=4.2 * len(devices))
    for row, (device, path, prefix) in enumerate(devices):
        for col, name in enumerate(VQE_SYSTEMS):
            ax = axes[row, col]
            f = os.path.join(path, f"{prefix}{name}_layers2_reopt.json")
            if not os.path.exists(f):
                ax.set_visible(False)
                continue
            with open(f) as fh:
                d = json.load(fh)
            p = d["curves"][0]["points"][0]
            o = p["reoptimized"]
            e = np.array(o["history"]) - d["exact_energy"]
            n = np.arange(1, len(e) + 1)
            window = 50
            smooth = np.convolve(e, np.ones(window) / window, mode="valid")
            ax.plot(n, e, color=COLORS[name], alpha=0.25, linewidth=0.8)
            ax.plot(n[window - 1:], smooth, color=COLORS[name], linewidth=2)
            ax.axhline(p["energy_with_penalty"] - d["exact_energy"], color=INK, linewidth=1,
                       linestyle="--")
            ax.axhline(o["energy_with_penalty"] - d["exact_energy"], color=INK, linewidth=1,
                       linestyle=":")
            _style(ax, "energy evaluation" if row == len(devices) - 1 else "",
                   f"energy with penalty - exact ({_unit(name)})",
                   f"{device}: {NAMES[name]}", logy=False)
    handles = [
        Line2D([], [], color=INK_MUTED, alpha=0.4, linewidth=1,
               label="each evaluation (1024 shots per group)"),
        Line2D([], [], color=INK_MUTED, linewidth=2, label="moving average of 50"),
        Line2D([], [], color=INK, linewidth=1, linestyle="--",
               label="start: fixed angles (8192 shots)"),
        Line2D([], [], color=INK, linewidth=1, linestyle=":",
               label="end: re-optimized (3 x 8192 shots)"),
    ]
    fig.suptitle("VQE under noise (COBYLA, LU, D = 2, 2 layers) from the noiseless optimum",
                 fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, labelcolor=INK,
               fontsize=10, bbox_to_anchor=(0.5, 0.0))
    _save(fig, os.path.join(folder, "summary_vqe_history_devices.png"))


def plot_vqe_result(folder):
    """Physical energy error with fixed angles and after the VQE under noise."""
    runs = _vqe_runs(folder)
    if not runs:
        return
    fig, axes = _figure(1, len(runs), width=4.6 * len(runs), height=4.6)
    for ax, (name, d) in zip(axes.flat, runs.items()):
        p = d["curves"][0]["points"][0]
        o = p["reoptimized"]
        raw = [p["error"], o["error"]]
        bars = [p["stderr"], o["stderr"]]
        ax.errorbar([0, 1], raw, yerr=bars, color=COLORS[name], linestyle="none",
                    marker="o", markersize=9, capsize=4, label="without post-selection")
        if "post" in p and "post" in o:
            post = [p["post"]["error"], o["post"]["energy"] - d["exact_energy"]]
            ax.plot([0.12, 1.12], post, color=COLORS[name], linestyle="none", marker="o",
                    markersize=9, markerfacecolor=SURFACE, markeredgewidth=1.5,
                    label="post-selected")
        ref, ref_name = _reference(d)
        if ref is not None and name in MOLECULES:
            ax.axhline(ref, color=INK, linewidth=1, linestyle=":", label=ref_name)
        _style(ax, "", f"energy error ({_unit(name)})",
               f"{NAMES[name]}: LU, D = 2, 2 layers", logy=False)
        ax.set_xticks([0.06, 1.06], ["fixed angles", f"VQE under noise\n"
                                                     f"({o['n_evaluations']} evaluations)"])
        ax.set_xlim(-0.5, 1.6)
        lo = min(0, *raw) * 1.1
        ax.set_ylim(lo, max(raw[i] + bars[i] for i in range(2)) * 1.25)
        ax.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper left")
    fig.suptitle("VQE under noise (p2 = 1e-3) does not improve on the fixed angles",
                 fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _save(fig, os.path.join(folder, "summary_vqe_result.png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=RESULTS_DIR)
    parser.add_argument("--sc-dir", default=SC_DIR, help="superconducting results, for the comparison")
    args = parser.parse_args()
    plot_threshold(args.results_dir)
    plot_gates(args.results_dir)
    plot_gates_ratio(args.results_dir)
    plot_scaling(args.results_dir)
    plot_vqe_history(args.results_dir)
    plot_vqe_result(args.results_dir)
    if os.path.isdir(args.sc_dir):
        plot_devices(args.results_dir, args.sc_dir)
        plot_vqe_history_devices(args.results_dir, args.sc_dir)
        plot_gates(args.sc_dir, prefix="noise_sc_", panels=SC_GATE_PANELS, gate="cz",
                   out_dir=args.results_dir, name_out="summary_gates_sc.png",
                   noisy_label="typical device (p2 = 1.5e-2), 8192 shots",
                   device="Superconducting. ", ref_label="Hartree-Fock (molecules)")
        plot_gates_ratio(args.sc_dir, prefix="noise_sc_", systems=DEVICE_SYSTEMS, gate="cz",
                         out_dir=args.results_dir, name_out="summary_gates_ratio_sc.png",
                         device="Superconducting. ", ticks=(32, 64, 96, 128, 192, 384),
                         top=2000)


if __name__ == "__main__":
    main()
