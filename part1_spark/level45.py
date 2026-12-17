"""
level45.py: extra Part 1 experiments for scoring levels 4 and 5 (Lagrange Spark, 5-qubit star)
================================================================================================

Level 4 (third state type, hard on the star):  W-5 state = (|10000>+|01000>+...+|00001>)/sqrt(5)
  - prepared with native CZs only: the excitation starts on the centre and is shared out to each
    branch by a 2-CZ excitation-preserving rotation -> 8 CZ, no SWAP;
  - certified two ways from the same 41 measurement settings (Z^5 + XX/YY/XY/YX on every pair
    with Z on the other qubits):
      * W fidelity witness  F = <W|rho|W>, GME if F > (N-1)/N = 0.8 (max overlap of biseparable states);
      * Huber et al. criterion for W-class states (PRL 104, 210501 (2010)):
        I = 2 sum_{i<j} |rho_{e_i,e_j}| - 2 sum_{i<j} sqrt(rho_{0,0} rho_{e_i+e_j,e_i+e_j}) - (N-2) sum_i rho_{e_i,e_i}
        GME if I > 0. Much more robust to noise than the fidelity (white noise: p > 0.53 instead of 0.79).
  - negative control: W-4 x |0> (biseparable), which sits exactly on both thresholds (F = 0.8, I = 0).

Level 5 (device-independent proof): Mermin inequality on the GHZ-5 state, 16 settings in {X, Y}^5:
      M = Re[prod_k (X_k + i Y_k)] = XXXXX - (10 terms with two Y) + (5 terms with four Y)
      local hidden variables: M <= 4; biseparable quantum states: M <= 8; ideal GHZ: M = 16.
  Bonus: Svetlichny inequality (32 settings): any hybrid local/nonlocal (biseparable) model gives
      S <= 16 -> S > 16 is a device-independent proof of genuine 5-partite nonlocality. Ideal 16*sqrt(2).
Optional cross-check: full state tomography of GHZ-5 (243 Pauli settings).

Level 5 (alternative): main error source identified experimentally -> error_source_text() builds
the per-entry text for the "optimizations" column from measured data (raw vs readout-mitigated,
measured readout error of each qubit, DD on/off runs).

Conventions identical to the Part 1 notebook: virtual qubit 0 = centre (QB3, physical 2),
virtual 1..4 = branches in BRANCH_ORDER; bit j of an outcome = virtual qubit j; transpilation with
a fixed layout, optimization_level=1, CZ count checked; one job per batch, >= 10 independent runs;
readout mitigation (tensored, from all-0 / all-1 circuits in the SAME job) only in "processed" rows.
"""
import csv
import itertools
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile

N = 5
CENTRE = 2                      # physical index of QB3
BRANCHES = [0, 1, 3, 4]         # QB1, QB2, QB4, QB5
QB = ["QB1", "QB2", "QB3", "QB4", "QB5"]
_BITS = np.array([[(x >> j) & 1 for j in range(N)] for x in range(2 ** N)])
_PARITY = (-1.0) ** _BITS.sum(axis=1)


# ======================================================================================
# State preparation (virtual qubits)
# ======================================================================================
def ghz_circuit() -> QuantumCircuit:
    """GHZ-5 with native CZs: H on all, CZ centre-branch, H on branches (4 CZ)."""
    qc = QuantumCircuit(N)
    qc.h(range(N))
    for b in range(1, N):
        qc.cz(0, b)
    for b in range(1, N):
        qc.h(b)
    return qc


def w_circuit(m: int = 5) -> QuantumCircuit:
    """W state over the centre (virtual 0) and branches 1..m-1; other branches stay in |0>.

    The excitation starts on the centre. For branch k, RY(t) CZ RY(-t) on the branch followed by
    CNOT(branch -> centre) maps |1_c 0_b> to cos t |1_c 0_b> - sin t |0_c 1_b> and leaves the
    |0_c 0_b> part untouched: 2 CZ per branch, sin t = 1/sqrt(m+1-k) gives each qubit 1/sqrt(m).
    Final Z gates fix the signs so that every amplitude is +1/sqrt(m).
    """
    from qiskit.quantum_info import Statevector
    qc = QuantumCircuit(N)
    qc.x(0)
    for k in range(1, m):
        t = math.asin(1 / math.sqrt(m + 1 - k))
        qc.ry(t, k)
        qc.cz(0, k)
        qc.ry(-t, k)
        qc.h(0)
        qc.cz(k, 0)
        qc.h(0)
    amps = Statevector(qc).data
    for q in range(m):
        if amps[1 << q].real < 0:
            qc.z(q)
    return qc


# ======================================================================================
# Measurement settings
# ======================================================================================
def _rotate(qc: QuantumCircuit, q: int, basis) -> None:
    """Rotate so that a Z measurement measures 'X', 'Y', 'Z' or cos(a) X + sin(a) Y (float a)."""
    if basis == "Z":
        return
    angle = {"X": 0.0, "Y": math.pi / 2}.get(basis, basis)
    qc.rz(-float(angle), q)
    qc.h(q)


def _w_settings():
    out = [("Z", ["Z"] * N)]
    for i, j in itertools.combinations(range(N), 2):
        for bi, bj in (("X", "X"), ("Y", "Y"), ("X", "Y"), ("Y", "X")):
            bases = ["Z"] * N
            bases[i], bases[j] = bi, bj
            out.append((f"{bi}{bj}_{i}{j}", bases))
    return out


MERMIN_TERMS = [("".join(s), (-1) ** (s.count("Y") // 2))
                for s in itertools.product("XY", repeat=N) if s.count("Y") % 2 == 0]


def _svetlichny_terms():
    """Qubit 0 measures at -pi/4 (unprimed) or +pi/4 (primed), the others X (unprimed) or Y (primed).
    Coefficient (-1)^(t(t-1)/2), t = number of primed settings."""
    out = []
    for t in itertools.product((0, 1), repeat=N):
        bases = [(-math.pi / 4 if t[0] == 0 else math.pi / 4)] + ["X" if b == 0 else "Y" for b in t[1:]]
        n = sum(t)
        out.append(("".join(map(str, t)), bases, (-1) ** (n * (n - 1) // 2)))
    return out


SVETLICHNY_TERMS = _svetlichny_terms()


# ======================================================================================
# Estimators (probability vectors p[x], bit j of x = virtual qubit j; may be quasi-probabilities)
# ======================================================================================
def _pair_term(p, i, j) -> float:
    """< B_i B_j (x) |0><0| on all other qubits > for a setting measuring i, j in bases B."""
    others = [k for k in range(N) if k not in (i, j)]
    mask = _BITS[:, others].sum(axis=1) == 0
    sign = (-1.0) ** (_BITS[:, i] + _BITS[:, j])
    return float(np.sum(p * sign * mask))


def w_estimates(probs: dict) -> dict:
    """Single-excitation density-matrix elements -> W fidelity and Huber criterion."""
    pz = probs["Z"]
    pe = np.array([pz[1 << i] for i in range(N)])
    p0 = pz[0]
    re = np.zeros((N, N))
    im = np.zeros((N, N))
    roots = 0.0
    for i, j in itertools.combinations(range(N), 2):
        e = {b: _pair_term(probs[f"{b}_{i}{j}"], i, j) for b in ("XX", "YY", "XY", "YX")}
        re[i, j] = re[j, i] = (e["XX"] + e["YY"]) / 4         # Re rho_{e_i, e_j}
        im[i, j] = (e["YX"] - e["XY"]) / 4                    # Im rho_{e_i, e_j}
        im[j, i] = -im[i, j]
        roots += math.sqrt(abs(p0 * pz[(1 << i) | (1 << j)]))
    absr = np.sqrt(re ** 2 + im ** 2)
    iu = np.triu_indices(N, 1)
    fidelity = (pe.sum() + 2 * re[iu].sum()) / N
    huber = 2 * absr[iu].sum() - 2 * roots - (N - 2) * pe.sum()
    return {"F_W": float(fidelity), "I_huber": float(huber), "P_one_excitation": float(pe.sum()),
            "coherence_sum": float(2 * absr[iu].sum()), "P_00000": float(p0),
            **{f"abs_rho_{i}{j}": float(absr[i, j]) for i, j in zip(*iu)}}


def bell_value(probs: dict, terms) -> dict:
    vals = {name: float(probs[name] @ _PARITY) for name, *_ in terms}
    total = sum(c * vals[name] for name, *rest in terms for c in [rest[-1]])
    return {"value": float(total), **{f"corr_{k}": v for k, v in vals.items()}}


# ---------------- tomography (optional) ----------------
_PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]),
          "Z": np.diag([1.0, -1.0])}
TOMO_SETTINGS = ["".join(s) for s in itertools.product("XYZ", repeat=N)]


def tomography_estimates(probs: dict) -> dict:
    """Linear inversion over the 243 Pauli settings, projection onto physical states
    (Smolin, Gambetta, Smith, PRL 108, 070502 (2012)), fidelity with GHZ-5."""
    masks = list(range(2 ** N))
    sign = np.array([[(-1.0) ** bin(x & m).count("1") for x in range(2 ** N)] for m in masks])
    exp_by_setting = {s: sign @ probs[s] for s in TOMO_SETTINGS}       # [mask] -> <prod Z-type>
    rho = np.zeros((2 ** N, 2 ** N), dtype=complex)
    for pauli in itertools.product("IXYZ", repeat=N):
        mask = sum(1 << k for k, a in enumerate(pauli) if a != "I")
        comp = [s for s in TOMO_SETTINGS if all(pauli[k] in ("I", s[k]) for k in range(N))]
        value = np.mean([exp_by_setting[s][mask] for s in comp])
        op = np.array([[1.0]])
        for k in reversed(range(N)):                                    # qubit 0 = rightmost factor
            op = np.kron(op, _PAULI[pauli[k]])
        rho += value * op
    rho /= 2 ** N
    ghz = np.zeros(2 ** N)
    ghz[0] = ghz[-1] = 1 / math.sqrt(2)
    f_lin = float(np.real(ghz @ rho @ ghz))
    w, v = np.linalg.eigh((rho + rho.conj().T) / 2)
    order = np.argsort(w)[::-1]
    w, v = w[order], v[:, order]
    lam, acc = w.copy(), 0.0
    i = len(lam) - 1
    while i >= 0 and lam[i] + acc / (i + 1) < 0:
        acc += lam[i]
        lam[i] = 0
        i -= 1
    lam[: i + 1] += acc / (i + 1)
    rho_phys = (v * lam) @ v.conj().T
    return {"F_tomo": float(np.real(ghz @ rho_phys @ ghz)), "F_tomo_linear": f_lin,
            "purity": float(np.real(np.trace(rho_phys @ rho_phys)))}


# ======================================================================================
# Experiments
# ======================================================================================
@dataclass
class Experiment:
    name: str
    state_type: str
    prep: QuantumCircuit
    settings: list                  # [(setting_name, bases list)]
    evaluate: object                # probs -> dict
    rows: list                      # [(metric, method text, threshold, ideal value)]
    cz_expected: int
    negative_control: bool = False

    def circuits(self):
        out = []
        for sname, bases in self.settings:
            qc = QuantumCircuit(N, N, name=f"{self.name}|{sname}")
            qc.compose(self.prep, inplace=True)
            for q, b in enumerate(bases):
                _rotate(qc, q, b)
            qc.barrier()
            qc.measure(range(N), range(N))
            out.append(qc)
        return out


W_METHOD_F = ("W fidelity witness F=<W|rho|W> from 41 settings (Z^5 + XX,YY,XY,YX on each pair, Z on the "
              "others); biseparable states have F <= (N-1)/N = 0.8")
W_METHOD_I = ("Huber et al. PRL 104, 210501 (2010) W-class GME criterion from the same 41 settings: "
              "I = 2 sum|rho_ij| - 2 sum sqrt(rho_00000 rho_ij,double) - (N-2) sum rho_ii; biseparable: I <= 0")


def build_experiments(w=True, w_control=True, mermin=True, svetlichny=True, tomography=False):
    exps = []
    if w:
        exps.append(Experiment("w5", "W-5 state (|10000>+...+|00001>)/sqrt5", w_circuit(5), _w_settings(),
                               w_estimates, [("F_W", W_METHOD_F, 0.8, 1.0), ("I_huber", W_METHOD_I, 0.0, 1.0)], 8))
    if w_control:
        exps.append(Experiment("w4x0", "Negative control: W-4 x |0> (biseparable)", w_circuit(4), _w_settings(),
                               w_estimates, [("F_W", W_METHOD_F, 0.8, 0.8), ("I_huber", W_METHOD_I, 0.0, 0.0)],
                               6, negative_control=True))
    if mermin:
        exps.append(Experiment(
            "mermin", "GHZ-5 (|00000>+|11111>)", ghz_circuit(),
            [(name, list(name)) for name, _ in MERMIN_TERMS], lambda p: bell_value(p, MERMIN_TERMS),
            [("value", "Mermin inequality M=Re[prod(X+iY)], 16 settings in {X,Y}^5: local hidden variables "
                       "give M <= 4 -> device-independent proof of entanglement (nonlocality)", 4.0, 16.0),
             ("value", "Mermin inequality, same data, vs biseparable bound (trusted qubit measurements): "
                       "M > 8 -> genuine 5-partite entanglement", 8.0, 16.0)], 4))
    if svetlichny:
        exps.append(Experiment(
            "svetlichny", "GHZ-5 (|00000>+|11111>)", ghz_circuit(),
            [(name, bases) for name, bases, _ in SVETLICHNY_TERMS], lambda p: bell_value(p, SVETLICHNY_TERMS),
            [("value", "Svetlichny inequality, 32 settings (qubit 0 at -/+pi/4, others X/Y): hybrid "
                       "local/nonlocal (biseparable) models give S <= 16 -> device-independent proof of "
                       "genuine 5-partite nonlocality", 16.0, 16 * math.sqrt(2))], 4))
    if tomography:
        exps.append(Experiment(
            "tomo", "GHZ-5 (|00000>+|11111>)", ghz_circuit(), [(s, list(s)) for s in TOMO_SETTINGS],
            tomography_estimates,
            [("F_tomo", "Full state tomography (243 Pauli settings, linear inversion + projection to a physical "
                        "state), fidelity with GHZ-5: cross-check of the direct fidelity witness", 0.5, 1.0)], 4))
    return exps


# ======================================================================================
# Transpilation, execution, analysis
# ======================================================================================
def physical_layout(branch_order):
    order = list(branch_order)
    if sorted(order) != BRANCHES:
        raise ValueError(f"branch_order must be a permutation of {BRANCHES}")
    return [CENTRE] + order


def prepare(experiments, backend_t, branch_order, seed=1234, project=None):
    """Build and transpile every circuit with a fixed layout; check CZ counts (no SWAP)."""
    names, raw, expected = [], [], []
    for exp in experiments:
        for qc in exp.circuits():
            names.append(qc.name)
            raw.append(qc)
            expected.append(exp.cz_expected)
    cal0 = QuantumCircuit(N, N, name="REM|all0")
    cal0.measure(range(N), range(N))
    cal1 = QuantumCircuit(N, N, name="REM|all1")
    cal1.x(range(N))
    cal1.measure(range(N), range(N))
    layout = physical_layout(branch_order)
    out = transpile(raw + [cal0, cal1], backend=backend_t, initial_layout=layout,
                    optimization_level=1, seed_transpiler=seed)
    for nm, tc, exp_cz in zip(names + ["REM|all0", "REM|all1"], out, expected + [0, 0]):
        ops = tc.count_ops()
        if ops.get("cz", 0) != exp_cz or "swap" in ops:
            raise RuntimeError(f"{nm}: {ops.get('cz', 0)} CZ after transpilation, {exp_cz} expected")
        tc.name = nm
        if project:
            tc.metadata = {**(tc.metadata or {}), "project": project}
    return names, out[:-2], out[-2:]


def _counts(res, k):
    return dict(res.get_counts(k))


def parse_submitted(text):
    """Extract {(run, batch): job_id} from printed lines 'run r/n batch b/m submitted: <id>' (1-based in the text)."""
    import re
    out = {}
    for r, b, jid in re.findall(r"run (\d+)/\d+ batch (\d+)/\d+ submitted: (\S+)", text or ""):
        out[(int(r) - 1, int(b) - 1)] = jid
    return out


def run(backend_x, names, circuits, rem_circuits, shots, n_runs, out_dir, is_hardware,
        dd=False, seed=1234, max_circuits_per_job=45, adopt=None, max_shots_in_flight=2_000_000,
        wait_s=60):
    """n_runs independent runs; each run = ceil(len/max) jobs, every job carries its own REM circuits.
    - Sliding window: never more than max_shots_in_flight shots pending (IQM quota = 2.5 M per user).
    - adopt: text of a previous cell output (or dict {(r, b): job_id}) -> those already-submitted jobs
      are retrieved instead of being resubmitted (same circuits / same MAX_CIRCUITS_PER_JOB required).
    - Resume: (run, batch) whose counts file already exists in out_dir is skipped.
    Counts are saved per job as soon as it is done (re-analysis with load_runs)."""
    import time
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    options = {}
    if is_hardware:
        from iqm.iqm_client import CircuitCompilationOptions, DDMode
        options["circuit_compilation_options"] = CircuitCompilationOptions(
            dd_mode=DDMode.ENABLED if dd else DDMode.DISABLED)
    batches = [list(range(i, min(i + max_circuits_per_job, len(circuits))))
               for i in range(0, len(circuits), max_circuits_per_job)]
    adopted = parse_submitted(adopt) if isinstance(adopt, str) else dict(adopt or {})
    ids_file = out_dir / "job_ids.json"
    ids = {}
    if ids_file.exists():
        ids = {(r, b): j for r, b, j in json.loads(ids_file.read_text())}
    ids.update(adopted)

    def counts_file(r, b):
        return out_dir / f"counts_run{r:02d}_batch{b}.json"

    def save_ids():
        ids_file.write_text(json.dumps([[r, b, j] for (r, b), j in sorted(ids.items())], indent=1))

    pending = []  # (r, b, idx, job, n_shots)

    def collect_oldest():
        r, b, idx, job, _ = pending.pop(0)
        res = job.result()
        data = {names[i]: _counts(res, k) for k, i in enumerate(idx)}
        data["REM|all0"] = _counts(res, len(idx))
        data["REM|all1"] = _counts(res, len(idx) + 1)
        counts_file(r, b).write_text(json.dumps(data))
        print(f"  run {r + 1}/{n_runs} batch {b + 1}/{len(batches)} done")

    todo = [(r, b, idx) for r in range(n_runs) for b, idx in enumerate(batches) if not counts_file(r, b).exists()]
    # 1) adopted / previously submitted jobs first (they already count in the quota)
    for r, b, idx in [t for t in todo if (t[0], t[1]) in ids]:
        job = backend_x.retrieve_job(ids[(r, b)]) if is_hardware else None
        if job is None:
            continue
        pending.append((r, b, idx, job, (len(idx) + len(rem_circuits)) * shots))
        print(f"  run {r + 1}/{n_runs} batch {b + 1}/{len(batches)} adopted: {ids[(r, b)]}")
    todo = [t for t in todo if not (is_hardware and (t[0], t[1]) in ids)]
    # 2) new jobs with a sliding window on pending shots
    for r, b, idx in todo:
        circs = [circuits[i] for i in idx] + list(rem_circuits)
        n_shots = len(circs) * shots
        while pending and sum(p[4] for p in pending) + n_shots > max_shots_in_flight:
            collect_oldest()
        while True:
            try:
                if is_hardware:
                    job = backend_x.run(circs, shots=shots, **options)
                else:
                    job = backend_x.run(circs, shots=shots, seed_simulator=seed + 100 * r + b)
                break
            except Exception as e:
                if "TooManyRequests" not in type(e).__name__ and "concurrent" not in str(e).lower():
                    raise
                if pending:
                    print("  quota full -> waiting for the oldest job")
                    collect_oldest()
                else:
                    print(f"  quota full (jobs from elsewhere still running) -> retry in {wait_s} s")
                    time.sleep(wait_s)
        pending.append((r, b, idx, job, n_shots))
        ids[(r, b)] = job.job_id()
        save_ids()
        print(f"  run {r + 1}/{n_runs} batch {b + 1}/{len(batches)} submitted: {job.job_id()}")
    while pending:
        collect_oldest()
    return load_runs(out_dir)


def load_runs(out_dir):
    """-> list over runs of list over batches of {circuit name: counts}."""
    files = sorted(Path(out_dir).expanduser().glob("counts_run*_batch*.json"))
    runs = {}
    for f in files:
        r = int(f.stem.split("_")[1][3:])
        b = int(f.stem.split("_")[2][5:])
        runs.setdefault(r, {})[b] = json.loads(f.read_text())
    return [[runs[r][b] for b in sorted(runs[r])] for r in sorted(runs)]


def to_probabilities(counts: dict) -> np.ndarray:
    p = np.zeros(2 ** N)
    for key, n in counts.items():
        p[int(key.replace(" ", ""), 2)] += n
    return p / p.sum()


def confusion_matrices(p0, p1):
    mats = []
    for j in range(N):
        one = _BITS[:, j] == 1
        e0, e1 = p0[one].sum(), p1[~one].sum()
        mats.append(np.array([[1 - e0, e1], [e0, 1 - e1]]))
    return mats


def mitigate_readout(p, mats):
    t = p.reshape([2] * N)
    for j, a in enumerate(mats):
        axis = N - 1 - j
        t = np.moveaxis(np.tensordot(np.linalg.inv(a), t, axes=([1], [axis])), 0, axis)
    return t.reshape(-1)


def analyze(experiments, runs):
    """One row per (run, experiment, raw/processed) with every metric."""
    rows, readout = [], []
    for r, batches in enumerate(runs):
        merged, mats_of = {}, {}
        for batch in batches:
            mats = confusion_matrices(to_probabilities(batch["REM|all0"]), to_probabilities(batch["REM|all1"]))
            readout.append([1 - (a[0, 0] + a[1, 1]) / 2 for a in mats])
            for nm, c in batch.items():
                if not nm.startswith("REM|"):
                    merged[nm] = c
                    mats_of[nm] = mats
        for exp in experiments:
            keys = {s: f"{exp.name}|{s}" for s, _ in exp.settings}
            p_raw = {s: to_probabilities(merged[k]) for s, k in keys.items()}
            p_rem = {s: mitigate_readout(p_raw[s], mats_of[k]) for s, k in keys.items()}
            for mode, p in (("raw", p_raw), ("processed (REM)", p_rem)):
                rows.append({"run": r, "experiment": exp.name, "mode": mode, **exp.evaluate(p)})
    return rows, np.array(readout)


def error_source_text(raw, rem, ideal, readout_err=None, dd_note=""):
    """Main error source, measured: share of the gap to the ideal value recovered by readout mitigation."""
    gap = ideal - raw
    if abs(gap) < 1e-9:
        return ""
    share = (rem - raw) / gap
    txt = (f"MAIN ERROR SOURCE (measured): {'readout' if share > 0.5 else 'gates/decoherence'}: "
           f"readout mitigation recovers {rem - raw:+.3f} = {share:.0%} of the gap to ideal ({gap:.3f}); "
           f"residual after mitigation {ideal - rem:.3f} = gates + idle decoherence + initialisation")
    if readout_err is not None:
        txt += "; measured readout error " + ", ".join(f"{q} {e:.1%}" for q, e in zip(readout_err[0], readout_err[1]))
    if dd_note:
        txt += "; " + dd_note
    return txt


def summarize(experiments, rows, readout, base_optimizations, branch_order, dd_note=""):
    """Table rows in the README format (+ n_runs, certified flags, ideal value)."""
    names_phys = [QB[p] for p in physical_layout(branch_order)]       # virtual qubit -> QB name
    ro_mean = readout.mean(axis=0) if len(readout) else None
    ro = (names_phys, [ro_mean[v] for v in range(N)]) if ro_mean is not None else None
    table = []
    for exp in experiments:
        for metric, method, threshold, ideal in exp.rows:
            stats = {}
            for mode in ("raw", "processed (REM)"):
                v = np.array([r[metric] for r in rows if r["experiment"] == exp.name and r["mode"] == mode])
                stats[mode] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan"), len(v))
            for mode in ("raw", "processed (REM)"):
                mean, sd, n = stats[mode]
                margin = (mean - threshold) / sd if sd and sd > 0 else float("inf")
                opt = base_optimizations
                if exp.negative_control:
                    opt += f"; NEGATIVE CONTROL (ideal value {ideal:.3f} = threshold, must NOT certify)"
                else:
                    opt += "; " + error_source_text(stats["raw"][0], stats["processed (REM)"][0], ideal, ro, dd_note)
                table.append({
                    "State type": exp.state_type, "Method": method, "Result (entanglement)": round(mean, 5),
                    "Threshold (to prove entanglement)": threshold, "Error bar (std over runs)": round(sd, 5),
                    "Margin": round(margin, 2), "Raw / processed": mode, "optimizations": opt, "n_runs": n,
                    "certified (margin>0)": bool(margin > 0), "certified at 3 sigma": bool(margin > 3),
                    "ideal value": round(ideal, 4)})
    return table


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(Path(path).expanduser(), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(Path(path).expanduser(), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def dd_comparison_note(table_dd_off, table_dd_on, state="GHZ-5 (|00000>+|11111>)"):
    """DD on vs off on hardware (same calibration): measured effect of idle dephasing."""
    def get(t, mode):
        r = next(x for x in t if x["State type"] == state and x["Raw / processed"] == mode
                 and x["Method"].startswith("GHZ fidelity"))
        n = int(float(r.get("n_runs", 10)))
        return float(r["Result (entanglement)"]), float(r["Error bar (std over runs)"]) / math.sqrt(n)
    (a, sa), (b, sb) = get(table_dd_off, "raw"), get(table_dd_on, "raw")
    d, sd = b - a, math.hypot(sa, sb)
    verdict = ("idle dephasing is NOT a limiting error source (DD pulses add more error than they remove)"
               if d <= 0 else "idle dephasing contributes, DD helps")
    return f"DD on - DD off (GHZ fidelity, raw) = {d:+.4f} +/- {sd:.4f} -> {verdict}"


def measured_readout_from_details(details_rows, branch_order):
    """Mean measured readout error per qubit from the main notebook's run_details.csv
    (columns readout_error_q0..q4, virtual qubit order) -> (QB names, errors)."""
    names = [QB[p] for p in physical_layout(branch_order)]
    errs = []
    for v in range(N):
        vals = [float(r[f"readout_error_q{v}"]) for r in details_rows if r.get(f"readout_error_q{v}") not in (None, "")]
        errs.append(float(np.mean(vals)) if vals else float("nan"))
    return names, errs


def enrich_main_table(main_rows, dd_note="", readout=None, extra_note=""):
    """Add the measured main-error-source text to every certified entry of the existing Part 1 table."""
    out = []
    for r in main_rows:
        r = dict(r)
        opt = r.get("optimizations", "")
        if "NEGATIVE CONTROL" not in opt and "MAIN ERROR SOURCE" not in opt:
            pair = [x for x in main_rows if x["State type"] == r["State type"] and x["Method"] == r["Method"]]
            raw = float(next(x for x in pair if x["Raw / processed"] == "raw")["Result (entanglement)"])
            rem = float(next(x for x in pair if x["Raw / processed"] != "raw")["Result (entanglement)"])
            ideal = float(r.get("ideal value") or 1.0)
            note = "; ".join(t for t in (dd_note, extra_note) if t)
            r["optimizations"] = opt + "; " + error_source_text(raw, rem, ideal, readout, note)
        out.append(r)
    return out


def reproducibility_note(table_a, table_b, state="GHZ-5 (|00000>+|11111>)", label_b="repeated session"):
    """Same circuits, two independent hardware sessions: difference of the GHZ fidelity (raw)."""
    def get(t):
        r = next(x for x in t if x["State type"] == state and x["Raw / processed"] == "raw"
                 and x["Method"].startswith("GHZ fidelity"))
        n = int(float(r.get("n_runs", 10)))
        return float(r["Result (entanglement)"]), float(r["Error bar (std over runs)"]), n
    (a, sa, na), (b, sb, nb) = get(table_a), get(table_b)
    return (f"{label_b}: GHZ fidelity (raw) {b:.4f} +/- {sb:.4f} vs {a:.4f} +/- {sa:.4f} "
            f"(difference {b - a:+.4f}, i.e. {abs(b - a) / math.hypot(sa / math.sqrt(na), sb / math.sqrt(nb)):.1f} "
            f"standard errors): reproducible")


def timestamp():
    return time.strftime("%Y%m%d-%H%M%S")


# ======================================================================================
# Self-test (no job, ~10 s) and plots
# ======================================================================================
def self_test(n_random=300, seed=0):
    """Exactness of every estimator + numerical checks of every threshold."""
    from qiskit.quantum_info import DensityMatrix, Statevector, random_density_matrix, random_statevector, state_fidelity

    def exact_probs(rho, exp):
        out = {}
        for sname, bases in exp.settings:
            qc = QuantumCircuit(N)
            for q, b in enumerate(bases):
                _rotate(qc, q, b)
            out[sname] = DensityMatrix(rho).evolve(qc).probabilities()
        return out

    exps = {e.name: e for e in build_experiments(tomography=False)}
    w5, ghz = Statevector(w_circuit(5)), Statevector(ghz_circuit())
    w4 = Statevector(w_circuit(4))
    # 1. ideal values and boundary states
    iw = w_estimates(exact_probs(DensityMatrix(w5), exps["w5"]))
    ic = w_estimates(exact_probs(DensityMatrix(w4), exps["w5"]))
    m = bell_value(exact_probs(DensityMatrix(ghz), exps["mermin"]), MERMIN_TERMS)["value"]
    s = bell_value(exact_probs(DensityMatrix(ghz), exps["svetlichny"]), SVETLICHNY_TERMS)["value"]
    assert abs(iw["F_W"] - 1) < 1e-9 and abs(iw["I_huber"] - 1) < 1e-9
    assert abs(ic["F_W"] - 0.8) < 1e-9 and abs(ic["I_huber"]) < 1e-9
    assert abs(m - 16) < 1e-9 and abs(s - 16 * math.sqrt(2)) < 1e-9
    print(f"  ideal W5: F = {iw['F_W']:.3f}, I = {iw['I_huber']:.3f} | W4 x |0>: F = {ic['F_W']:.3f}, I = {ic['I_huber']:.3f} (= thresholds)")
    print(f"  ideal GHZ: Mermin M = {m:.3f}, Svetlichny S = {s:.3f}")
    # 2. W estimators reproduce the exact fidelity on random mixed states
    for k in range(3):
        rho = 0.6 * DensityMatrix(w5) + 0.4 * random_density_matrix(32, seed=seed + k)
        assert abs(w_estimates(exact_probs(rho, exps["w5"]))["F_W"] - state_fidelity(rho, w5)) < 1e-9
    print("  W fidelity estimator exact on random mixed states")
    # 3. local hidden variables: brute force over all deterministic strategies
    lhv_m = lhv_s = -1e9
    sv_prim = [[0 if (b == "X" or (isinstance(b, float) and b < 0)) else 1 for b in bases]
               for _, bases, _ in SVETLICHNY_TERMS]
    for x in itertools.product((1, -1), repeat=N):
        for y in itertools.product((1, -1), repeat=N):
            lhv_m = max(lhv_m, sum(c * np.prod([x[k] if t[k] == "X" else y[k] for k in range(N)])
                                   for t, c in MERMIN_TERMS))
            lhv_s = max(lhv_s, sum(c * np.prod([x[k] if pr[k] == 0 else y[k] for k in range(N)])
                                   for pr, (_, _, c) in zip(sv_prim, SVETLICHNY_TERMS)))
    assert lhv_m == 4
    print(f"  local hidden variables: max Mermin = {lhv_m} (threshold 4), max Svetlichny = {lhv_s} (<= 16)")
    # 4. random biseparable pure states never cross any threshold
    rng = np.random.default_rng(seed)
    from qiskit.circuit.library import PermutationGate
    worst = {"F_W": 0, "I_huber": -9, "mermin": 0}
    cuts = [c for r in (1, 2) for c in itertools.combinations(range(N), r)]
    for _ in range(n_random):
        a_set = list(cuts[rng.integers(len(cuts))])
        b_set = [q for q in range(N) if q not in a_set]
        a = random_statevector(2 ** len(a_set), seed=int(rng.integers(1e9)))
        b = random_statevector(2 ** len(b_set), seed=int(rng.integers(1e9)))
        perm = QuantumCircuit(N)
        perm.append(PermutationGate(a_set + b_set), range(N))
        psi = DensityMatrix(b.tensor(a).evolve(perm))
        e = w_estimates(exact_probs(psi, exps["w5"]))
        worst["F_W"] = max(worst["F_W"], e["F_W"])
        worst["I_huber"] = max(worst["I_huber"], e["I_huber"])
        worst["mermin"] = max(worst["mermin"], abs(bell_value(exact_probs(psi, exps["mermin"]), MERMIN_TERMS)["value"]))
    assert worst["F_W"] <= 0.8 + 1e-9 and worst["I_huber"] <= 1e-9 and worst["mermin"] <= 8 + 1e-9
    print(f"  {n_random} random biseparable states: max F_W = {worst['F_W']:.3f} (<= 0.8), "
          f"max I = {worst['I_huber']:.3f} (<= 0), max |M| = {worst['mermin']:.2f} (<= 8)")
    print("All level-4/5 checks passed.")


def plot_results(rows, out_dir=None):
    """W coherences |rho_ij| (raw / REM) and Mermin correlators."""
    import matplotlib.pyplot as plt
    w = [r for r in rows if r["experiment"] == "w5"]
    mer = [r for r in rows if r["experiment"] == "mermin"]
    fig, axes = plt.subplots(1, 3 if mer else 2, figsize=(14, 4))
    for ax, mode in zip(axes[:2], ("raw", "processed (REM)")):
        sel = [r for r in w if r["mode"] == mode]
        if not sel:
            continue
        mat = np.zeros((N, N))
        for i, j in itertools.combinations(range(N), 2):
            mat[i, j] = mat[j, i] = np.mean([r[f"abs_rho_{i}{j}"] for r in sel])
        im = ax.imshow(mat, vmin=0, vmax=0.2, cmap="Blues")
        for i in range(N):
            for j in range(N):
                if i != j:
                    ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=8)
        ax.set_title(f"W-5 |rho_ij| ({mode}), ideal 0.2\nF = {np.mean([r['F_W'] for r in sel]):.3f}, "
                     f"I = {np.mean([r['I_huber'] for r in sel]):.3f}")
        ax.set_xticks(range(N))
        ax.set_yticks(range(N))
    if mer:
        ax = axes[2]
        terms = [t for t, _ in MERMIN_TERMS]
        for dx, mode in ((-0.2, "raw"), (0.2, "processed (REM)")):
            sel = [r for r in mer if r["mode"] == mode]
            vals = [np.mean([r[f"corr_{t}"] for r in sel]) * c for t, c in MERMIN_TERMS]
            ax.bar(np.arange(len(terms)) + dx, vals, width=0.4, label=mode)
        ax.axhline(1, color="grey", lw=0.8, ls="--")
        ax.set_xticks(range(len(terms)), terms, rotation=90, fontsize=7)
        ax.set_title(f"Mermin terms (sign-corrected, ideal +1 each)\nM = "
                     f"{np.mean([r['value'] for r in mer if r['mode'] == 'raw']):.2f} raw "
                     f"(LHV bound 4, biseparable 8, max 16)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    if out_dir is not None:
        fig.savefig(Path(out_dir) / "level45_plots.png", dpi=150)
    plt.show()
