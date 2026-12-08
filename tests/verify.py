#!/usr/bin/env python3
"""End-to-end acceptance checks for the advection-diffusion reversal solver.

Verifies the four requirements from the task statement:

  1. Accuracy  : probe curves near the inlet switch vs an independent
                 fine-step / fine-grid reference  -> max |dC| <= 0.002
  2. Conservation: total mass change vs cumulative boundary flux -> <= 0.1%
  3. Memory     : N = 262144 (256 Ki points) peak RSS <= 128 MiB
  4. ASan      : the scenario whose flip time is exactly an output sample
                 runs clean under AddressSanitizer + UndefinedBehaviorSanitizer

Also runs a JSON-config smoke test and compares the .conf and .json paths.

Exit code 0 iff every gate passes.  Set ADVEC_SKIP_BUILD=1 to skip the
automatic build (e.g. when invoked from tests/run_all.sh).
"""
from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")
RUNS = os.path.join(BUILD, "verify")
CONF = os.path.join(ROOT, "configs", "reversal.conf")
JSON_CONF = os.path.join(ROOT, "configs", "reversal.json")
FLIP_CONF = os.path.join(ROOT, "configs", "flip_at_sample.conf")
MEM_CONF = os.path.join(ROOT, "configs", "memory_256k.conf")
BIN = os.path.join(BUILD, "advecdiff")
BIN_ASAN = os.path.join(BUILD, "advecdiff_asan")
REF = os.path.join(ROOT, "tests", "reference.py")

ACC_TOL = 0.002          # absolute concentration tolerance
BAL_TOL = 1.0e-3         # 0.1 %
MEM_LIMIT_KB = 128 * 1024  # 128 MiB

results: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, bool(ok), detail))
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}" + (f"  -- {detail}" if detail else ""))
    return bool(ok)


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, **kw)


def run_measured_rss(cmd: list[str], out_log: str):
    """Run cmd, wait4 it and return (exit_code, peak_rss_kb, output text)."""
    os.makedirs(os.path.dirname(out_log), exist_ok=True)
    logf = open(out_log, "w+", encoding="utf-8")
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT,
                         env=os.environ.copy())
    pid, status, ru = os.wait4(p.pid, 0)
    logf.flush()
    with open(out_log, "r", encoding="utf-8", errors="replace") as f:
        output = f.read()
    logf.close()
    code = os.waitstatus_to_exitcode(status)
    return code, ru.ru_maxrss, output


def read_probes(path: str) -> np.ndarray:
    return np.genfromtxt(path, delimiter=",", names=True)


def main() -> int:
    os.makedirs(RUNS, exist_ok=True)
    t0 = time.time()

    # ---- 0. build --------------------------------------------------------
    if os.environ.get("ADVEC_SKIP_BUILD") != "1":
        print("==> building release + ASan binaries via build.sh")
        b = run(["bash", os.path.join(ROOT, "build.sh"), "all"],
                 timeout=600)
        if b.returncode != 0:
            print(b.stdout[-4000:])
            print(b.stderr[-4000:], file=sys.stderr)
            record("build", False, "build.sh all failed")
            return summary()
    if not os.path.exists(BIN):
        record("build", False, f"missing {BIN}")
        return summary()

    # ---- 1. canonical three-phase run ------------------------------------
    canon_dir = os.path.join(RUNS, "canon")
    r = run([BIN, CONF, "--out-dir", canon_dir])
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
        record("canonical run", False, "binary returned non-zero")
        return summary()
    canon_probes = os.path.join(canon_dir, "probes.csv")
    canon_mass = os.path.join(canon_dir, "mass.csv")
    canon_summary = os.path.join(canon_dir, "summary.json")
    with open(canon_summary, encoding="utf-8") as f:
        summ = json.load(f)
    print(r.stdout.strip().splitlines()[-1] if r.stdout else "")

    # ---- 2. accuracy vs independent fine reference ----------------------
    # Strong oracle: 4x finer grid (N=4000 for the N=1000 config), second-order
    # central advection + central diffusion, RK4 with stability-capped fine
    # steps.  This is stricter than a same-grid fine-step reference.
    ref_csv = os.path.join(RUNS, "ref_fine.csv")
    ref_mass = os.path.join(RUNS, "ref_mass.csv")
    rr = run([sys.executable, "-I", REF, CONF, ref_csv,
              "--N-mult", "4", "--dt-factor", "16", "--adv", "central",
              "--out-mass", ref_mass], timeout=900)
    if rr.returncode != 0:
        print(rr.stdout[-3000:], rr.stderr[-3000:])
        record("fine reference", False, "reference.py failed")
        return summary()
    print("    " + rr.stdout.strip().splitlines()[0])

    cpp = read_probes(canon_probes)
    ref = read_probes(ref_csv)
    if cpp is None or ref is None or len(cpp) != len(ref):
        record("accuracy", False, f"row count cpp={None if cpp is None else len(cpp)} "
                                  f"ref={None if ref is None else len(ref)}")
        return summary()
    if not np.allclose(cpp["time"], ref["time"], atol=1e-9):
        record("accuracy", False, "sample time grids differ")
        return summary()

    worst_global = 0.0
    worst_info = ""
    per_probe = []
    n_probes = len([k for k in cpp.dtype.names if k.startswith("probe_")])
    for k in range(n_probes):
        name = f"probe_{k}"
        d = np.abs(cpp[name] - ref[name])
        i = int(d.argmax())
        per_probe.append(float(d.max()))
        if d.max() > worst_global:
            worst_global = float(d.max())
            worst_info = (f"{name} t={float(cpp['time'][i]):g} "
                          f"cpp={float(cpp[name][i]):.6f} ref={float(ref[name][i]):.6f}")
    record("accuracy <= 0.002 vs fine reference", worst_global <= ACC_TOL,
           f"global max|dC|={worst_global:.3e} ({worst_info}); "
           f"per-probe max={['%.2e' % v for v in per_probe]}")

    # Literal "fine-step" check: same grid/stencil family, dt/64 RK4.
    fs_csv = os.path.join(RUNS, "ref_finestep.csv")
    fr = run([sys.executable, "-I", REF, CONF, fs_csv,
              "--N-mult", "1", "--dt-factor", "64", "--adv", "central"],
             timeout=900)
    if fr.returncode == 0:
        fs = read_probes(fs_csv)
        if fs is not None and len(fs) == len(cpp):
            w2 = max(float(np.abs(cpp[f"probe_{k}"] - fs[f"probe_{k}"]).max())
                     for k in range(n_probes))
            record("fine-step temporal agreement", w2 <= ACC_TOL,
                   f"max|dC| vs dt/64 reference = {w2:.3e}")
        else:
            record("fine-step temporal agreement", False, "bad reference output")
    else:
        record("fine-step temporal agreement", False, "reference run failed")

    # ---- 3. mass balance -------------------------------------------------
    mass = np.genfromtxt(canon_mass, delimiter=",", names=True)
    dm = float(mass["mass_change"][-1])
    q = float(mass["cum_boundary_flux"][-1])
    resid = abs(dm - q)
    rel_flux = resid / max(abs(q), 1e-300)
    # The task's 0.1% phrasing is checked against the transported mass scale;
    # report both relative-to-flux and the CSV's own per-row residual column.
    csv_rel_max = float(np.nanmax(mass["balance_rel_residual"]))
    csv_abs_max = float(np.nanmax(mass["balance_abs_residual"]))
    # Authoritative full-precision accounting from summary.json (the CSV keeps
    # a fixed number of decimals, which can round a 1e-13 residual to zero).
    sum_rel = float(summ.get("balance_rel_err", float("nan")))
    sum_abs = float(summ.get("balance_abs_err", float("nan")))
    bal_ok = rel_flux <= BAL_TOL and csv_rel_max <= BAL_TOL and sum_rel <= BAL_TOL
    record("mass balance <= 0.1%", bal_ok,
           f"dM={dm:.12f} Q={q:.12f} |dM-Q|(csv)={resid:.3e} rel/Q={rel_flux:.3e}; "
           f"summary abs_err={sum_abs:.3e} rel_err={sum_rel:.3e}; "
           f"csv_max_rel={csv_rel_max:.3e}")

    # Independent cross-check of final total mass against the Python oracle.
    ref_mass_arr = np.genfromtxt(ref_mass, delimiter=",", names=True)
    m_ref_final = float(ref_mass_arr["total_mass"][-1])
    m_cpp_final = float(summ["mass_final"])
    mass_diff = abs(m_cpp_final - m_ref_final)
    record("final mass vs independent reference", mass_diff <= 5.0e-3,
           f"cpp Mf={m_cpp_final:.8f} ref Mf={m_ref_final:.8f} diff={mass_diff:.3e}")

    # ---- 4. memory at 256k points ---------------------------------------
    mem_dir = os.path.join(RUNS, "mem")
    mem_log = os.path.join(RUNS, "mem_run.log")
    code, rss_kb, _ = run_measured_rss(
        [BIN, MEM_CONF, "--out-dir", mem_dir], mem_log)
    mem_summary = os.path.join(mem_dir, "summary.json")
    self_rss = None
    if os.path.exists(mem_summary):
        with open(mem_summary, encoding="utf-8") as f:
            self_rss = json.load(f).get("peak_rss_kb")
    mem_ok = code == 0 and rss_kb <= MEM_LIMIT_KB
    record("256k peak RSS <= 128 MiB", mem_ok,
           f"wait4 ru_maxrss={rss_kb} KiB ({rss_kb/1024:.1f} MiB), "
           f"solver self-reported={self_rss} KiB, limit={MEM_LIMIT_KB} KiB, exit={code}")

    # Also exercise exactly 256000 points (alternative reading of "256k").
    mem256000_dir = os.path.join(RUNS, "mem256000")
    code2, rss2_kb, _ = run_measured_rss(
        [BIN, MEM_CONF, "--N", "256000", "--out-dir", mem256000_dir],
        os.path.join(RUNS, "mem256000.log"))
    record("256000-point peak RSS <= 128 MiB",
           code2 == 0 and rss2_kb <= MEM_LIMIT_KB,
           f"ru_maxrss={rss2_kb} KiB ({rss2_kb/1024:.1f} MiB), exit={code2}")

    # ---- 5. ASan + UBSan at flip == sample time --------------------------
    asan_dir = os.path.join(RUNS, "asan_flip")
    asan_log = os.path.join(RUNS, "asan_flip.log")
    asan_env = os.environ.copy()
    asan_env["ASAN_OPTIONS"] = ("detect_leaks=1:abort_on_error=1:"
                                "halt_on_error=1:print_stats=0")
    os.makedirs(asan_dir, exist_ok=True)
    logf = open(asan_log, "w+", encoding="utf-8")
    p = subprocess.Popen([BIN_ASAN, FLIP_CONF, "--out-dir", asan_dir],
                          cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT,
                          env=asan_env)
    pid, status, _ru = os.wait4(p.pid, 0)
    logf.flush()
    with open(asan_log, encoding="utf-8", errors="replace") as f:
        asan_out = f.read()
    logf.close()
    asan_code = os.waitstatus_to_exitcode(status)
    sanitizer_hit = any(s in asan_out for s in
                        ("ERROR: AddressSanitizer", "runtime error:",
                         "AddressSanitizer:DEADLYSIGNAL", "SUMMARY: AddressSanitizer",
                         "LeakSanitizer", "UndefinedBehaviorSanitizer"))
    flip_probes = os.path.join(asan_dir, "probes.csv")
    flip_rows = 0
    saw_flip_row = False
    if os.path.exists(flip_probes):
        arr = np.genfromtxt(flip_probes, delimiter=",", names=True)
        flip_rows = 0 if arr is None else int(len(arr))
        if arr is not None and len(arr):
            saw_flip_row = bool(np.any(np.abs(arr["time"] - 4.0) < 1e-9))
    asan_ok = asan_code == 0 and not sanitizer_hit and saw_flip_row
    record("ASan/UBSan clean when flip == sample time", asan_ok,
           f"exit={asan_code} sanitizer_report={sanitizer_hit} probe_rows={flip_rows} "
           f"flip_t=4_row={saw_flip_row}; log={asan_log}")
    if not asan_ok:
        print("---- ASan log tail ----")
        print("\n".join(asan_out.splitlines()[-40:]))
        print("-----------------------")

    # ASan run of the full canonical schedule as extra coverage.
    asan_canon_dir = os.path.join(RUNS, "asan_canon")
    asan_canon_log = os.path.join(RUNS, "asan_canon.log")
    code_ac, _rss_ac, out_ac = run_measured_rss(
        [BIN_ASAN, CONF, "--out-dir", asan_canon_dir], asan_canon_log)
    hit_ac = any(s in out_ac for s in
                 ("ERROR: AddressSanitizer", "runtime error:",
                  "AddressSanitizer:DEADLYSIGNAL", "SUMMARY: AddressSanitizer",
                  "LeakSanitizer"))
    record("ASan/UBSan clean on canonical 3-phase run",
           code_ac == 0 and not hit_ac, f"exit={code_ac} report={hit_ac}")

    # ---- 6. JSON config parity -------------------------------------------
    json_dir = os.path.join(RUNS, "json")
    rj = run([BIN, JSON_CONF, "--out-dir", json_dir])
    json_ok = rj.returncode == 0 and os.path.exists(os.path.join(json_dir, "probes.csv"))
    json_diff = None
    if json_ok:
        jp = read_probes(os.path.join(json_dir, "probes.csv"))
        cp2 = read_probes(canon_probes)
        if jp is not None and cp2 is not None and len(jp) == len(cp2):
            json_diff = max(float(np.abs(jp[f"probe_{k}"] - cp2[f"probe_{k}"]).max())
                            for k in range(n_probes))
            json_ok = json_diff < 1e-9
    record("JSON config parses and matches .conf", json_ok,
           f"max probe diff conf-vs-json={json_diff}")

    return summary(time.time() - t0)


def summary(elapsed: float | None = None) -> int:
    print("\n================ acceptance summary ================")
    n_pass = sum(1 for _, ok, _ in results if ok)
    for name, ok, detail in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" +
              (f"  [{detail}]" if detail and not ok else ""))
    if elapsed is not None:
        print(f"  ({n_pass}/{len(results)} gates passed in {elapsed:.1f}s)")
    print("======================================================")
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
