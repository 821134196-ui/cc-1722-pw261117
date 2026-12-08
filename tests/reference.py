#!/usr/bin/env python3
"""Independent fine-step / fine-grid reference for the 1D advection-diffusion
reversal solver.

This is a deliberately separate implementation from the C++ solver:
  * face-flux finite volume assembly (J at N+1 faces, cell balance);
  * classical RK4 time integration;
  * optional grid refinement (--N-mult) and second-order central advection
    (--adv central) for a high-accuracy PDE reference, or same-grid upwind
    (--adv upwind) with very fine steps to isolate time-stepping/BC logic.

It reads the same key=value or JSON config as the C++ binary and writes a
probe CSV with the identical column layout (time,probe_0,...).

Usage:
  python3 reference.py configs/reversal.conf build/ref_fine.csv \
      --N-mult 4 --dt-factor 16 --adv central
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np


# ---------------------------------------------------------------------------
# Config parsing (small subset matching src/config.cpp conventions)
# ---------------------------------------------------------------------------

def _norm(k: str) -> str:
    return k.strip().lower().replace("-", "_").replace(" ", "_").replace(".", "_")


def _bool(v: str) -> bool:
    return v.strip().lower() in ("true", "1", "yes", "on")


def _strip_inline_comment(line: str) -> str:
    for i, ch in enumerate(line):
        if ch in "#;":
            return line[:i]
        if ch == "/" and i + 1 < len(line) and line[i + 1] == "/":
            return line[:i]
    return line


def parse_conf(text: str) -> dict:
    cfg = {
        "L": 1.0, "N": 400, "D": 2.0e-4, "c_initial": 0.0,
        "dt": 0.02, "cfl": 0.25, "dt_max": 0.05, "scheme": "cn",
        "sample_dt": 5.0, "sample_endpoints": True,
        "phases": [], "probes": [], "sample_times": [],
    }
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = _strip_inline_comment(raw).strip()
        if not line or line[0] in "#;" or line.startswith("//") or line.startswith("["):
            continue
        if "=" not in line:
            raise ValueError(f"line {lineno}: no '=' in {raw!r}")
        key, val = line.split("=", 1)
        key = _norm(key)
        val = val.strip()
        try:
            if key in ("l", "length", "domain_length", "lx"):
                cfg["L"] = float(val)
            elif key in ("n", "n_cells", "n_points", "n_grid", "grid_points", "cells"):
                cfg["N"] = int(float(val))
            elif key in ("d", "diffusivity", "diffusion", "diffusion_coefficient"):
                cfg["D"] = float(val)
            elif key in ("c_initial", "initial_concentration", "c0", "initial_c"):
                cfg["c_initial"] = float(val)
            elif key in ("dt", "time_step", "timestep", "step"):
                cfg["dt"] = float(val)
            elif key in ("cfl", "courant"):
                cfg["cfl"] = float(val)
            elif key in ("dt_max", "max_dt"):
                cfg["dt_max"] = float(val)
            elif key == "scheme":
                cfg["scheme"] = val.lower()
            elif key in ("sample_dt", "output_dt", "sampling_dt", "sample_interval",
                         "output_interval"):
                cfg["sample_dt"] = float(val)
            elif key in ("sample_times", "samples", "output_times"):
                cfg["sample_times"] = [float(x) for x in val.split(",") if x.strip()]
            elif key in ("probes", "probe_positions", "probe_x"):
                cfg["probes"] = [float(x) for x in val.split(",") if x.strip()]
            elif key == "probe":
                cfg["probes"].append(float(val))
            elif key == "sample_endpoints":
                cfg["sample_endpoints"] = _bool(val)
            elif key == "phase":
                parts = [p.strip() for p in val.split(",")]
                if len(parts) < 4:
                    raise ValueError(f"phase line needs t0,t1,u,c_in: {raw!r}")
                phase = {
                    "t0": float(parts[0]), "t1": float(parts[1]),
                    "u": float(parts[2]), "c_in": float(parts[3]),
                    "name": parts[4] if len(parts) > 4 and parts[4] else "",
                    "zero_bc": parts[5] if len(parts) > 5 and parts[5] else "noflux",
                }
                cfg["phases"].append(phase)
        except ValueError as e:
            raise ValueError(f"line {lineno}: {e}") from None
    if not cfg["phases"]:
        raise ValueError("no phases in config")
    return cfg


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    stripped = text.lstrip()
    if stripped.startswith("{"):
        data = json.loads(text)
        cfg = parse_conf("")  # defaults
        mapping = {
            "length": "L", "l": "L", "domain_length": "L",
            "n_cells": "N", "n_points": "N", "n": "N", "grid_points": "N",
            "diffusivity": "D", "diffusion": "D", "diffusion_coefficient": "D",
            "c_initial": "c_initial", "initial_concentration": "c_initial", "c0": "c_initial",
            "dt": "dt", "time_step": "dt", "cfl": "cfl", "dt_max": "dt_max",
            "scheme": "scheme", "sample_dt": "sample_dt", "output_dt": "sample_dt",
            "sample_times": "sample_times", "probes": "probes",
            "sample_endpoints": "sample_endpoints",
        }
        for k, v in data.items():
            nk = _norm(k)
            if nk == "phases":
                cfg["phases"] = []
                for p in v:
                    cfg["phases"].append({
                        "t0": float(p.get("t0", p.get("start", 0.0))),
                        "t1": float(p.get("t1", p.get("end", 0.0))),
                        "u": float(p.get("u", p.get("velocity", 0.0))),
                        "c_in": float(p.get("c_in", p.get("inlet_concentration", 0.0))),
                        "name": str(p.get("name", "")),
                        "zero_bc": str(p.get("zero_bc", "noflux")),
                    })
            elif nk in mapping:
                cfg[mapping[nk]] = v
        return cfg
    return parse_conf(text)


def resolve_samples(cfg: dict) -> list[float]:
    T = max(p["t1"] for p in cfg["phases"])
    samples = list(cfg["sample_times"])
    if not samples and cfg["sample_dt"] > 0:
        t = 0.0
        while t < T - 1e-12:
            samples.append(t)
            t += cfg["sample_dt"]
        samples.append(T)
    if cfg["sample_endpoints"]:
        samples += [0.0, T]
    samples = sorted(set(round(t, 12) for t in samples))
    return samples


# ---------------------------------------------------------------------------
# Reference discretization
# ---------------------------------------------------------------------------

def phase_boundary_modes(ph: dict):
    """Return (left_dir, cL, right_dir, cR) matching the C++ semantics."""
    u, cin, zb = ph["u"], ph["c_in"], ph.get("zero_bc", "noflux")
    if u > 0:
        return True, cin, False, 0.0
    if u < 0:
        return False, 0.0, True, cin
    if zb == "left":
        return True, cin, False, 0.0
    if zb == "right":
        return False, 0.0, True, cin
    if zb in ("both", "fixed", "dirichlet"):
        return True, cin, True, cin
    return False, 0.0, False, 0.0


def make_rhs(L: float, N: int, D: float, ph: dict, adv: str):
    dx = L / N
    alpha = D / dx
    beta = 2.0 * alpha
    u = ph["u"]
    left_dir, cL, right_dir, cR = phase_boundary_modes(ph)

    def rhs(c: np.ndarray) -> np.ndarray:
        J = np.empty(N + 1)
        # Diffusive interior faces f=1..N-1: Jd[f] = D/dx (c[f-1]-c[f])
        J[1:N] = alpha * (c[:-1] - c[1:])
        # Boundary diffusive faces (half-cell distance -> 2D/dx)
        J[0] = beta * (cL - c[0]) if left_dir else 0.0
        J[N] = beta * (c[N - 1] - cR) if right_dir else 0.0

        # Advective fluxes
        if adv == "central":
            J[1:N] += u * 0.5 * (c[:-1] + c[1:])
        else:  # upwind
            if u >= 0:
                J[1:N] += u * c[:-1]
            else:
                J[1:N] += u * c[1:]
        # Left boundary advection
        if u > 0:
            J[0] += u * cL          # prescribed inlet
        elif u < 0:
            J[0] += u * c[0]        # outflow, upwind cell
        # Right boundary advection
        if u > 0:
            J[N] += u * c[N - 1]    # outflow
        elif u < 0:
            J[N] += u * cR          # new inlet at the right
        return (J[:-1] - J[1:]) / dx

    def boundary_net_flux(c: np.ndarray) -> float:
        """J_L - J_R evaluated with the same face definitions (for balance)."""
        # Recompute boundary faces only (cheap enough for diagnostics).
        jl = (beta * (cL - c[0]) if left_dir else 0.0)
        jr = (beta * (c[N - 1] - cR) if right_dir else 0.0)
        if u > 0:
            jl += u * cL
            jr += u * c[N - 1]
        elif u < 0:
            jl += u * c[0]
            jr += u * cR
        return jl - jr

    return rhs, boundary_net_flux, dx


def sample_probe(c: np.ndarray, L: float, N: int, x: float) -> float:
    dx = L / N
    x_first = 0.5 * dx
    x_last = L - 0.5 * dx
    if N == 1:
        return float(c[0])
    if x <= x_first:
        return float(c[0] + (x - x_first) / dx * (c[1] - c[0]))
    if x >= x_last:
        return float(c[N - 1] + (x - x_last) / dx * (c[N - 1] - c[N - 2]))
    i = int(math.floor((x - 0.5 * dx) / dx))
    i = max(0, min(i, N - 2))
    x_left = (i + 0.5) * dx
    w = max(0.0, min(1.0, (x - x_left) / dx))
    return float(c[i] * (1.0 - w) + c[i + 1] * w)


def rk4_step(c, h, rhs):
    k1 = rhs(c)
    k2 = rhs(c + 0.5 * h * k1)
    k3 = rhs(c + 0.5 * h * k2)
    k4 = rhs(c + h * k3)
    return c + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def run_reference(cfg: dict, n_mult: int, dt_factor: int, adv: str):
    L = float(cfg["L"])
    N = int(cfg["N"]) * int(n_mult)
    D = float(cfg["D"])
    probes = [float(x) for x in cfg["probes"]]
    samples = resolve_samples(cfg)
    T = max(p["t1"] for p in cfg["phases"])

    # Event grid: phase boundaries + sample times.
    events = {0.0, T}
    for p in cfg["phases"]:
        events.add(float(p["t0"]))
        events.add(float(p["t1"]))
    events.update(samples)
    events = sorted(events)

    c = np.full(N, float(cfg["c_initial"]), dtype=np.float64)
    dx = L / N
    mass0 = dx * float(c.sum())
    flux_cum = 0.0
    mass_rows = []

    def probe_row(t):
        return [t] + [sample_probe(c, L, N, x) for x in probes]

    rows = [probe_row(0.0)]
    mass_rows.append((0.0, float(c.sum()) * dx, 0.0, 0.0))

    dt_base = float(cfg["dt"]) if float(cfg["dt"]) > 0 else 0.0
    for e in range(len(events) - 1):
        a, b = events[e], events[e + 1]
        length = b - a
        if length <= 0:
            continue
        mid = 0.5 * (a + b)
        ph = next(p for p in cfg["phases"] if p["t0"] - 1e-12 <= mid <= p["t1"] + 1e-12)
        rhs, jnet, _ = make_rhs(L, N, D, ph, adv)

        # Step target: refine the config step by dt_factor, then always cap
        # by RK4 stability limits (explicit integration).  The caps are
        # conservative: diffusion lambda_max ~ 4D/dx^2 (RK4 real bound 2.78),
        # central advection |lambda|max ~ |u|/dx (imaginary bound 2.82).
        if dt_base > 0:
            target = dt_base / max(1, dt_factor)
        else:
            target = float(cfg["dt_max"])
        u_abs = abs(float(ph["u"]))
        h_diff = 0.25 * dx * dx / D if D > 0.0 else float("inf")
        h_adv = 0.5 * dx / u_abs if u_abs > 0.0 else float("inf")
        target = min(target, float(cfg["dt_max"]), h_diff, h_adv)
        n_sub = max(1, int(math.ceil(length / target - 1e-12)))
        h = length / n_sub

        for _ in range(n_sub):
            j_old = jnet(c)
            c = rk4_step(c, h, rhs)
            j_new = jnet(c)
            # Trapezoidal boundary accumulation (consistent diagnostic).
            flux_cum += h * 0.5 * (j_old + j_new)

        if any(abs(b - t) <= 1e-9 * max(1.0, abs(t)) for t in samples):
            rows.append(probe_row(b))
            m = float(c.sum()) * dx
            mass_rows.append((b, m, m - mass0, flux_cum))

    return np.array(rows), mass_rows, (N, dx, mass0, flux_cum, float(c.sum()) * dx)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("out_csv")
    ap.add_argument("--N-mult", type=int, default=4)
    ap.add_argument("--dt-factor", type=int, default=16)
    ap.add_argument("--adv", choices=["central", "upwind"], default="central")
    ap.add_argument("--out-mass", default="")
    args = ap.parse_args()

    cfg = load_config(args.config)
    rows, mass_rows, info = run_reference(cfg, args.N_mult, args.dt_factor, args.adv)
    n, dx, mass0, flux_cum, massf = info

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    header = "time," + ",".join(f"probe_{i}" for i in range(len(cfg["probes"])))
    np.savetxt(args.out_csv, rows, delimiter=",", header=header, comments="",
               fmt="%.10f")

    if args.out_mass:
        with open(args.out_mass, "w", encoding="utf-8") as f:
            f.write("time,total_mass,mass_change,cum_boundary_flux\n")
            for t, m, dm, q in mass_rows:
                f.write(f"{t:.10f},{m:.10f},{dm:.10f},{q:.10f}\n")

    resid = abs((massf - mass0) - flux_cum)
    scale = max(abs(flux_cum), abs(massf - mass0), 1e-300)
    print(f"reference: N={n} dx={dx:.3e} adv={args.adv} "
          f"rows={rows.shape[0]} mass M0={mass0:.10f} Mf={massf:.10f} "
          f"Q={flux_cum:.10f} balance_rel={resid/scale:.3e}")
    print(f"reference probes -> {args.out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
