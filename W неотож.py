#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pure W: three separate FESTIM 2.x TDS calculations versus measured D2 spectrum.

Only FESTIM solves implantation, diffusion, trapping, detrapping, and TDS.
Numpy/matplotlib read/export/plot and compare real FESTIM solver outputs.

Three interpretable ONE-VARIABLE-AT-A-TIME trial cases:
A: baseline, E_det=1.00 eV, n_t=0.10% W atomic concentration;
B: change ONLY E_det to 0.95 eV;
C: change ONLY n_t to 0.05% W atomic concentration.

Other physically uncertain inputs unchanged across all cases, including
sigma=6.02 nm (trial), implantation flux=2.8e17 D/m2/s (trial), rest time=0.
D/W reflection and mean stopping depth interpolated from Eckstein IPP 9/132.
The comparison is over temperatures of the measured CSV only (301-1101 K),
although FESTIM integrates full 300-1500 K ramp at 2 K/s.

Run from the script directory:
    python "W неотож.py"
    python "W неотож.py" --check-setup
    python "W неотож.py" --plots-only
    python "W неотож.py" --recalculate-all
"""

from __future__ import annotations

import os
import sys
if sys.platform == "darwin":
    os.environ.setdefault("FI_PROVIDER", "tcp")
    os.environ.setdefault("FI_TCP_IFACE", "en0")
    if os.path.isfile("/usr/bin/clang"):
        os.environ["CC"] = "/usr/bin/clang"
        os.environ["LDSHARED"] = "/usr/bin/clang -bundle -undefined dynamic_lookup"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import json
import math
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -------------------------------------------------------------------
# Experimentally specified values
# -------------------------------------------------------------------
THICKNESS_M = 500e-6
T_IMPLANT_K = 300.0
T_FINAL_K = 1500.0
HEATING_RATE_K_S = 2.0
INCIDENT_FLUENCE_D_M2 = 1.0e21             # atoms D/m2
ENERGY_LABEL_EV = 667.0                    # eV per D atom; confirmed by user
NO_PRE_ANNEAL = True
CHANNEL = "D2"                               # no HD added to comparison

# -------------------------------------------------------------------
# Trial assumptions which MUST NOT be presented as measured values
# -------------------------------------------------------------------
INCIDENT_FLUX_D_M2_S = 2.8e17               # NOT confirmed for this exposure
REFLECTION_COEFF_D = 0.546                 # Eckstein, 0 deg, 667 eV/atom (interpolated)
SPUTTER_YIELD_W_PER_D = 0.00395            # Eckstein, sputtered W per incident D
ECKSTEIN_MEAN_DEPTH_M = 12.54e-9           # Eckstein, interpolated mean stopping depth
IMPLANTED_FRACTION = 1.0 - REFLECTION_COEFF_D
GAUSSIAN_SIGMA_M = 6.02e-9                  # ASSUMED width, NOT Eckstein data
GAUSSIAN_CENTER_M = 12.228245871888134e-9 # fitted to exact truncated Gaussian mean
REST_TIME_S = 0.0                          # unknown experiment waiting time
TRAP_ATOMIC_FRACTION = 1.0e-3               # provisional, 0.1% of W sites
DETRAPPING_ENERGY_EV = 1.0                  # provisional
PREF_DETRAP_S = 1.0e13
CAPTURE_LENGTH_M = 1.1e-10
D0_H_M2_S = 4.1e-7                           # literature Frauenfelder H in W
D0_D_M2_S = D0_H_M2_S / math.sqrt(2.0)    # isotope scaling approximation
E_DIFFUSION_EV = 0.39
ATOM_DENSITY_W_M3 = 6.3e28
AVOGADRO = 6.02214076e23

# All coefficients except the two trial trap parameters are strictly identical.
# This isolates the interpretation of changes in each model TDS spectrum.
CASES = (
    dict(id="A", slug="case_A_baseline", E_p_eV=1.00, trap_frac=1e-3,
         change="Исходный вариант"),
    dict(id="B", slug="case_B_lower_Ep", E_p_eV=0.95, trap_frac=1e-3,
         change="Изменена только энергия освобождения"),
    dict(id="C", slug="case_C_lower_Nt", E_p_eV=1.00, trap_frac=5e-4,
         change="Изменена только концентрация ловушек"),
)
COMPARISON_FIG = "02_TDS_W_D2_3_variants_FIXED.png"
INVENTORY_FIG = "03_FESTIM_inventory_during_TDS.png"
COMPARISON_CSV = "05_FESTIM_three_cases_comparison.csv"
COMPARISON_JSON = "05_FESTIM_three_cases_comparison.json"

FILE_DEFAULT = "pure W_300K_1e21D_667eV - эталон.csv"
DEFAULT_OUT = "W_TDS_3_VARIANTS_results"
LEGACY_OUT = "W_TDS_500um_ECKSTEIN_results"
PROGRAM_VERSION = "W-TDS-3-variants-FINAL-plot-2026-11-30"


class FEstimProgressReporter:
    """Observe FESTIM's *completed* export timestamps; never solve any PDE.

    FESTIM SurfaceFlux.t is appended during post-processing after each step.
    Reading that list in a small separate thread does not alter solver state.
    Percentages refer to simulated time within each phase, NOT remaining
    wall-clock computing time. The monitor also provides a heartbeat while
    FESTIM is taking a long time to complete one step.
    """

    def __init__(self, export, t_implant, t_start, t_end, interval_s=5.0):
        self.export = export
        self.t_implant = float(t_implant)
        self.t_start = float(t_start)
        self.t_end = float(t_end)
        self.interval_s = float(interval_s)
        self.stopped = threading.Event()
        self.thread = None
        self.started_wall = None

    def start(self):
        print("[FESTIM] Начинаю расчёт. Индикатор показывает только завершённые шаги.", flush=True)
        self.started_wall = time.monotonic()
        self.thread = threading.Thread(target=self._run, name="festim-progress", daemon=True)
        self.thread.start()

    def _latest_completed_time(self):
        # The array is maintained by FESTIM; never write to it.
        times = getattr(self.export, "t", None)
        try:
            return float(times[-1]) if times is not None and len(times) else None
        except (TypeError, ValueError, IndexError, AttributeError):
            return None

    def _format_progress(self, t):
        if t is None:
            return "ожидание первого завершённого шага FESTIM"
        if t < self.t_implant - 1e-7:
            pct = min(100., max(0., 100. * t / self.t_implant))
            return f"Облучение: {pct:5.1f}%  |  t={t:.2f}/{self.t_implant:.2f} с (расчётное время)"
        if self.t_start > self.t_implant and t < self.t_start - 1e-7:
            pct = 100. * (t - self.t_implant) / (self.t_start - self.t_implant)
            return f"Выдержка: {pct:5.1f}%  |  t={t:.2f} с"
        if t < self.t_start - 1e-7:
            return f"Облучение завершено  |  t={t:.2f} с"
        pct = min(100., max(0., 100. * (t - self.t_start) / (self.t_end - self.t_start)))
        temp_k = min(T_FINAL_K, T_IMPLANT_K + HEATING_RATE_K_S * (t - self.t_start))
        return f"ТДС: {pct:5.1f}%  |  T={temp_k:.1f} К / {T_FINAL_K:.0f} К  |  нагрев={t-self.t_start:.1f} с"

    def _run(self):
        while not self.stopped.wait(self.interval_s):
            t = self._latest_completed_time()
            elapsed = time.monotonic() - self.started_wall
            print(f"[FESTIM] {self._format_progress(t)}  |  выполняется {elapsed:.0f} с", flush=True)

    def stop(self, success=True):
        self.stopped.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        t = self._latest_completed_time()
        if success:
            print(f"[FESTIM] Вычисление завершено: {self._format_progress(t)}", flush=True)
        else:
            print(f"[FESTIM] Расчёт прерван: {self._format_progress(t)}", flush=True)


def experiment_data(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        if not {"Temperature", "Desorption flux"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV must contain 'Temperature;Desorption flux'")
        rows = [(float(r["Temperature"].replace(",", ".")),
                 float(r["Desorption flux"].replace(",", ".")))
                for r in reader if r.get("Temperature") and r.get("Desorption flux")]
    data = np.array(rows, dtype=float)
    if data.ndim != 2 or data.shape[0] < 3 or not np.isfinite(data).all():
        raise ValueError("Experimental CSV: not enough finite points")
    data = data[np.argsort(data[:, 0])]
    if not np.all(np.diff(data[:, 0]) > 0):
        raise ValueError("Repeated/non-increasing temperature in CSV")
    return data[:, 0], data[:, 1]


def mesh_vertices():
    # 500 µm across the entire real specimen, heavily refined at implantation surface.
    parts = (
        np.linspace(0, 30e-9, 251),
        np.linspace(30e-9, 1e-6, 225),
        np.linspace(1e-6, 20e-6, 201),
        np.linspace(20e-6, 100e-6, 151),
        np.linspace(100e-6, THICKNESS_M, 201),
    )
    x = np.concatenate((parts[0], *(v[1:] for v in parts[1:])))
    if np.any(np.diff(x) <= 0) or x[-1] != THICKNESS_M:
        raise AssertionError("Mesh bounds/ordering failed")
    return x


def gaussian_truncated_mean():
    """Mean of Gaussian conditioned to 0<x<L; m != mean due to truncation."""
    m, s, L = GAUSSIAN_CENTER_M, GAUSSIAN_SIGMA_M, THICKNESS_M
    norm = gaussian_norm()
    e0 = math.exp(-0.5*(m/s)**2)
    eL = math.exp(-0.5*((L-m)/s)**2)
    return m + (s*s/norm)*(e0-eL)


def gaussian_norm():
    # Analytic integral of Gaussian on semi-infinite slab, normalized to [0,L].
    m, s, L = GAUSSIAN_CENTER_M, GAUSSIAN_SIGMA_M, THICKNESS_M
    z0 = -m / (math.sqrt(2) * s)
    zL = (L - m) / (math.sqrt(2) * s)
    return s * math.sqrt(math.pi / 2) * (math.erf(zL) - math.erf(z0))


def setup_time():
    if not (0 <= IMPLANTED_FRACTION <= 1):
        raise ValueError("Implanted fraction must be in [0,1]")
    if INCIDENT_FLUX_D_M2_S <= 0 or HEATING_RATE_K_S <= 0:
        raise ValueError("Flux and heating rate must be positive")
    if not math.isclose(gaussian_truncated_mean(), ECKSTEIN_MEAN_DEPTH_M,
                        rel_tol=0, abs_tol=0.003e-9):
        raise AssertionError("Truncated Gaussian mean differs from Eckstein value")
    t_imp = INCIDENT_FLUENCE_D_M2 / INCIDENT_FLUX_D_M2_S
    t_start = t_imp + REST_TIME_S
    t_end = t_start + (T_FINAL_K - T_IMPLANT_K) / HEATING_RATE_K_S
    return t_imp, t_start, t_end


def temperature(t, t_start):
    t = np.asarray(t, dtype=float)
    return np.where(t <= t_start, T_IMPLANT_K,
                    T_IMPLANT_K + HEATING_RATE_K_S * (t - t_start))


def nice_plot_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.right": False, "axes.spines.top": False,
        "savefig.facecolor": "white", "axes.grid": True,
        "grid.alpha": 0.23,
    })


def prepare_experiment(exp_T, exp_flux_raw, signal_unit, out, csv_path):
    """Record measured data unchanged; do not create the removed input charts."""
    t_imp, t_start, t_end = setup_time()
    integral_raw = float(np.trapezoid(exp_flux_raw, exp_T) / HEATING_RATE_K_S)
    integral_positive = float(np.trapezoid(np.maximum(exp_flux_raw, 0), exp_T) / HEATING_RATE_K_S)
    diagnostics = dict(
        experimental_file=str(csv_path),
        n_experimental_points=len(exp_T),
        T_min_K=float(exp_T.min()), T_max_K=float(exp_T.max()),
        peak_temperature_K=float(exp_T[np.argmax(exp_flux_raw)]),
        peak_measured_signal=float(exp_flux_raw.max()),
        negative_samples=int(np.count_nonzero(exp_flux_raw < 0)),
        heating_rate_K_s=HEATING_RATE_K_S,
        heating_duration_s=(T_FINAL_K-T_IMPLANT_K)/HEATING_RATE_K_S,
        irradiation_duration_s=t_imp,
        assumed_rest_time_s=REST_TIME_S,
        reflection_particle_Eckstein_interpolated=REFLECTION_COEFF_D,
        sputter_yield_W_per_D_Eckstein_interpolated=SPUTTER_YIELD_W_PER_D,
        mean_stopping_depth_Eckstein_nm=ECKSTEIN_MEAN_DEPTH_M*1e9,
        gaussian_sigma_ASSUMED_nm=GAUSSIAN_SIGMA_M*1e9,
        gaussian_center_for_truncated_mean_nm=GAUSSIAN_CENTER_M*1e9,
        gaussian_actual_mean_nm=gaussian_truncated_mean()*1e9,
        implanted_fluence_before_diffusion_D_m2=INCIDENT_FLUENCE_D_M2*IMPLANTED_FRACTION,
        equivalent_W_sputtered_thickness_nm=SPUTTER_YIELD_W_PER_D*INCIDENT_FLUENCE_D_M2/ATOM_DENSITY_W_M3*1e9,
        signal_unit_interpretation=signal_unit,
        integrated_as_given_per_m2=integral_raw,
        integrated_positive_signal_per_m2=integral_positive,
        note="Experimental file stops before 1500 K; model beyond it is unvalidated. Integral uses measured range only.",
    )
    (out / "01_experiment_summary.json").write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False), encoding="utf-8")
    return diagnostics



# Remove only unused preview plots. Existing single-case data are preserved.
OBSOLETE_PREVIEW_FIGURES = (
    "01_experiment_and_300_1500K_ramp.png",
    "01b_input_gaussian_profile_NOT_FESTIM.png",
)

def remove_obsolete_preview_figures(out):
    for name in OBSOLETE_PREVIEW_FIGURES:
        (out / name).unlink(missing_ok=True)


def load_csv_columns(path, cols):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(cols).issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: отсутствуют столбцы {cols}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Пустой файл результатов FESTIM: {path}")
    arrays = tuple(np.asarray([float(r[k]) for r in rows], dtype=float) for k in cols)
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError(f"Нечисловые или бесконечные результаты FESTIM: {path}")
    return arrays


def matching_cache(out, case, legacy=False):
    """Strictly compare physical inputs before using previously saved FESTIM output.

    This is especially important when reusing the OLD baseline output.
    It prevents silent comparison of different fluxes or heating programs.
    """
    p = out / "04_FESTIM_summary.json"
    if not (p.exists() and (out / "02_FESTIM_TDS_300_to_1500K.csv").exists()
            and (out / "03_FESTIM_full_history.csv").exists()):
        return False
    try:
        q = json.loads(p.read_text(encoding="utf-8"))
        numeric = (
            ("trap_density_at_fraction_assumption", case["trap_frac"]),
            ("detrap_energy_eV_assumption", case["E_p_eV"]),
            ("incident_flux_assumption_D_m2_s", INCIDENT_FLUX_D_M2_S),
            ("implanted_fraction_Eckstein_interpolated", IMPLANTED_FRACTION),
            ("Eckstein_mean_stopping_depth_m", ECKSTEIN_MEAN_DEPTH_M),
            ("implant_center_m_assumption", GAUSSIAN_CENTER_M),
            ("implant_sigma_m_assumption", GAUSSIAN_SIGMA_M),
            ("TDS_duration_s", (T_FINAL_K-T_IMPLANT_K)/HEATING_RATE_K_S),
            ("fluence_incident_D_m2", INCIDENT_FLUENCE_D_M2),
        )
        for k, wanted in numeric:
            if k not in q or not math.isclose(float(q[k]), wanted, rel_tol=1e-9, abs_tol=1e-14):
                return False
        if not math.isclose(float(q.get("TDS_ending_temperature_K", -1)), T_FINAL_K):
            return False
        # Legacy summary did not record waiting time: require old default 0 s.
        if legacy:
            if REST_TIME_S != 0:
                return False
        else:
            if not math.isclose(float(q.get("assumed_rest_time_s", -1)), REST_TIME_S):
                return False
            if q.get("case_id") != case["id"]:
                return False
        # Confirm actual FESTIM data extend to heating T=1500 K.
        tds_T, _ = load_csv_columns(
            out / "02_FESTIM_TDS_300_to_1500K.csv",
            ("T_K", "D_flux_front_atoms_m2_s"))
        if len(tds_T) < 3 or tds_T[-1] < T_FINAL_K-0.1:
            return False
        return True
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def read_case_exports(case_dir):
    T, front = load_csv_columns(
        case_dir / "02_FESTIM_TDS_300_to_1500K.csv",
        ("T_K", "D_flux_front_atoms_m2_s"))
    t, hist_T, mobile, trapped = load_csv_columns(
        case_dir / "03_FESTIM_full_history.csv",
        ("time_s", "T_K", "inventory_mobile_D_m2", "inventory_trapped_D_m2"))
    if (len(T) < 3 or np.any(np.diff(T) < 0) or np.any(np.diff(t) < -1e-8)):
        raise ValueError(f"Нарушена последовательность результатов FESTIM: {case_dir}")
    return dict(T=T, front=front, t=t, hist_T=hist_T, mobile=mobile, trapped=trapped)


def make_comparison(exp_T, exp_flux_raw, signal_unit, out):
    """Only compare curves exported by the three *real* FESTIM solver runs."""
    nice_plot_style()
    exp_lo, exp_hi = float(exp_T.min()), float(exp_T.max())
    factor = 1.0 if signal_unit == "D_atoms" else 0.5
    exp_peak_K = float(exp_T[np.argmax(exp_flux_raw)])
    scale = 1e17
    colors = {"A": "#356b9e", "B": "#b26731", "C": "#7457ad"}
    stats = []
    data_all = {}
    for case in CASES:
        data = read_case_exports(out / case["slug"])
        data_all[case["id"]] = data
        # Interpolate for quantitative comparison ONLY, never for physics.
        T, f = data["T"], data["front"] * factor
        unique_T, idx = np.unique(T, return_index=True)
        f = f[idx]
        if unique_T[0] > exp_lo + 0.5 or unique_T[-1] < exp_hi - 0.5:
            raise ValueError(f"{case['id']}: неполное покрытие температуры эксперимента")
        interp = np.interp(exp_T, unique_T, f)
        rmse = float(np.sqrt(np.mean((interp-exp_flux_raw)**2)))
        mae = float(np.mean(np.abs(interp-exp_flux_raw)))
        peak_T = float(exp_T[np.argmax(interp)])
        neg = int(np.count_nonzero(data["front"] < -1e-7))
        exp_integral = float(np.trapezoid(exp_flux_raw, exp_T)/HEATING_RATE_K_S)
        model_integral = float(np.trapezoid(interp, exp_T)/HEATING_RATE_K_S)
        st = dict(case=case["id"], change=case["change"],
                  detrapping_E_p_eV=case["E_p_eV"],
                  trap_fraction_W=case["trap_frac"], trap_percent_W=100*case["trap_frac"],
                  rmse_atoms_m2_s=rmse, rmse_in_1e17=rmse/scale,
                  mae_atoms_m2_s=mae, T_peak_model_in_measured_range_K=peak_T,
                  T_peak_experiment_K=exp_peak_K, delta_peak_K=peak_T-exp_peak_K,
                  experimental_integral_D_atoms_m2=exp_integral,
                  model_front_integral_over_measured_range_D_atoms_m2=model_integral,
                  relative_integral_difference=(model_integral/exp_integral-1 if exp_integral else None),
                  negative_front_flux_count=neg)
        stats.append(st)
    best = min(stats, key=lambda x:x["rmse_atoms_m2_s"])
    print(f"[Сравнение] Наименьшее среднеквадратичное отклонение: "
          f"вариант {best['case']} ({best['rmse_in_1e17']:.3g} × 10^17 D/(м²·с)). "
          "Это не доказывает единственности параметров.", flush=True)

    fig, ax = plt.subplots(figsize=(12.7, 7.3))
    ax.plot(exp_T, exp_flux_raw / scale, color="#171c24", lw=2.0,
            label="ТДС: эксперимент (D₂)", zorder=10)
    for case in CASES:
        data=data_all[case["id"]]
        tds_mask=(data["T"] >= exp_lo) & (data["T"] <= exp_hi)
        ax.plot(data["T"][tds_mask], data["front"][tds_mask] * factor / scale,
                color=colors[case["id"]], lw=2.4, linestyle="-",
                label=(rf"FESTIM: $E_p={case['E_p_eV']:.2f}$ эВ; "
                       rf"$n_t={100*case['trap_frac']:.2f}\%\,n_W$"))
    ax.axhline(0, color="#868686", lw=0.7)
    ax.set(xlim=(exp_lo,exp_hi), xlabel="Температура, К",
           ylabel=(r"Поток D (канал D$_2$), $10^{17}$ атомов/(м$^2$ с)"
                    if signal_unit=="D_atoms" else
                    r"Поток D$_2$, $10^{17}$ молекул/(м$^2$ с)"),
           title="ТДС D₂ чистого вольфрама (500 мкм)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#dddddd",
              fontsize=10)
    fig.subplots_adjust(bottom=0.16, top=0.92, left=0.12, right=0.97)
    fig.text(0.12, 0.085,
             r"$E_p$ — энергия освобождения дейтерия из ловушки; "
             r"$n_t$ — концентрация ловушек.",
             fontsize=10, color="#444444")
    fig.text(0.12, 0.043,
             r"$n_W$ — концентрация атомов W; $n_t$ указана в процентах от $n_W$.",
             fontsize=9.6, color="#555555")
    fig.savefig(out / COMPARISON_FIG, dpi=210, bbox_inches="tight")
    plt.close(fig)
    # Old single-curve figure must not remain beside the new comparison.
    (out / "02_experiment_vs_FESTIM_300_to_1500K.png").unlink(missing_ok=True)
    (out / "02_experiment_vs_FESTIM_three_cases.png").unlink(missing_ok=True)

    with (out / COMPARISON_CSV).open("w", encoding="utf-8", newline="") as h:
        w=csv.DictWriter(h, fieldnames=list(stats[0].keys()))
        w.writeheader(); w.writerows(stats)
    (out / COMPARISON_JSON).write_text(json.dumps({
        "best_of_these_three_by_RMSE":best["case"],
        "experimental_signal_unit": signal_unit,
        "comparison_temperature_range_K":[exp_lo,exp_hi],
        "metric": "RMSE (no fitting, no smoothing) of front-surface D flux at measured temperatures",
        "note": "Three trial parameter cases, not an optimized fit. Negative experimental baseline kept. "
                "Changing trap parameters may alter both position and intensity; surface recombination neglected.",
        "cases":stats}, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats, data_all


def plot_baseline_inventory(out, data):
    """A single readable logarithmic inventory plot for the baseline, TDS only."""
    nice_plot_style()
    t_imp, t_start, _ = setup_time()
    mask=data["t"] >= t_start-1e-7
    temp=data["hist_T"][mask]
    mobile=data["mobile"][mask]
    trapped=data["trapped"][mask]
    total=mobile+trapped
    invalid={}
    def positive(y, name):
        invalid[name]=int(np.count_nonzero(y<=0))
        return np.where(y>0,y,np.nan)
    fig,ax=plt.subplots(figsize=(11.5,6.6),constrained_layout=True)
    a,=ax.plot(temp,positive(mobile,"mobile"),color="#2775a6",lw=1.9,label="Подвижный D")
    b,=ax.plot(temp,positive(trapped,"trapped"),color="#da8d2a",lw=2.8,label="Захваченный D")
    c,=ax.plot(temp,positive(total,"total"),color="#282828",lw=1.7,
               ls=(0,(3,4)),label="Суммарное удержание",zorder=4)
    ax.set_yscale("log")
    ax.set(xlim=(T_IMPLANT_K,T_FINAL_K),xlabel="Температура, К",
           ylabel=r"Количество дейтерия, атомов/м$^2$",
           title="Удержание дейтерия в чистом вольфраме")
    ax.legend(handles=[a,b,c],loc="best",frameon=False)
    ax.grid(which="minor",axis="y",alpha=0.1)
    if any(invalid.values()):
        print("[График 03] Нулевые/отрицательные величины не показаны:",invalid,flush=True)
    fig.savefig(out/INVENTORY_FIG,dpi=205)
    plt.close(fig)


def draw_only_real_festim(exp_T, exp_flux_raw, signal_unit, out):
    stats, data = make_comparison(exp_T, exp_flux_raw, signal_unit, out)
    plot_baseline_inventory(out, data["A"])
    print("[Графики] Сохранены:", COMPARISON_FIG, "и", INVENTORY_FIG,flush=True)
    return stats


def reuse_original_baseline_if_valid(root):
    """Reuse a verified FESTIM run A from prior output, if inputs match.

    Search the legacy single-case output folder next to this script, NOT just the
    new output folder. Copying physical solver results is not recomputation.
    """
    base = CASES[0]
    target = root / base["slug"]
    if matching_cache(target, base):
        print("[A] Найден собственный проверенный расчёт FESTIM:", target, flush=True)
        return True

    legacy_root = Path(__file__).resolve().parent / LEGACY_OUT
    candidates = (
        (root, True),
        (legacy_root / base["slug"], False),
        (legacy_root, True),
    )
    for candidate, legacy in candidates:
        if candidate.resolve() == target.resolve():
            continue
        if not matching_cache(candidate, base, legacy=legacy):
            continue
        target.mkdir(parents=True, exist_ok=True)
        for name in ("02_FESTIM_TDS_300_to_1500K.csv", "03_FESTIM_full_history.csv"):
            shutil.copy2(candidate / name, target / name)
        summary = json.loads((candidate / "04_FESTIM_summary.json").read_text(encoding="utf-8"))
        summary.update(case_id="A", case_change=base["change"],
                       assumed_rest_time_s=REST_TIME_S,
                       copied_from_verified_festim_cache=str(candidate.resolve()))
        (target / "04_FESTIM_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[A] Перенесены настоящие результаты FESTIM из:",
              candidate.resolve(), flush=True)
        return True
    return False


def create_visible_results_tree(root):
    """Create all visible folders BEFORE invoking any FESTIM solve."""
    root.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        (root / case["slug"]).mkdir(parents=True, exist_ok=True)
    info = [
        "Три варианта ТДС чистого W — результаты FESTIM 2.x",
        "Версия программы: " + PROGRAM_VERSION,
        "Из папки со скриптом запустите: python \"W неотож.py\"",
        "Каждая папка case_* — отдельный физический расчёт FESTIM.",
        "Наличие папки не означает, что расчёт уже выполнен!",
        "",
        "A: E_p = 1.00 эВ, n_t = 0.10% атомов W",
        "B: E_p = 0.95 эВ, n_t = 0.10% атомов W",
        "C: E_p = 1.00 эВ, n_t = 0.05% атомов W",
        "",
        "После расчётов появится: " + COMPARISON_FIG,
        "Для повторного построения графиков: --plots-only",
    ]
    (root / "00_ЧТО_ГДЕ.txt").write_text("\n".join(info) + "\n", encoding="utf-8")


def run_festim(exp_T, exp_flux_raw, signal_unit, out, case, progress_interval=5.0):
    # ONLY these 2 trap parameters are varied between independent FESTIM solves.
    trap_fraction = case["trap_frac"]
    E_p_eV = case["E_p_eV"]
    print(f"[{case['id']}] FESTIM: Eₚ={E_p_eV:.2f} эВ, nₜ={100*trap_fraction:.2f}% N_W",flush=True)
    print("[2/4] Настройка физической модели FESTIM...", flush=True)
    try:
        import festim as F
        import ufl
    except ImportError as exc:
        raise RuntimeError(
            "FESTIM/FEniCSx is absent in this Python environment. "
            "Run this in your working festim-introduction conda environment; "
            "for just the experiment and ramp use --only-experiment. "
            "No substitute physics solver will be used."
        ) from exc

    t_imp, t_start, t_end = setup_time()
    x = mesh_vertices()
    model = F.HydrogenTransportProblem(element_immobile="DG")
    model.mesh = F.Mesh1D(vertices=x)
    mat = F.Material(D_0=D0_D_M2_S, E_D=E_DIFFUSION_EV)
    bulk = F.VolumeSubdomain1D(id=1, borders=[0, THICKNESS_M], material=mat)
    front = F.SurfaceSubdomain1D(id=1, x=0)
    rear = F.SurfaceSubdomain1D(id=2, x=THICKNESS_M)
    model.subdomains = [bulk, front, rear]

    mobile = F.Species("D_mobile")
    trapped = F.Species("D_trapped", mobile=False)
    model.species = [mobile, trapped]
    n_w_mol = ATOM_DENSITY_W_M3 / AVOGADRO
    n_t_mol = trap_fraction * n_w_mol
    empty = F.ImplicitSpecies(n=n_t_mol, others=[trapped])
    capture_k0 = D0_D_M2_S / (CAPTURE_LENGTH_M ** 2 * 6 * n_w_mol)
    model.reactions = [
        F.ArrheniusReaction(
            reactant=[mobile, empty], product=trapped,
            k_0=capture_k0, E_k=E_DIFFUSION_EV,
            p_0=PREF_DETRAP_S, E_p=E_p_eV,
            volume=bulk,
        )
    ]

    # Dose is in D ATOMS, not in D2 molecules; atomic flux / N_A -> mol.
    source_rate = (INCIDENT_FLUX_D_M2_S * IMPLANTED_FRACTION) / AVOGADRO
    norm = gaussian_norm()
    center, sigma = GAUSSIAN_CENTER_M, GAUSSIAN_SIGMA_M

    def implantation_source(x, t):
        beam = ufl.conditional(t < t_imp, source_rate, 0.0)
        gauss = ufl.exp(-0.5 * ((x[0] - center) / sigma) ** 2) / norm
        return beam * gauss

    model.sources = [F.ParticleSource(value=implantation_source, volume=bulk, species=mobile)]
    model.boundary_conditions = [
        F.FixedConcentrationBC(subdomain=front, value=0, species=mobile),
        F.FixedConcentrationBC(subdomain=rear, value=0, species=mobile),
    ]

    def heating_program(t):
        return T_IMPLANT_K if t <= t_start else T_IMPLANT_K + HEATING_RATE_K_S * (t - t_start)

    model.temperature = heating_program
    milestones = sorted(set([t_imp, t_start, t_end]))
    model.settings = F.Settings(atol=1e-10, rtol=1e-9, final_time=t_end, max_iterations=50)
    model.settings.stepsize = F.Stepsize(
        initial_value=1e-5,
        growth_factor=1.25,
        cutback_factor=0.5,
        target_nb_iterations=4,
        max_stepsize=lambda t: (min(10.0, max(0.01, 0.05 * t)) if t < t_start else 0.25),
        milestones=milestones,
    )

    flux_front = F.SurfaceFlux(surface=front, field=mobile)
    flux_back = F.SurfaceFlux(surface=rear, field=mobile)
    inventory_mobile = F.TotalVolume(field=mobile, volume=bulk)
    inventory_trapped = F.TotalVolume(field=trapped, volume=bulk)
    model.exports = [flux_front, flux_back, inventory_mobile, inventory_trapped]

    print("[3/4] Инициализация FESTIM (сетка, уравнения, решатель)...", flush=True)
    print("[FESTIM] Облучение:", round(t_imp, 3), "с; ТДС:",
          round(t_end - t_start, 3), "с; нагрев 300 → 1500 К", flush=True)
    print("[FESTIM] Eckstein R_N =", REFLECTION_COEFF_D,
          "; средняя глубина =", ECKSTEIN_MEAN_DEPTH_M * 1e9,
          "нм; пробная сигма =", GAUSSIAN_SIGMA_M * 1e9, "нм", flush=True)
    # Use one progress display: our reporter reads *completed* FESTIM steps.
    # This is only an indicator; model.run() is the ONLY physics solver.
    model.show_progress_bar = False
    model.initialise()
    print("[4/4] FESTIM решает уравнения. Индикатор обновляется каждые",
          f"{progress_interval:g} с.", flush=True)
    reporter = FEstimProgressReporter(flux_front, t_imp, t_start, t_end,
                                     interval_s=progress_interval)
    reporter.start()
    success = False
    try:
        model.run()  # All particle-transport and trapping physics: ONLY FESTIM.
        success = True
    finally:
        reporter.stop(success=success)
    print("[FESTIM] Подготовка и сохранение результатов...", flush=True)

    t = np.asarray(flux_front.t, dtype=float)
    flux0 = np.asarray(flux_front.data, dtype=float) * AVOGADRO  # D atoms/(m2 s)
    fluxL = np.asarray(flux_back.data, dtype=float) * AVOGADRO
    total = flux0 + fluxL
    mobile_d = np.asarray(inventory_mobile.data, dtype=float) * AVOGADRO
    trapped_d = np.asarray(inventory_trapped.data, dtype=float) * AVOGADRO
    if not (len(t) == len(flux0) == len(fluxL) == len(mobile_d) == len(trapped_d)):
        raise RuntimeError("FESTIM exports have inconsistent time arrays")
    T = temperature(t, t_start)
    is_tds = t >= t_start - 1e-7
    tt, TT = t[is_tds] - t_start, T[is_tds]
    F_front, F_back, F_all = flux0[is_tds], fluxL[is_tds], total[is_tds]
    if len(tt) < 3:
        raise RuntimeError("Not enough FESTIM output points in the heating stage")

    output_csv = out / "02_FESTIM_TDS_300_to_1500K.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["T_K", "TDS_time_s", "D_flux_front_atoms_m2_s", "D_flux_back_atoms_m2_s",
                    "D_flux_total_atoms_m2_s", "D2_front_molecules_m2_s",
                    "D2_back_molecules_m2_s", "D2_total_molecules_m2_s"])
        for row in zip(TT, tt, F_front, F_back, F_all, F_front/2, F_back/2, F_all/2):
            w.writerow([f"{q:.10g}" for q in row])
    with (out / "03_FESTIM_full_history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "T_K", "surface_D_atoms_m2_s", "rear_D_atoms_m2_s",
                    "inventory_mobile_D_m2", "inventory_trapped_D_m2"])
        for row in zip(t, T, flux0, fluxL, mobile_d, trapped_d):
            w.writerow([f"{q:.10g}" for q in row])


    negatives = {"front": int(np.count_nonzero(F_front < -1e-7)),
                 "rear": int(np.count_nonzero(F_back < -1e-7)),
                 "total": int(np.count_nonzero(F_all < -1e-7))}
    summary = {
        "model_is_provisional": True,
        "case_id": case["id"],
        "case_change": case["change"],
        "assumed_rest_time_s": REST_TIME_S,
        "model_source": "FESTIM 2.x; no independent physical solver",
        "TDS_ending_temperature_K": T_FINAL_K,
        "TDS_duration_s": float(t_end-t_start),
        "fluence_incident_D_m2": INCIDENT_FLUENCE_D_M2,
        "incident_flux_assumption_D_m2_s": INCIDENT_FLUX_D_M2_S,
        "implanted_fraction_Eckstein_interpolated": IMPLANTED_FRACTION,
        "reflection_particle_Eckstein_interpolated": REFLECTION_COEFF_D,
        "sputter_yield_W_per_D_Eckstein_interpolated": SPUTTER_YIELD_W_PER_D,
        "Eckstein_mean_stopping_depth_m": ECKSTEIN_MEAN_DEPTH_M,
        "implant_center_m_assumption": GAUSSIAN_CENTER_M,
        "implant_sigma_m_assumption": GAUSSIAN_SIGMA_M,
        "gaussian_actual_truncated_mean_m": gaussian_truncated_mean(),
        "trap_density_at_fraction_assumption": trap_fraction,
        "detrap_energy_eV_assumption": E_p_eV,
        "front+back_total_released_D_m2": float(np.trapezoid(F_all, tt)),
        "front_released_D_m2": float(np.trapezoid(F_front, tt)),
        "back_released_D_m2": float(np.trapezoid(F_back, tt)),
        "TDS_start_inventory_D_m2": float((mobile_d+trapped_d)[is_tds][0]),
        "TDS_peak_total_K": float(TT[np.argmax(F_all)]),
        "TDS_peak_total_D_atoms_m2_s": float(np.max(F_all)),
        "experimental_peak_K": float(exp_T[np.argmax(exp_flux_raw)]),
        "TDS_final_inventory_D_m2": float((mobile_d+trapped_d)[is_tds][-1]),
        "unphysical_negative_flux_counts": negatives,
        "warning": "Validate mesh/time convergence, conservation, source parameters and flux calibration before physical interpretation",
    }
    (out / "04_FESTIM_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("FESTIM output:", output_csv)
    print("FESTIM TDS integrated D atoms/m2:", f"{summary['front+back_total_released_D_m2']:.4e}")
    print("Negative-flux points (numerical check):", negatives)
    print("[FESTIM] Численные результаты варианта сохранены в:", out.resolve(), flush=True)
    return summary


def main():
    global INCIDENT_FLUX_D_M2_S, REST_TIME_S
    parser=argparse.ArgumentParser(description="Три разных физических расчёта FESTIM для ТДС чистого W")
    parser.add_argument("--csv", type=Path, default=Path(__file__).resolve().parent/FILE_DEFAULT)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent/DEFAULT_OUT)
    parser.add_argument("--plots-only", action="store_true", help="Только графики по 3 готовым наборам результатов FESTIM")
    parser.add_argument("--check-setup", action="store_true", help="Проверить CSV и создать папки без физических расчётов FESTIM")
    parser.add_argument("--recalculate-all", action="store_true", help="Запустить FESTIM для всех трёх случаев заново")
    parser.add_argument("--progress-interval",type=float,default=5.0,help="Интервал вывода состояния в секундах")
    parser.add_argument("--signal-unit",choices=("D_atoms","D2_molecules"),default="D_atoms",
                        help="Единицы сигнала канала D2: атомы D или молекулы D2 (по умолчанию D_atoms)")
    parser.add_argument("--flux",type=float,default=INCIDENT_FLUX_D_M2_S,
                        help="Входящий поток атомов D/(м2·с), предварительный")
    parser.add_argument("--rest",type=float,default=REST_TIME_S,
                        help="Задержка перед нагревом, с; предварительно 0")
    args=parser.parse_args()
    if args.recalculate_all and args.plots_only:
        parser.error("--plots-only несовместим с --recalculate-all")
    if args.check_setup and (args.plots_only or args.recalculate_all):
        parser.error("--check-setup нельзя сочетать с --plots-only и --recalculate-all")
    if not (math.isfinite(args.progress_interval) and args.progress_interval>0):
        parser.error("--progress-interval должен быть положительным")
    if not (math.isfinite(args.flux) and args.flux>0 and math.isfinite(args.rest) and args.rest>=0):
        parser.error("--flux > 0 и --rest >= 0")
    INCIDENT_FLUX_D_M2_S=args.flux
    REST_TIME_S=args.rest
    create_visible_results_tree(args.out)
    print("=" * 70, flush=True)
    print("[ВЕРСИЯ]", PROGRAM_VERSION, flush=True)
    print("[ЗАПУЩЕН ФАЙЛ]", Path(__file__).resolve(), flush=True)
    print("[НОВАЯ ПАПКА РЕЗУЛЬТАТОВ]", args.out.resolve(), flush=True)
    print("[Созданы папки]", ", ".join(c["slug"] for c in CASES), flush=True)
    print("=" * 70, flush=True)
    if not args.csv.is_file():
        parser.error(f"Не найден экспериментальный CSV: {args.csv}")
    remove_obsolete_preview_figures(args.out)
    print("[Эксперимент] Загружаю реальные точки D₂...",flush=True)
    exp_T,exp_y=experiment_data(args.csv)
    prepare_experiment(exp_T,exp_y,args.signal_unit,args.out,args.csv)
    print(f"[Эксперимент] {len(exp_T)} точек, {exp_T.min():.2f}–{exp_T.max():.2f} К, "
          f"пик {exp_T[np.argmax(exp_y)]:.2f} К; FESTIM рассчитывает до 1500 К.",flush=True)
    print("[Варианты] По одной изменённой величине:",flush=True)
    for case in CASES:
        print(f"  {case['id']}: Eₚ={case['E_p_eV']:.2f} эВ; "
              f"nₜ={100*case['trap_frac']:.2f}% N_W — {case['change']}",flush=True)

    if args.check_setup:
        print("[ПРОВЕРКА ОК] CSV прочитан, три папки созданы. FESTIM не запускался.", flush=True)
        return

    if not args.plots_only:
        for index,case in enumerate(CASES,1):
            target=args.out/case["slug"]
            print(f"\n========== Случай {index}/3: {case['id']} ==========",flush=True)
            if not args.recalculate_all:
                if case["id"]=="A" and reuse_original_baseline_if_valid(args.out):
                    continue
                if matching_cache(target,case):
                    print(f"[{case['id']}] Проверенные результаты FESTIM уже существуют, повтор не нужен.",flush=True)
                    continue
            target.mkdir(parents=True,exist_ok=True)
            # Always run each missing physics scenario in FESTIM (NO surrogate solver).
            run_festim(exp_T,exp_y,args.signal_unit,target,case,args.progress_interval)
    else:
        print("[Графики] Использую три ранее рассчитанных сценария FESTIM.",flush=True)
        missing=[case["id"] for case in CASES if not matching_cache(args.out/case["slug"],case)]
        if missing:
            if missing==["A"] and reuse_original_baseline_if_valid(args.out):
                missing=[]
            if missing:
                raise FileNotFoundError(
                    "Нет проверенных файлов FESTIM для вариантов "+", ".join(missing)+
                    ". Запустите python 'W неотож.py' без --plots-only.")

    draw_only_real_festim(exp_T,exp_y,args.signal_unit,args.out)
    print("[Готово] Три спектра FESTIM сопоставлены с экспериментом.", flush=True)
    print("[ГОТОВЫЙ ГРАФИК]", (args.out / COMPARISON_FIG).resolve(), flush=True)
    print("[ПАПКА]", args.out.resolve(), flush=True)

if __name__=="__main__":
    main()
