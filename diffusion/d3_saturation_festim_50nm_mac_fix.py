"""Трёхзонная 1D-модель B(50 нм)/W в FESTIM 2.x.

Это доработанная версия исходного d3_saturation_festim.py.
  Зона 1: 0–20 нм (B)
  Зона 2: 20–50 нм (B)
  Зона 3: 50 нм – 500 мкм (W)
  Толщина ВСЕГО образца: ровно 500 мкм.

Для каждой зоны отдельно меняется D_i/D_W: 10^-6, 10^-3, 1, 10^3, 10^6.
В остальных двух зонах D=D_W; всего 13 уникальных расчётов.

Получаем: N(доза), концентрации мобильного и захваченного D по глубине,
интегральное удержание по зонам, CSV с численными данными FESTIM.

Запуск: кнопка ▶ VS Code или python d3_saturation_festim_50nm_REVIEW_PATCH.py.
По умолчанию ONLY_PLOTS=True: читает совместимый кеш только для графиков,
не пересчитывает FESTIM и не перезаписывает численные данные.
Старый кеш читается ТОЛЬКО для графиков из results_50nm_FESTIM.
Результаты проверки сходимости сохраняются в отдельную папку runs/<параметры>.
Для нового численного расчёта поставьте ONLY_PLOTS=False.
График долей 10^-6 сохраняется также в results_50nm_FESTIM/02_zone_shares.png,
чтобы при открытии старого имени был виден новый результат, а не 10^6.
Нужно прежнее рабочее окружение FESTIM 2.x / FEniCSx (один MPI-процесс).

Важно: как в ИСХОДНОМ коде, изменение D_i меняет и коэффициент
захвата D в ловушки (k_i пропорционален D_i). Параметры ловушек
и остальные физические параметры не изменены.

Все уравнения диффузии и захвата решает FESTIM. NumPy и Matplotlib
используются только для построения сетки, обработки и вывода результатов.
"""
import os
import sys

# Настройки MPICH для Mac из исходного кода (до импорта FESTIM).
if sys.platform == "darwin":
    os.environ.setdefault("FI_PROVIDER", "tcp")
    os.environ.setdefault("FI_TCP_IFACE", "en0")

    # Xcode 27 SDK содержит arm64e.x1, которого могут не понимать
    # компоновщики из старого окружения conda-forge (ld64 / libtapi).
    # Для компиляции форм FFCx/CFFI выбираем системный Apple Clang.
    # Не влияет на физическую модель и вычисления FESTIM.
    if os.path.isfile("/usr/bin/clang"):
        os.environ["CC"] = "/usr/bin/clang"
        os.environ["LDSHARED"] = "/usr/bin/clang -bundle -undefined dynamic_lookup"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import ast
import csv
import hashlib
import json
import math
import dolfinx
from pathlib import Path

import festim as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import ufl
from dolfinx import fem
from petsc4py import PETSc

# Единая типографика графиков; шрифт поддерживает кириллицу.
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "semibold",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "savefig.facecolor": "white",
    })

# Исходные физические параметры (НЕ меняем).
T = 300.0
kT = 8.617333e-5 * T
DW = 4.1e-7 / np.sqrt(2) * np.exp(-0.39 / kT)
P = 1e13 * np.exp(-1.0 / kT)
FLUX, R, XM = 2.8e17, 0.083, 13.4e-9
NAT_B, NAT_W = 1.31e29, 6.3e28
K_B = 1 / ((8e-10)**2 * NAT_B)
K_W = 1 / ((1.1e-10)**2 * 6 * NAT_W)

# НОВАЯ геометрия: вся толщина 500 мкм, включая плёнку 50 нм.
H, Z1, L_TOTAL = 50e-9, 20e-9, 500e-6
BOUNDS = (0.0, Z1, H, L_TOTAL)
TRAPS = (0.3*NAT_B, 0.3*NAT_B, 1e-3*NAT_W)

# НОВОЕ: коэффициенты как меньше, так и больше D_W.
LEVELS = (1e-6, 1e-3, 1.0, 1e3, 1e6)
DOSES = 10.0**np.arange(17, 24.01, 0.25)
PROFILE_DOSES = (1e19, 1e21, 1e23, 1e24)
# Только нижняя граница для логарифмических графиков; расчёт FESTIM не меняется.
PLOT_MIN_CONC = 1e10  # D/м³
# Какое изменение D показывать на ЧЕТЫРЁХ диаграммах долей удержания.
# 1e-6 = уменьшение в миллион раз, 1e3 = увеличение в тысячу раз и т.д.
ZONE_SHARES_RATIO = 1e-6
# True — ТОЛЬКО построение из ранее сохранённых расчётов FESTIM.
# False — использовать кеш и досчитать недостающие варианты в FESTIM.
ONLY_PLOTS = True
# Уже рассчитанный кеш предыдущего кода разрешено читать только для
# графиков и диагностики. В НОВЫЙ расчёт этот кеш не переносится.
ALLOW_OLD_CACHE_PLOTS = True
# Дополнительная проверка баланса по двум поверхностным потокам FESTIM.
# Требует повторного расчёта и увеличивает время работы.
CHECK_SURFACE_BALANCE = False
# Параметры численного контроля (исходные значения сохранены).
MESH_REFINEMENT = 1
DT_FRACTION = 0.03
SOLVER_ATOL = 1e-14
# Каждый набор параметров проверки сходимости записывается в отдельную папку.
# Существующие результаты из OUT_BASE не перезаписываются.
OUT_BASE = Path(__file__).resolve().parent / "results_50nm_FESTIM"
RUN_TAG = (f"mesh{MESH_REFINEMENT}_dt{DT_FRACTION:g}_atol{SOLVER_ATOL:.0e}"
           f"_balance{int(CHECK_SURFACE_BALANCE)}")
OUT = OUT_BASE / "runs" / RUN_TAG
# Графики являются предварительными до подтверждения сходимости и баланса.
STATUS_TEXT = "ПРЕДВАРИТЕЛЬНО: сходимость не проверена"

# Масштабы исходного решателя.
X0, C0 = H, TRAPS[0]
MAX_STEP_ATTEMPTS = 16
MAX_STEPS_PER_DOSE = 200000


def make_mesh():
    """Границы 20 и 50 нм точно совпадают с узлами сетки."""
    x = np.r_[np.linspace(0, Z1, 160*MESH_REFINEMENT+1),
              np.linspace(Z1, H, 240*MESH_REFINEMENT+1)[1:]].tolist()
    while x[-1] < BOUNDS[-1]:
        x.append(min(x[-1] + max(1e-9/MESH_REFINEMENT, .005*x[-1]/MESH_REFINEMENT), BOUNDS[-1]))
    x = np.array(x)
    if not np.all(np.diff(x) > 0):
        raise RuntimeError("Сетка содержит повторяющиеся координаты")
    return x


def make_model(d, transient=True):
    """Создаёт модель только средствами FESTIM."""
    model = F.HydrogenTransportProblem(
        element_immobile="DG", petsc_options={"snes_linesearch_type": "bt"})
    model.show_progress_bar = False
    model.mesh = F.Mesh1D(vertices=make_mesh()/X0)
    volumes = [F.VolumeSubdomain1D(
        id=i+1, borders=[v/X0 for v in BOUNDS[i:i+2]],
        material=F.Material(D_0=float(DW*d[i]/X0**2), E_D=0))
        for i in range(3)]
    front = F.SurfaceSubdomain1D(id=1, x=BOUNDS[0]/X0)
    back = F.SurfaceSubdomain1D(id=2, x=BOUNDS[-1]/X0)
    model.subdomains = [*volumes, front, back]
    mobile = F.Species("mobile_D")
    model.species = [mobile]
    model.temperature = T
    model.boundary_conditions = [
        F.FixedConcentrationBC(front, value=0, species=mobile),
        F.FixedConcentrationBC(back, value=0, species=mobile)]

    trapped = None
    if transient:
        trapped = F.Species("trapped_D", mobile=False)
        model.species.append(trapped)
        for i, vol in enumerate(volumes):
            free_sites = F.ImplicitSpecies(n=TRAPS[i]/C0, others=[trapped])
            # Сохраняем исходную зависимость захвата от локального D_i.
            model.reactions.append(F.ArrheniusReaction(
                reactant=[mobile, free_sites], product=trapped,
                k_0=float(DW*d[i]*(K_B if i < 2 else K_W)*C0), E_k=0,
                p_0=float(P), E_p=0, volume=vol))

    x = ufl.SpatialCoordinate(model.mesh.mesh)[0]*X0
    sigma = .48*XM
    # Интеграл гауссова источника перенормирован на НОВУЮ плёнку 0–50 нм.
    area = sigma*math.sqrt(math.pi/2)*(
        math.erf((H-XM)/(math.sqrt(2)*sigma)) -
        math.erf(-XM/(math.sqrt(2)*sigma)))
    source = (1-R)*FLUX/(area*C0) * ufl.exp(-.5*((x-XM)/sigma)**2)
    model.sources = [F.ParticleSource(value=source, volume=v, species=mobile)
                     for v in volumes[:2]]
    if transient and CHECK_SURFACE_BALANCE:
        # В FESTIM 2.x SurfaceFlux = интеграл(-D * grad(c) · n) по внешней
        # границе: положительный знак означает ВЫХОД из образца.
        # В наших нормированных переменных SI поток = value * C0 * X0.
        # Интерфейс и знак сверены с исходным кодом FESTIM 2.x,
        # но точность баланса ещё требует проверки реальным запуском.
        model.exports = [F.SurfaceFlux(field=mobile, surface=front),
                         F.SurfaceFlux(field=mobile, surface=back)]
    model.settings = F.Settings(
        transient=transient, final_time=DOSES[-1]/FLUX if transient else None,
        stepsize=1e-6 if transient else None,
        atol=SOLVER_ATOL, rtol=1e-9, max_iterations=40)
    model.initialise()
    if model.mesh.mesh.comm.size != 1:
        raise RuntimeError("Скрипт рассчитан на запуск одним MPI-процессом")
    # Проверяем в FEM/FESTIM, что перенормированный источник даёт
    # правильный интегральный поток после изменения толщины плёнки.
    source_flux = sum(float(fem.assemble_scalar(fem.form(
        source * model.dx(v.id))))*C0*X0 for v in volumes[:2])
    if abs(source_flux / ((1-R)*FLUX) - 1) > 1e-4:
        raise RuntimeError("После изменения толщины нарушена нормировка источника")
    return model, mobile, trapped, volumes


def integrate(model, concentration, volume):
    """Интеграл поля FEM по зоне (D/м² или D/(м²·с) для источника)."""
    return float(fem.assemble_scalar(fem.form(
        concentration * model.dx(volume.id))))*C0*X0


def stationary_retention(d):
    """Как в исходном коде: стационарное мобильное D и равновесные ловушки."""
    model, mobile, _, vols = make_model(d, transient=False)
    model.run()
    c = mobile.post_processing_solution
    total = sum(integrate(model, c, v) for v in vols)
    for i, v in enumerate(vols):
        k = DW*d[i]*(K_B if i < 2 else K_W)
        ct_eq = (TRAPS[i]/C0)*(k*C0*c)/(k*C0*c + P)
        total += integrate(model, ct_eq, v)
    return total


def save_profile(solution, discontinuous=False):
    """Координаты и физические значения непосредственно из поля FESTIM.

    Для DG сохраняем также cell_id и зону элемента: у общей границы
    совпадающие координаты могут иметь РАЗНЫЕ значения по обе стороны.
    """
    V = solution.function_space
    x = np.asarray(V.tabulate_dof_coordinates()[:, 0], dtype=float) * X0
    c = np.asarray(solution.x.array.real, dtype=float) * C0
    if x.size != c.size or not np.all(np.isfinite(c)):
        raise RuntimeError("Некорректные координаты или концентрации FESTIM")
    data = {"x_nm": [], "c_m3": []}
    cell_ids = np.full(x.size, -1, dtype=int)
    zones = np.zeros(x.size, dtype=int)
    if discontinuous:
        mesh = V.mesh
        ncells = mesh.topology.index_map(mesh.topology.dim).size_local
        for icell in range(ncells):
            dofs = V.dofmap.cell_dofs(icell)
            midpoint = float(np.mean(x[dofs]))
            zone = int(np.searchsorted(BOUNDS[1:-1], midpoint, side="right")) + 1
            cell_ids[dofs] = icell
            zones[dofs] = zone
        if np.any(cell_ids < 0):
            raise RuntimeError("Не удалось связать все DG-узлы с элементами")
    order = np.argsort(x, kind="stable")
    data["x_nm"] = (x[order]*1e9).tolist()
    data["c_m3"] = c[order].tolist()
    if discontinuous:
        data["cell_id"] = cell_ids[order].tolist()
        data["zone"] = zones[order].tolist()
    return data


def numerical_diagnostics(model, cm, ct, vols, retained):
    """Не меняет решение FESTIM; проверяет знаки и ёмкость ловушек.

    В отличие от сырых узловых минимумов, отрицательная масса считается
    интегралом отрицательной части по зонам на полях FEM.
    """
    arr_m = np.asarray(cm.x.array.real, dtype=float)*C0
    arr_t = np.asarray(ct.x.array.real, dtype=float)*C0
    neg_m = [integrate(model, ufl.max_value(-cm, 0.0), v) for v in vols]
    neg_t = [integrate(model, ufl.max_value(-ct, 0.0), v) for v in vols]
    over = [integrate(model, ufl.max_value(ct-TRAPS[i]/C0, 0.0), v)
            for i, v in enumerate(vols)]
    profile = save_profile(ct, discontinuous=True)
    trap_val = np.asarray(profile["c_m3"])
    zone = np.asarray(profile["zone"], dtype=int)
    site = np.asarray(TRAPS)[zone-1]
    return {
        "min_mobile_m3": float(arr_m.min()),
        "min_trapped_m3": float(arr_t.min()),
        "max_trapped_fraction_local": float(np.max(trap_val/site)),
        "negative_mobile_D_m2": float(sum(neg_m)),
        "negative_trapped_D_m2": float(sum(neg_t)),
        "negative_mass_fraction": float((sum(neg_m)+sum(neg_t))/max(abs(retained),1e-300)),
        "overfilled_traps_D_m2": float(sum(over)),
    }


def calculate(d):
    model, mobile, trapped, vols = make_model(d)
    cm = mobile.post_processing_solution
    ct = trapped.post_processing_solution
    x = cm.function_space.tabulate_dof_coordinates()[:, 0]*X0
    atomic_density = np.where(x < H, NAT_B, NAT_W)
    result = {"dose": [], "N": [], "fill": [],
              "N_mobile_by_zone": [], "N_trapped_by_zone": [],
              "profiles": {}, "diagnostics": [], "max_mobile_fraction": 0.0,
              "surface_balance": []}
    next_dt = 1e-6
    escaped_D_m2 = 0.0
    for dose in DOSES:
        target = dose/FLUX
        steps = 0
        while float(model.t) < target*(1-1e-13):
            steps += 1
            if steps > MAX_STEPS_PER_DOSE:
                raise RuntimeError("Слишком много шагов; проверьте сходимость")
            old_t = float(model.t)
            dt = min(next_dt, DT_FRACTION*max(old_t, 1e-4), target-old_t)
            old_u = model.u.x.array.copy()
            old_u_n = model.u_n.x.array.copy()
            for attempt in range(MAX_STEP_ATTEMPTS):
                model.dt.value = dt
                try:
                    model.iterate()  # численный шаг делает FESTIM
                    break
                except (PETSc.Error, RuntimeError, AssertionError) as exc:
                    model.u.x.array[:] = old_u
                    model.u_n.x.array[:] = old_u_n
                    model.t.value = old_t
                    dt /= 2
                    if attempt == MAX_STEP_ATTEMPTS - 1:
                        raise RuntimeError(
                            f"FESTIM не сошёлся при t={old_t:.5g} c, "
                            f"D/DW={d}, ошибка: {exc}") from exc
            if CHECK_SURFACE_BALANCE:
                fluxes = model.exports
                if len(fluxes) != 2:
                    raise RuntimeError("Не заданы два поверхностных потока FESTIM")
                # Значения обновляются при post_processing() после шага iterate().
                # В FESTIM 2.x data хранит рассчитанные значения SurfaceFlux,
                # t — времена их вычисления. Дополнительно проверяем синхронность.
                total_flux = 0.0
                for side, fl in zip(("front", "back"), fluxes):
                    if not fl.data or not fl.t:
                        raise RuntimeError(f"FESTIM не обновил поток {side} после шага")
                    if not np.isclose(float(fl.t[-1]), float(model.t), rtol=1e-9, atol=1e-9):
                        raise RuntimeError(f"У потока {side} неверное время экспорта")
                    value = float(fl.data[-1])
                    if not np.isfinite(value):
                        raise RuntimeError(f"Нечисловой поток {side} при t={float(model.t):g}")
                    total_flux += value
                    # Ограничиваем рост памяти для длинных расчётов.
                    fl.data.clear()
                    fl.t.clear()
                flux_SI = total_flux * C0 * X0
                # При c=0 на внешней стенке ожидается поток наружу >= 0.
                # Существенно отрицательный поток требует разбора решения,
                # а не смены знака/взятия модуля.
                if flux_SI < -1e-7 * (1-R) * FLUX:
                    raise RuntimeError(
                        f"Отрицательный суммарный выходящий поток {flux_SI:.4e} "
                        f"D/(м²·с) при t={float(model.t):.6g}; проверьте решение")
                escaped_D_m2 += flux_SI * dt
                if escaped_D_m2 < -1e-7 * (1-R) * FLUX * float(model.t):
                    raise RuntimeError("Накопленный выход дейтерия стал отрицательным")
            next_dt = 1.3*dt

        nm = [integrate(model, cm, v) for v in vols]
        nt = [integrate(model, ct, v) for v in vols]
        retained = sum(nm) + sum(nt)
        if not np.isfinite(retained) or not 0 <= retained <= (1-R)*dose*(1+1e-6):
            raise RuntimeError(f"Нарушен баланс внедрённого D при дозе {dose:g}")
        result["dose"].append(float(dose))
        result["N"].append(float(retained))
        result["N_mobile_by_zone"].append(nm)
        result["N_trapped_by_zone"].append(nt)
        result["fill"].append([nt[i]/(TRAPS[i]*(BOUNDS[i+1]-BOUNDS[i]))
                               for i in range(3)])
        fraction = float(np.max(cm.x.array.real*C0/atomic_density))
        result["max_mobile_fraction"] = max(result["max_mobile_fraction"], fraction)
        result["diagnostics"].append(numerical_diagnostics(model, cm, ct, vols, retained))
        if CHECK_SURFACE_BALANCE:
            injected = (1-R)*dose
            discrepancy = (retained + escaped_D_m2 - injected)/injected
            result["surface_balance"].append({
                "escaped_D_m2": float(escaped_D_m2),
                "relative_residual": float(discrepancy),
            })

        # Профили при четырёх дозах, для ВСЕХ 13 случаев.
        if any(np.isclose(dose, dp, rtol=1e-10) for dp in PROFILE_DOSES):
            result["profiles"][f"{dose:.6e}"] = {
                "mobile": save_profile(cm), "trapped": save_profile(ct, discontinuous=True)}

    # Стационарный расчёт оставляем из исходного файла.
    # Если не сойдётся, уже полученные нестационарные результаты сохраняем.
    try:
        result["steady_N"] = stationary_retention(d)
        result["deviation"] = abs(1-result["N"][-1]/result["steady_N"])
    except (PETSc.Error, RuntimeError, AssertionError, ZeroDivisionError) as exc:
        result["steady_N"] = None
        result["deviation"] = None
        result["steady_error"] = str(exc)
    return result


def case_name(d):
    if d == (1., 1., 1.):
        return "baseline"
    idx = next(i for i, value in enumerate(d) if value != 1.)
    return f"D{idx+1}_x{d[idx]:.0e}".replace("+", "p").replace("-", "m")


def cases_to_run():
    return list(dict.fromkeys(
        tuple(level if j == i else 1.0 for j in range(3))
        for i in range(3) for level in LEVELS))


# Цвета соответствуют значениям D_i/D_W на ВСЕХ графиках удержания.
DIFFUSIVITY_COLORS = {
    1e-6: "#2766b0", 1e-3: "#159482", 1.0: "#242b36",
    1e3: "#d78a29", 1e6: "#c83f4d",
}
# Цвета доз постоянны на ВСЕХ графиках профилей.
DOSE_COLORS = ("#2467a8", "#1b9c83", "#d88c2e", "#b13c53")
ZONE_NAMES = ("Бор, 0–20 нм", "Бор, 20–50 нм", "Вольфрам")
ZONE_COLORS = ("#4d82b5", "#e8a958", "#8f99a7")


def save_figure(fig, filename, dpi=190):
    """Сохраняет график только в PNG; PDF не создаёт."""
    # Метка одинакова на ВСЕХ PNG, включая диагностические.
    fig.text(.995, .006, STATUS_TEXT, ha="right", va="bottom",
             fontsize=8, color="#9a2434")
    fig.savefig(OUT / filename, dpi=dpi, facecolor="white")
    plt.close(fig)


def diffusivity_label(level):
    if level == 1:
        return r"$D_i = D_W$ (исходный)"
    power = int(round(math.log10(level)))
    return rf"$D_i = 10^{{{power}}} D_W$"


def case_title(d):
    if d == (1., 1., 1.):
        return r"Исходный случай: $D_1=D_2=D_3=D_W$"
    i = next(i for i, a in enumerate(d) if a != 1.)
    power = int(round(math.log10(d[i])))
    return rf"Изменён только $D_{i+1}=10^{{{power}}}D_W$"


def style_axis(ax, grid_axis="both"):
    ax.grid(which="major", axis=grid_axis, color="#d5dce5", lw=0.7, alpha=0.8)
    ax.grid(which="minor", axis=grid_axis, color="#e8ecf1", lw=0.4, alpha=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=3, color="#7e8999")


def draw(results):
    """Удержание: три зоны, одинаковая шкала и одна общая легенда."""
    fig, axes = plt.subplots(1, 3, figsize=(16.4, 5.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=.07, right=.985, top=.74, bottom=.29, wspace=.11)
    names = (
        "Приповерхностный слой бора\n0–20 нм",
        "Внутренний слой бора\n20–50 нм",
        "Вольфрамовая подложка\n50 нм – 500 мкм",
    )
    for i, ax in enumerate(axes):
        for level in LEVELS:
            d = tuple(level if j == i else 1.0 for j in range(3))
            if d not in results:
                continue
            r = results[d]
            ax.plot(r["dose"], r["N"], color=DIFFUSIVITY_COLORS[level],
                    lw=2.3 if level == 1 else 1.9,
                    ls="--" if level == 1 else "-", zorder=3 if level == 1 else 2)
        ax.set(xscale="log", yscale="log", xlabel=r"Доза облучения, D/м$^2$")
        ax.set_title(names[i], pad=12)
        style_axis(ax)
    axes[0].set_ylabel(r"Удержание дейтерия, D/м$^2$")
    fig.suptitle("Влияние диффузии в отдельных зонах на удержание дейтерия",
                 y=.965, fontsize=16, fontweight="bold")
    fig.text(.5, .855, "Плёнка B: 50 нм  |  Подложка W  |  Температура 300 K",
             ha="center", color="#566474", fontsize=10.5)
    handles = [Line2D([0], [0], lw=2.5 if lv == 1 else 2,
                      color=DIFFUSIVITY_COLORS[lv],
                      ls="--" if lv == 1 else "-", label=diffusivity_label(lv))
               for lv in LEVELS]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(.5, .145), fontsize=10.2, columnspacing=1.45)
    fig.text(.5, .065,
             r"В каждом столбце меняется только $D_i$ соответствующей зоны; в двух остальных $D=D_W$.",
             ha="center", fontsize=10, color="#596574")
    save_figure(fig, "01_d3_zone_sweep.png")


def zone_share_cases(level):
    """Исходный случай и три независимых изменения D в заданное число раз."""
    if level == 1 or level not in LEVELS:
        raise ValueError(f"ZONE_SHARES_RATIO={level:g}: должно быть одним из "
                         "1e-6, 1e-3, 1e3, 1e6")
    return ((1., 1., 1.), (level, 1., 1.),
            (1., level, 1.), (1., 1., level))


def draw_zone_shares(results):
    """Четыре диаграммы долей: ИМЕННО случаи с ZONE_SHARES_RATIO из кеша.

    Подписи формируются из тех же троек d, по которым читаются данные.
    Имя файла содержит степень, чтобы вариант 10^-6 не перезаписал 10^6.
    """
    selected = zone_share_cases(ZONE_SHARES_RATIO)
    suffix = f"1e{int(round(math.log10(ZONE_SHARES_RATIO))):+d}".replace("+", "plus").replace("-", "minus")
    print("График долей: выбранный множитель D_i/D_W =", f"{ZONE_SHARES_RATIO:.0e}", flush=True)

    fig, axes = plt.subplots(2, 2, figsize=(12.3, 8.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.095, right=.975, top=.84, bottom=.17,
                        hspace=.35, wspace=.16)
    diagnostics = []
    baseline = results.get((1., 1., 1.))
    baseline_n = None
    if baseline is not None:
        baseline_n = (np.asarray(baseline["N_mobile_by_zone"], dtype=float) +
                      np.asarray(baseline["N_trapped_by_zone"], dtype=float))
    for ax, d in zip(axes.flat, selected):
        ax.set(xscale="log", ylim=(0, 1),
               xlabel=r"Доза облучения, D/м$^2$")
        ax.set_title(case_title(d), fontsize=12, pad=10)
        style_axis(ax, grid_axis="y")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        print("  Панель:", case_title(d), "— ключ кеша:", ",".join(f"{v:g}" for v in d), flush=True)
        if d not in results:
            ax.text(.5, .5, "НЕТ РАСЧЁТА ДЛЯ ЭТОГО КОЭФФИЦИЕНТА",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=9, color="#a61d24", wrap=True)
            diagnostics.append(f"{case_name(d)}: отсутствует в кеше")
            continue
        r = results[d]
        n = (np.asarray(r["N_mobile_by_zone"], dtype=float) +
             np.asarray(r["N_trapped_by_zone"], dtype=float))
        if n.ndim != 2 or n.shape[1] != 3 or len(r["dose"]) != n.shape[0]:
            raise ValueError(f"Ошибочные размеры данных удержания: {case_name(d)}")
        totals = n.sum(axis=1, keepdims=True)
        shares = np.divide(n, totals, out=np.zeros_like(n), where=totals > 0)
        ax.stackplot(r["dose"], shares.T, colors=ZONE_COLORS, linewidth=0)
        if baseline_n is not None and d != (1., 1., 1.) and baseline_n.shape == n.shape:
            btot = baseline_n.sum(axis=1, keepdims=True)
            bshares = np.divide(baseline_n, btot, out=np.zeros_like(baseline_n), where=btot > 0)
            max_dif = float(np.max(np.abs(shares - bshares))) * 100
            msg = f"{case_name(d)}: максимальное отличие долей от исходных = {max_dif:.6g} процентных пункта"
            if np.array_equal(n, baseline_n):
                msg += "; ВНИМАНИЕ: массивы идентичны, проверьте кеш"
            diagnostics.append(msg)
            print("  ", msg, flush=True)
    axes[0, 0].set_ylabel("Доля удержания, %")
    axes[1, 0].set_ylabel("Доля удержания, %")
    fig.suptitle("Где накапливается дейтерий: доли удержания по зонам",
                 y=.97, fontsize=16, fontweight="bold")
    fig.text(.5, .91,
             rf"В каждом варианте меняется только один коэффициент: $D_i=10^{{{int(round(math.log10(ZONE_SHARES_RATIO)))}}}D_W$",
             ha="center", color="#596574", fontsize=10)
    handles = [Line2D([0], [0], color=color, lw=8, label=label)
               for color, label in zip(ZONE_COLORS, ZONE_NAMES)]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               bbox_to_anchor=(.5, .065), frameon=False, fontsize=10.5)
    filename = f"02_zone_shares_{suffix}.png"
    # Пишем также в КОРЕНЬ results_50nm_FESTIM: пользователь ранее
    # открывал 02_zone_shares.png именно оттуда и видел прежний 10^6.
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_BASE / filename, dpi=190, facecolor="white")
    fig.savefig(OUT_BASE / "02_zone_shares.png", dpi=190, facecolor="white")
    save_figure(fig, filename)
    print("АКТУАЛЬНЫЙ ГРАФИК 10^-6:", OUT_BASE / "02_zone_shares.png", flush=True)
    print("КОПИЯ С ОТДЕЛЬНЫМ ИМЕНЕМ:", OUT_BASE / filename, flush=True)
    (OUT / f"02_zone_shares_{suffix}_check.txt").write_text(
        "Выбрано D_i/D_W = " + f"{ZONE_SHARES_RATIO:.0e}" + "\n" +
        "\n".join(diagnostics) + "\n", encoding="utf-8")
    print("Новый график долей:", OUT / filename, flush=True)


def plot_depth_series(ax, x, c, kind, color, label, condition):
    """Для DG рисуем только узловые значения, не соединяя скачки линией."""
    shown = condition & np.isfinite(x) & np.isfinite(c) & (c >= PLOT_MIN_CONC)
    if kind == "trapped":
        # У DG соседние элементы могут иметь две разные концентрации при одном x.
        # Соединение точек породило бы ложные вертикальные/косые линии.
        ax.scatter(x[shown], c[shown], s=6, c=color, edgecolors="none",
                   alpha=.86, label=label, rasterized=True, zorder=3)
    else:
        # NaN разрывает линию, не соединяя точки через скрытые значения.
        keep_x = condition & np.isfinite(x)
        xx = x[keep_x]
        yy = np.where(shown[keep_x], c[keep_x], np.nan)
        ax.plot(xx, yy, lw=1.85, color=color,
                label=label, alpha=.94, zorder=3)


def draw_profiles(results):
    """Понятные профили: масштаб, зоны, порог отображения и общая легенда."""
    selected = {(1., 1., 1.)} | {
        tuple(level if j == i else 1.0 for j in range(3))
        for i in range(3) for level in (1e3, 1e6)}
    for d in cases_to_run():
        if d not in results or d not in selected:
            continue
        r = results[d]
        for kind, title in (("mobile", "Подвижный дейтерий"),
                            ("trapped", "Захваченный дейтерий")):
            fig, axes = plt.subplots(1, 2, figsize=(13.9, 6.1))
            # Оставляем свободное место НАД областями построения для подписей B1/B2/W.
            fig.subplots_adjust(left=.08, right=.985, top=.715, bottom=.29,
                                wspace=.19)
            axes[0].set(xlim=(0, 80), xscale="linear", yscale="log",
                        xlabel="Глубина от поверхности, нм")
            axes[1].set(xlim=(.1, L_TOTAL*1e9), xscale="log", yscale="log",
                        xlabel="Глубина от поверхности, нм (лог. шкала)")
            # Заголовки выше полосы обозначений, не пересекаются с B1/B2/W.
            axes[0].set_title("Приповерхностная область (0–80 нм)", pad=29)
            axes[1].set_title("Полная толщина образца (500 мкм)", pad=29)
            axes[0].set_ylabel(r"Концентрация дейтерия, D/м$^3$")
            # Материалы помечены светлыми фоновыми полосами.
            for ax in axes:
                left = 0 if ax is axes[0] else .1
                ax.axvspan(left, 20, facecolor="#e6f2fa", alpha=.7, zorder=0)
                ax.axvspan(20, 50, facecolor="#e9f5ec", alpha=.7, zorder=0)
                for interface in (20, 50):
                    ax.axvline(interface, color="#708090", ls=":", lw=1,
                               alpha=.9, zorder=2)
                style_axis(ax)
            # Подписи областей РАСПОЛОЖЕНЫ НАД графиками, а не поверх кривых.
            # На правом графике (логарифмическая шкала X) центры зон
            # выбираем как геометрические средние их границ.
            region_centers = (
                (10.0, 35.0, 65.0),
                (math.sqrt(.1*20), math.sqrt(20*50),
                 math.sqrt(50*(L_TOTAL*1e9))),
            )
            for ax, centers in zip(axes, region_centers):
                for x_center, region_name in zip(centers, ("B₁", "B₂", "W")):
                    ax.text(x_center, 1.015, region_name,
                            transform=ax.get_xaxis_transform(),
                            ha="center", va="bottom", fontsize=10,
                            color="#607386", clip_on=False, zorder=10)
            maxima = [PLOT_MIN_CONC * 10]
            for dose, color in zip(PROFILE_DOSES, DOSE_COLORS):
                snap = r["profiles"].get(f"{dose:.6e}")
                if snap is None:
                    continue
                data = snap[kind]
                x = np.asarray(data["x_nm"], dtype=float)
                c = np.asarray(data["c_m3"], dtype=float)
                valid = np.isfinite(c) & (c >= PLOT_MIN_CONC)
                if np.any(valid):
                    maxima.append(float(np.max(c[valid])))
                exponent = int(round(math.log10(dose)))
                label = rf"$10^{{{exponent}}}$ D/м$^2$"
                plot_depth_series(axes[0], x, c, kind, color, label, x <= 80)
                plot_depth_series(axes[1], x, c, kind, color, label, x >= .1)
            top = max(max(maxima)*1.8, PLOT_MIN_CONC*10)
            for ax in axes:
                ax.set_ylim(PLOT_MIN_CONC, top)
            fig.suptitle(f"Распределение: {title.lower()}",
                         y=.967, fontsize=16, fontweight="bold")
            fig.text(.5, .865, case_title(d), ha="center", fontsize=12, color="#39485a")
            fig.text(.5, .825, "Плёнка B: 0–50 нм  |  Подложка W: 50 нм – 500 мкм",
                     ha="center", color="#647083", fontsize=10)
            handles = [Line2D([0], [0], color=color,
                              lw=2, marker="o" if kind == "trapped" else None,
                              markersize=5, label=rf"$10^{{{int(round(math.log10(dose)))}}}$ D/м$^2$")
                       for dose, color in zip(PROFILE_DOSES, DOSE_COLORS)]
            fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
                       bbox_to_anchor=(.5, .145), fontsize=10,
                       title=r"Доза облучения, D/м$^2$", title_fontsize=10)
            note = (r"Нижний предел отображения: $10^{10}$ D/м$^3$; "
                    "отрицательные и меньшие значения не показаны.")
            if kind == "trapped":
                note += "  Поле DG показано точками без соединения через разрывы."
            fig.text(.5, .06, note, ha="center", color="#667184", fontsize=9)
            save_figure(fig, f"03_profile_{kind}_{case_name(d)}.png")

def export_csv(results):
    with (OUT/"zone_retention.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "D1_over_DW", "D2_over_DW", "D3_over_DW",
                    "dose_D_m2", "zone", "depth_start_nm", "depth_end_nm",
                    "N_mobile_D_m2", "N_trapped_D_m2", "N_total_D_m2",
                    "zone_share", "trap_filling"])
        for d, r in results.items():
            for j, dose in enumerate(r["dose"]):
                for i in range(3):
                    nm = r["N_mobile_by_zone"][j][i]
                    nt = r["N_trapped_by_zone"][j][i]
                    share = (nm+nt)/r["N"][j] if r["N"][j] else float("nan")
                    w.writerow([case_name(d), *d, dose, i+1,
                                BOUNDS[i]*1e9, BOUNDS[i+1]*1e9,
                                nm, nt, nm+nt, share, r["fill"][j][i]])

    with (OUT/"depth_profiles.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "D1_over_DW", "D2_over_DW", "D3_over_DW",
                    "dose_D_m2", "species", "depth_nm", "concentration_D_m3",
                    "DG_cell_id", "DG_zone"])
        for d, r in results.items():
            for dose_key, profiles in r["profiles"].items():
                for kind in ("mobile", "trapped"):
                    snap = profiles[kind]
                    ids = snap.get("cell_id", [""]*len(snap["x_nm"]))
                    zones = snap.get("zone", [""]*len(snap["x_nm"]))
                    for x, c, icell, izone in zip(snap["x_nm"], snap["c_m3"], ids, zones):
                        w.writerow([case_name(d), *d, float(dose_key), kind, x, c,
                                    icell, izone])


# Старый кеш d3_zone_sweep.json НИКОГДА не используется для новых вычислений.
# Чтение только в режиме ONLY_PLOTS и только из OUT_BASE, строго read-only.
# Совпадение подписи НЕ является доказательством численной сходимости.
PLOT_ONLY_PREVIOUS_HASHES = {
    # Подпись calculation_signature() проверена по приложенному PNG_ONLY.py.
    "c0eabc444120e5bff36388279f75a0e6267ce8023db3bfa88da94c708af971ef",
    "93fed07a065871f81b63966f243bfea41ea81d5ddb4f570fbc61ef5bb98d34cd",
    "a745420619d99be71ca99d86f44cbdb4aaa7dd4e9de095d13cc4754c985e94bd",
    "3bd81500320afe7de812dda64dc935b83e3c0bf469a1b495cfe8ea64b84b9cf5",
    "e4b3c44c836f12bdea04399cfe9e9c7830745d1a9732d36421c8e3aba3574b7a",
}


def numerical_metadata():
    return {
        "format": 2,
        "festim": getattr(F, "__version__", "unknown"),
        "dolfinx": dolfinx.__version__,
        "petsc": ".".join(str(n) for n in PETSc.Sys.getVersion()),
        "T_K": T, "DW": float(DW), "P": float(P), "flux": FLUX,
        "reflection": R, "implant_mean_m": XM,
        "bounds": list(BOUNDS), "trap_density": list(TRAPS),
        "K_B": K_B, "K_W": K_W,
        "doses": DOSES.tolist(), "profile_doses": list(PROFILE_DOSES),
        "mesh_refinement": MESH_REFINEMENT,
        "dt_fraction": DT_FRACTION, "atol": SOLVER_ATOL,
        "check_surface_balance": CHECK_SURFACE_BALANCE,
        "capture_proportional_to_D": True,
        "bc_front": "fixed_zero_mobile", "bc_back": "fixed_zero_mobile",
    }


def calculation_signature():
    """Хеш функций расчёта; параметры/версии проверяются отдельно."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    names = {"make_mesh", "make_model", "integrate", "stationary_retention",
             "save_profile", "numerical_diagnostics", "calculate"}
    funcs = [ast.dump(n, include_attributes=False) for n in tree.body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    return hashlib.sha256(json.dumps(funcs).encode()).hexdigest()


def valid_entry(r):
    """Схема и конечность основных массивов, но НЕ доказательство точности."""
    if not isinstance(r, dict):
        return False
    fields = ("dose", "N", "N_mobile_by_zone", "N_trapped_by_zone", "fill", "profiles")
    if not all(f in r for f in fields):
        return False
    try:
        if not np.allclose(r["dose"], DOSES, rtol=1e-10, atol=0):
            return False
        if any(len(r[k]) != len(DOSES) for k in ("N", "fill", "N_mobile_by_zone", "N_trapped_by_zone")):
            return False
        for key in ("N", "fill", "N_mobile_by_zone", "N_trapped_by_zone"):
            a = np.asarray(r[key], dtype=float)
            if not np.isfinite(a).all():
                return False
        for p in r["profiles"].values():
            for kind in ("mobile", "trapped"):
                if kind not in p or len(p[kind]["x_nm"]) != len(p[kind]["c_m3"]):
                    return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def atomic_save_json(path, payload):
    """Не уничтожает завершённые результаты при прерывании записи."""
    temp_path = path.with_name(path.name + ".tmp")
    try:
        with temp_path.open("w", encoding="utf-8") as fout:
            json.dump(payload, fout, ensure_ascii=False)
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def load_json_strict(path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Кеш {path} повреждён. Он сохранён на диске; восстановите его из копии.") from exc


def export_diagnostics(results):
    with (OUT / "numerical_diagnostics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["case", "dose_D_m2", "data_level", "min_mobile_D_m3",
                    "min_trapped_D_m3", "max_local_trap_fill",
                    "negative_mass_fraction", "overfilled_traps_D_m2",
                    "surface_balance_residual", "escaped_D_m2"])
        for d, r in results.items():
            diagnostics = r.get("diagnostics", [])
            if diagnostics:
                for j, diagnostic in enumerate(diagnostics):
                    flux = r.get("surface_balance", [])
                    b = flux[j] if j < len(flux) else {}
                    w.writerow([case_name(d), r["dose"][j], "FESTIM_full_dose",
                                diagnostic["min_mobile_m3"], diagnostic["min_trapped_m3"],
                                diagnostic["max_trapped_fraction_local"],
                                diagnostic["negative_mass_fraction"],
                                diagnostic["overfilled_traps_D_m2"],
                                b.get("relative_residual", "not_computed"),
                                b.get("escaped_D_m2", "not_computed")])
            else:
                # На старом кеше доступны лишь четыре сохранённых профиля.
                # Полный баланс и отрицательную интегральную массу восстановить нельзя.
                for dose_key, snapshots in r.get("profiles", {}).items():
                    mm = np.asarray(snapshots["mobile"]["c_m3"])
                    tt = np.asarray(snapshots["trapped"]["c_m3"])
                    w.writerow([case_name(d), float(dose_key), "old_cached_profiles_only",
                                float(mm.min()), float(tt.min()), "not_computed",
                                "not_computed", "not_computed", "not_computed", "not_computed"])


def plot_signed_diagnostics(results):
    """Показать ЗНАК концентрации у 50 нм и по всей толщине образца.

    Шкала symlog отображает отрицательные значения в отличие от
    основных концентрационных графиков. Данные не изменяются.
    """
    selected = {(1., 1., 1.)} | {
        tuple(level if j == i else 1.0 for j in range(3))
        for i in range(3) for level in (1e3, 1e6)}
    for d, r in results.items():
        if d not in selected:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.3))
        fig.subplots_adjust(left=.09, right=.975, top=.87, bottom=.13,
                            wspace=.20, hspace=.36)
        for row, (kind, title) in enumerate((
                ("mobile", "Подвижный дейтерий"),
                ("trapped", "Захваченный дейтерий (DG)"))):
            for col in range(2):
                ax = axes[row, col]
                for dose, color in zip(PROFILE_DOSES, DOSE_COLORS):
                    profile = r["profiles"].get(f"{dose:.6e}", {}).get(kind)
                    if profile is None:
                        continue
                    x = np.asarray(profile["x_nm"], dtype=float)
                    c = np.asarray(profile["c_m3"], dtype=float)
                    visible = np.isfinite(x) & np.isfinite(c)
                    if col == 0:
                        visible &= (x >= 0) & (x <= 80)
                    else:
                        visible &= (x > 0) & (x <= L_TOTAL*1e9)
                    if kind == "trapped":
                        ax.scatter(x[visible], c[visible], s=4, c=color,
                                   alpha=.65, edgecolors="none", rasterized=True)
                    else:
                        # NaN сохраняет разрывы при исключённых x/c.
                        xx = x[visible]
                        yy = c[visible]
                        ax.plot(xx, yy, lw=1.35, color=color, alpha=.8)
                for interface in (20, 50):
                    ax.axvline(interface, color="#7a8290", ls=":", lw=.9)
                ax.axhline(0, color="#aa2222", lw=.9)
                ax.set_yscale("symlog", linthresh=PLOT_MIN_CONC)
                if col == 0:
                    ax.set_xlim(0, 80)
                    subtitle = "0–80 нм"
                else:
                    ax.set_xscale("log")
                    ax.set_xlim(.1, L_TOTAL*1e9)
                    subtitle = "весь образец, X лог."
                ax.set_title(f"{title}: {subtitle}")
                ax.set_xlabel("Глубина от поверхности, нм")
                if col == 0:
                    ax.set_ylabel("Концентрация, D/м³")
                style_axis(ax)
        fig.suptitle("Диагностика отрицательных концентраций: " + case_name(d),
                     y=.97, fontsize=15)
        save_figure(fig, f"04_signed_diagnostics_{case_name(d)}.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = cases_to_run()
    run_cache_path = OUT / "d3_zone_sweep_reviewed.json"
    old_path = OUT_BASE / "d3_zone_sweep.json"
    meta = numerical_metadata()
    signature = calculation_signature()
    saved = load_json_strict(run_cache_path)
    cache = {}
    status = "new_format_unconverged"

    if saved is not None:
        if (saved.get("calculation_signature") == signature
                and saved.get("meta") == meta):
            cache = saved.get("results", {})
            print("Загружен кеш текущего набора численных параметров.", flush=True)
        else:
            print("ВНИМАНИЕ: кеш текущей папки НЕСОВМЕСТИМ с кодом или "
                  "версиями библиотек и отклонён:", run_cache_path, flush=True)
            if not ONLY_PLOTS:
                raise RuntimeError(
                    "Сохраните несовместимый кеш и перенесите его в архив "
                    "перед новым расчётом. Перезапись запрещена.")

    # Старые результаты используются исключительно для построения графиков.
    # Никакие старые массивы не могут попасть в новый FEM-расчёт.
    if ONLY_PLOTS and not cache and ALLOW_OLD_CACHE_PLOTS:
        old = load_json_strict(old_path)
        if old is not None:
            old_sig = old.get("code") or old.get("calculation_signature")
            print("Подпись старого кеша:", repr(old_sig), flush=True)
            if old_sig not in PLOT_ONLY_PREVIOUS_HASHES:
                raise RuntimeError(
                    f"Неизвестная подпись старого кеша: {old_sig!r}. "
                    "Не добавляйте её автоматически: сначала вручную сверьте "
                    "геометрию 50 нм/500 мкм, физику и дозы.")
            # Файл parameters.json может быть от другого запуска.
            # Это лишь дополнительный тест на противоречие, не сертификат.
            params_path = OUT_BASE / "parameters.json"
            if params_path.exists():
                old_params = load_json_strict(params_path)
                if (old_params.get("zone_bounds_m") != list(BOUNDS)
                        or old_params.get("film_thickness_m") != H
                        or old_params.get("total_thickness_m") != L_TOTAL):
                    raise RuntimeError(
                        "Старый кеш: отдельный parameters.json противоречит геометрии. "
                        "Установите происхождение файлов вручную.")
            cache = old.get("results", {})
            status = "old_cache_preliminary_not_verified"
            print("ВНИМАНИЕ: используется СТАРЫЙ кеш ТОЛЬКО для графиков. "
                  "parameters.json может относиться к другому запуску; "
                  "совместимость научных результатов отдельно не подтверждена.",
                  flush=True)

    results, errors = {}, []
    print(f"FESTIM; 50 нм; {len(cases)} вариантов; "
          f"{'только графики' if ONLY_PLOTS else 'расчёт'}; "
          f"папка: {OUT}", flush=True)
    for d in cases:
        key = ",".join(f"{v:g}" for v in d)
        try:
            entry = cache.get(key)
            if entry is not None and not valid_entry(entry):
                print("Некорректная запись кеша:", key, flush=True)
                entry = None
            if entry is None:
                if ONLY_PLOTS:
                    errors.append(f"{case_name(d)}: нет в совместимом кеше")
                    continue
                print("Считаю FESTIM", d, flush=True)
                entry = calculate(d)
                cache[key] = entry
                atomic_save_json(run_cache_path, {
                    "calculation_signature": signature,
                    "meta": meta,
                    "results": cache,
                })
            results[d] = entry
            n = (np.asarray(entry["N_mobile_by_zone"][-1]) +
                 np.asarray(entry["N_trapped_by_zone"][-1]))
            print(case_name(d), "удержание", f"{entry['N'][-1]:.3e} D/м²",
                  "доли зон", np.round(100*n/max(n.sum(), 1e-300), 2).tolist(),
                  flush=True)
        except (PETSc.Error, RuntimeError, AssertionError) as exc:
            errors.append(f"{case_name(d)}: {exc}")
            print("Ошибка расчёта FESTIM:", case_name(d), exc, flush=True)
        # TypeError / ValueError / KeyError не скрываем: это ошибки программы.

    if not results:
        raise RuntimeError("Нет результатов для построения. Кеши не изменены.")
    export_csv(results)
    export_diagnostics(results)
    draw(results)
    draw_zone_shares(results)
    draw_profiles(results)
    plot_signed_diagnostics(results)
    missing = [case_name(d) for d in cases if d not in results]
    (OUT / "failed_cases.txt").write_text(
        "\n".join(errors) or "Нет пропущенных вариантов.", encoding="utf-8")
    (OUT / "review_status.json").write_text(json.dumps({
        "status": status,
        "note": "ПРЕДВАРИТЕЛЬНО: сходимость по сетке и времени не доказана",
        "surface_balance_enabled": CHECK_SURFACE_BALANCE,
        "surface_balance_validated_by_run": False,
        "available_cases": [case_name(d) for d in results],
        "missing_cases": missing,
        "errors": errors,
        "run_tag": RUN_TAG,
        "source_cache": str(old_path if status.startswith("old_cache") else run_cache_path),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Завершено:", len(results), "из", len(cases), "; статус:", status,
          "; результаты:", OUT, flush=True)


if __name__ == "__main__":
    main()
