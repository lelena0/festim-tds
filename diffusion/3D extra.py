#!/usr/bin/env python3
"""Three-layer B/W retention in FESTIM 2 (tested environment: 2.2rc2).

Run: python d3_saturation_festim.py
Quick case: python d3_saturation_festim.py --case 1 1 1 --max-dose 1e20

Physical assumptions match 3D extra.py: continuous mobile concentration,
perfect interfaces, zero concentration at both external surfaces, one trap
population per region, constant 300 K. No solubility/interface resistance.
Computational coordinates are x/H and concentrations c/(N_F*NAT_B).
Time remains seconds. All saved results are converted back to SI units.
FESTIM uses finite elements and backward Euler, not the original FV/BDF.
Nonlinear solver tolerances do NOT control time-discretisation error.
Use --refine 2 and --dt-relative 0.015 to check convergence separately.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import traceback

# Small 1D systems suffer from nested BLAS/OpenMP thread overhead.
# Respect explicit user settings, otherwise use one thread per serial case.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
# MPICH/libfabric on this Mac otherwise selects the VPN utun interface and
# fails before FESTIM starts. Set these before importing mpi4py/dolfinx.
if sys.platform == 'darwin':
    os.environ.setdefault('FI_PROVIDER', 'tcp')
    os.environ.setdefault('FI_TCP_IFACE', 'en0')
import numpy as np

T = 300.0
KT = 8.617333e-5 * T
DW = 4.1e-7 / np.sqrt(2) * np.exp(-0.39 / KT)
P = 1e13 * np.exp(-1.0 / KT)
FLUX, R, XM = 2.8e17, 0.083, 13.4e-9
NAT_B, NAT_W = 1.31e29, 6.3e28
K_B = 1 / ((8e-10)**2 * NAT_B)
K_W = 1 / ((1.1e-10)**2 * 6 * NAT_W)
N_F, N_W = 0.3, 1e-3
H, Z1, LW = 100e-9, 40e-9, 0.5e-3
C0, X0 = N_F * NAT_B, H
BOUNDS = np.array([0, Z1, H, H + LW])
DENSITIES = np.array([N_F * NAT_B, N_F * NAT_B, N_W * NAT_W])
CAPACITIES = DENSITIES * np.diff(BOUNDS)
LEVELS = [1.0, 1e-3, 1e-6]
# Earlier code used the same physical equations. Its completed cases remain
# valid after adding an early exit for physically invalid concentrations.
EQUIVALENT_PREVIOUS_SHA256 = {
    '6c0a7830ba5e201d1af759b5ada6e8e899ab0a9c11569e1b7d11a0a1a207b35a',
    'e7452e8c531a375a5bb5453e89cce4c46b870dda05620fb829e5d9e5873fb07a',
}


def grid(refine=1):
    """Exactly aligned interfaces; refine all physical cell widths."""
    edges = np.r_[np.linspace(0, Z1, 160 * refine + 1),
                  np.linspace(Z1, H, 240 * refine + 1)[1:]].tolist()
    while edges[-1] < H + LW:
        x = edges[-1]
        edges.append(min(x + max(1e-9, 0.005*x) / refine, H + LW))
    return np.array(edges)


def doses_to(maximum):
    if maximum < 1e17:
        raise ValueError('--max-dose must be >= 1e17')
    values = 10.0**np.arange(17, np.log10(maximum), 0.25)
    return np.r_[values[values < maximum * (1 - 1e-12)], maximum]


def load_runtime():
    global F, fem, ufl, MPI, dolfinx, PETSc
    import festim as F
    import dolfinx
    from dolfinx import fem
    import ufl
    from mpi4py import MPI
    from petsc4py import PETSc
    if not F.__version__.startswith('2.'):
        raise RuntimeError('This script requires FESTIM 2, not FESTIM 1.')
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError('Run with one MPI rank; cases and cache are serial.')


def scalar(expr):
    return float(fem.assemble_scalar(fem.form(expr)))


def build_model(d, refine, transient):
    model = F.HydrogenTransportProblem(element_immobile='DG',
                                      petsc_options={'snes_linesearch_type': 'bt'})
    model.show_progress_bar = False
    model.mesh = F.Mesh1D(vertices=grid(refine) / X0)
    vols = [F.VolumeSubdomain1D(
        id=i+1, borders=(BOUNDS[i:i+2] / X0).tolist(),
        material=F.Material(D_0=float(DW*d[i]/X0**2), E_D=0))
        for i in range(3)]
    left = F.SurfaceSubdomain1D(id=1, x=0)
    right = F.SurfaceSubdomain1D(id=2, x=float(BOUNDS[-1]/X0))
    model.subdomains = [*vols, left, right]
    mobile = F.Species('mobile_D')
    model.species = [mobile]
    model.temperature = T
    model.boundary_conditions = [
        F.FixedConcentrationBC(left, value=0, species=mobile),
        F.FixedConcentrationBC(right, value=0, species=mobile)]
    capture = DW * np.asarray(d) * np.array([K_B, K_B, K_W])
    # Both rates are evaluated at 300 K before passing to FESTIM.
    traps = []
    if transient:
        # One DG field with three LOCAL reactions: the same McNabb-Foster
        # equations as three Trap objects, without inactive unknowns outside
        # each trap's material. DG permits jumps at both interfaces.
        trapped = F.Species('trapped_D', mobile=False)
        model.species = [mobile, trapped]
        reaction_type = getattr(F, 'ArrheniusReaction', F.Reaction)
        for i, vol in enumerate(vols):
            empty = F.ImplicitSpecies(n=float(DENSITIES[i]/C0), others=[trapped])
            model.reactions.append(reaction_type(
                reactant=[mobile, empty], product=trapped,
                k_0=float(capture[i]*C0), E_k=0, p_0=float(P), E_p=0,
                volume=vol))
        traps = [trapped]*3
    x = ufl.SpatialCoordinate(model.mesh.mesh)[0] * X0
    sigma = 0.48 * XM
    norm = sigma * math.sqrt(math.pi/2) * (
        math.erf((H-XM)/(math.sqrt(2)*sigma))
        - math.erf(-XM/(math.sqrt(2)*sigma)))
    source = (1-R)*FLUX/C0/norm * ufl.exp(-0.5*((x-XM)/sigma)**2)
    model.sources = [F.ParticleSource(value=source, volume=v, species=mobile)
                     for v in vols[:2]]
    model.settings = F.Settings(atol=1e-14, rtol=1e-9, max_iterations=40,
                               transient=transient,
                               final_time=1.0 if transient else None,
                               stepsize=1e-6 if transient else None)
    model.initialise()
    # Fail early if the mesh tags or source normalisation are incorrect.
    lengths = np.array([scalar(1*model.dx(v.id))*X0 for v in vols])
    np.testing.assert_allclose(lengths, np.diff(BOUNDS), rtol=1e-10, atol=1e-18)
    injected = sum(scalar(source*model.dx(v.id)) for v in vols[:2])*C0*X0
    np.testing.assert_allclose(injected, (1-R)*FLUX, rtol=1e-6)
    return model, mobile, traps, vols, capture


def stationary(d, refine):
    """FESTIM mobile steady solution + exact local trap equilibrium.

    Avoids inactive trap unknowns in a global steady mixed system.
    This is the asymptote of the SAME simplified interface model.
    """
    model, mobile, _, vols, capture = build_model(d, refine, False)
    model.run()
    c = mobile.post_processing_solution
    trapped = [DENSITIES[i]/C0 * (capture[i]*C0*c)/(capture[i]*C0*c+P)
               for i in range(3)]
    n_mobile = np.array([scalar(c*model.dx(v.id))*C0*X0 for v in vols])
    n_trap = np.array([scalar(trapped[i]*model.dx(v.id))*C0*X0
                       for i, v in enumerate(vols)])
    coords = c.function_space.tabulate_dof_coordinates()[:, 0]*X0
    nat = np.where(coords < H, NAT_B, NAT_W)
    cm = float(np.max(c.x.array.real*C0/nat))
    return {'N': float(sum(n_mobile+n_trap)), 'trapped': n_trap.tolist(),
            'fill': (n_trap/CAPACITIES).tolist(), 'cm': cm}


def simulate(d, doses, refine=1, dt_relative=0.03):
    model, mobile, traps, vols, _ = build_model(d, refine, True)
    # Form objects refer to functions updated by FESTIM after each accepted step.
    c = mobile.post_processing_solution
    trapped = [tr.post_processing_solution for tr in traps]
    mobile_forms = [fem.form(c*model.dx(v.id)) for v in vols]
    trap_forms = [fem.form(trapped[i]*model.dx(v.id)) for i, v in enumerate(vols)]
    coords = c.function_space.tabulate_dof_coordinates()[:, 0]*X0
    nat = np.where(coords < H, NAT_B, NAT_W)
    result = {'ok': True, 'N': [], 'Nfilm': [], 'Nz1': [], 'NW': [],
              'mobile_by_layer': [], 'trapped_by_layer': [], 'fill': [],
              'cm_samples': [], 'steps': 0, 'retries': 0, 'invalid': False}
    next_dt = 1e-6
    for target in doses/FLUX:
        while float(model.t) < target * (1-1e-13):
            old_t = float(model.t)
            dt = min(next_dt, dt_relative*max(old_t, 1e-4), target-old_t)
            old_u = model.u.x.array.copy()
            for attempt in range(16):
                model.dt.value = dt
                try:
                    model.iterate()
                    if not np.all(np.isfinite(model.u.x.array)):
                        raise RuntimeError('Non-finite solution')
                    break
                except (RuntimeError, AssertionError, PETSc.Error):
                    model.u.x.array[:] = old_u
                    model.u_n.x.array[:] = old_u
                    model.t.value = old_t
                    result['retries'] += 1
                    dt *= 0.5
                    if attempt == 15:
                        raise
            next_dt = dt*1.3
            result['steps'] += 1
            if result['steps'] > 200000:
                raise RuntimeError('Exceeded 200000 steps: inspect solver convergence')
        nm = np.array([fem.assemble_scalar(f) for f in mobile_forms])*C0*X0
        nt = np.array([fem.assemble_scalar(f) for f in trap_forms])*C0*X0
        if np.any(nt < -1e-8*CAPACITIES) or np.any(nt > CAPACITIES*(1+1e-6)):
            raise RuntimeError('Trap occupancy outside physical bounds')
        total = float(np.sum(nm+nt))
        if total < 0 or total > (1-R)*target*FLUX*(1+1e-6):
            raise RuntimeError('Retention outside injected-particle bounds')
        result['N'].append(total)
        result['Nfilm'].append(float(nt[0]+nt[1]))
        result['Nz1'].append(float(nt[0]))
        result['NW'].append(float(nt[2]))
        result['mobile_by_layer'].append(nm.tolist())
        result['trapped_by_layer'].append(nt.tolist())
        result['fill'].append((nt/CAPACITIES).tolist())
        result['cm_samples'].append(float(np.max(c.x.array.real*C0/nat)))
        print(f'    доза={target*FLUX:.3e}, N={total:.5e}, '
              f"шагов={result['steps']}", flush=True)
        if result['cm_samples'][-1] > 0.05:
            result['invalid'] = True
            result['valid_until_dose'] = float(target*FLUX)
            break
    result['cm'] = max(result['cm_samples'])
    if not result['invalid']:
        result['steady'] = stationary(d, refine)
        result['relative_gap_to_steady'] = abs(result['N'][-1]/result['steady']['N']-1)
    else:
        result['steady'] = None
        result['relative_gap_to_steady'] = None
    if len(result['N']) >= 5:
        computed_doses = doses[:len(result['N'])]
        result['alpha'] = float(np.log(result['N'][-1]/result['N'][-5]) /
                                np.log(computed_doses[-1]/computed_doses[-5]))
    else:
        result['alpha'] = None
    return result


def classify(r):
    if not r.get('ok'):
        return 'failed'
    if r.get('invalid') or r['cm'] > 0.05:
        return 'invalid'
    if r['alpha'] is None:
        return 'short'
    return 'flat' if r['alpha'] < 0.02 else ('slow' if r['alpha'] < 0.1 else 'growing')


LABELS = {'flat': 'Рост < 4,7% за декаду', 'slow': 'Медленный рост',
          'growing': 'Рост продолжается', 'invalid': 'c_mobile/n_at > 5%',
          'failed': 'Ошибка расчёта', 'short': 'Короткий диапазон'}
COLORS = {'flat': '#389f65', 'slow': '#e4b247', 'growing': '#d76058',
          'invalid': '#aaa9a1', 'failed': '#624b79', 'short': '#739ab4'}


def plot(results, doses, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig = plt.figure(figsize=(15, 9), layout='constrained')
    gs = fig.add_gridspec(2, 3, height_ratios=[1.4, 1])
    ax = fig.add_subplot(gs[0, :2])
    fill_ax = fig.add_subplot(gs[0, 2])
    examples = [(1, 1, 1e-3), (1, 1e-6, 1), (1, 1, 1), (1e-3, 1, 1)]
    selected = [d for d in examples if d in results and results[d]['ok']]
    if not selected:
        selected = [d for d in results if results[d]['ok']][:4]
    for d in selected:
        r = results[d]
        shown_doses = doses[:len(r['N'])]
        line, = ax.loglog(shown_doses, r['N'], label=str(d))
        fill_ax.semilogx(shown_doses, np.asarray(r['fill'])[:, :2] @
                        (CAPACITIES[:2]/sum(CAPACITIES[:2])),
                        color=line.get_color(), label=str(d))
    for cap in (sum(CAPACITIES[:2]), CAPACITIES[0]):
        ax.axhline(cap, color='0.6', linestyle=':', linewidth=1)
    ax.set(xlabel='Доза, D/м²', ylabel='Полное удержание, D/м²',
           title='FESTIM: диффузия и ловушки в трёх областях')
    fill_ax.set(xlabel='Доза, D/м²', ylabel='Заполнение ловушек плёнки', ylim=(0, 1.05))
    if selected:
        ax.legend(title='D1, D2, D3 / D_W', fontsize=9)
    for a in (ax, fill_ax):
        a.grid(alpha=0.2)
    for j, d1 in enumerate(LEVELS):
        a = fig.add_subplot(gs[1, j])
        for row, d2 in enumerate(LEVELS):
            for col, d3 in enumerate(LEVELS):
                r = results.get((d1, d2, d3))
                color = COLORS[classify(r)] if r else '#eeeeee'
                a.add_patch(plt.Rectangle((col, row), 1, 1, color=color, ec='white'))
                if r and r.get('invalid'):
                    a.text(col+.5, row+.5, 'c > 5%', ha='center', va='center', fontsize=9)
                elif r and r.get('alpha') is not None:
                    a.text(col+.5, row+.5, f"α={r['alpha']:.3f}", ha='center', va='center', fontsize=9)
        a.set(xlim=(0, 3), ylim=(3, 0), aspect='equal', title=f'D1 / D_W = {d1:g}',
              xlabel='D3 / D_W (W)', ylabel='D2 / D_W')
        a.set_xticks(np.arange(3)+.5, [f'{v:g}' for v in LEVELS])
        a.set_yticks(np.arange(3)+.5, [f'{v:g}' for v in LEVELS])
    fig.legend(handles=[Patch(color=COLORS[k], label=LABELS[k]) for k in LABELS],
               loc='outside lower center', ncol=3, fontsize=9)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', nargs=3, type=float, metavar=('D1', 'D2', 'D3'))
    parser.add_argument('--max-dose', type=float, default=1e24)
    parser.add_argument('--refine', type=int, default=1)
    parser.add_argument('--dt-relative', type=float, default=0.03)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent/'results')
    parser.add_argument('--no-cache', action='store_true')
    args = parser.parse_args()
    if args.refine < 1 or not 0 < args.dt_relative <= 0.1:
        parser.error('Require refine >= 1 and 0 < dt-relative <= 0.1')
    if args.case and min(args.case) <= 0:
        parser.error('All diffusion multipliers must be positive')
    load_runtime()
    doses = doses_to(args.max_dose)
    cases = [tuple(args.case)] if args.case else list(itertools.product(LEVELS, repeat=3))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    meta = {'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'festim': F.__version__, 'dolfinx': dolfinx.__version__,
            'doses': doses.tolist(), 'refine': args.refine, 'dt_relative': args.dt_relative,
            'concentration_scale_m-3': C0, 'length_scale_m': X0}
    signature = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    cache_path = args.output_dir/'d3_festim_cache.json'
    cache = {'signature': signature, 'metadata': meta, 'results': {}}
    if cache_path.exists() and not args.no_cache:
        try:
            old = json.loads(cache_path.read_text())
            if old.get('signature') == signature:
                cache = old
            elif old.get('metadata', {}).get('script_sha256') in EQUIVALENT_PREVIOUS_SHA256:
                old_settings = {k: v for k, v in old['metadata'].items()
                                if k != 'script_sha256'}
                new_settings = {k: v for k, v in meta.items()
                                if k != 'script_sha256'}
                if old_settings == new_settings:
                    cache['results'] = old['results']
        except (ValueError, OSError):
            pass
    results = {}
    for d in cases:
        key = ','.join(f'{v:g}' for v in d)
        r = cache['results'].get(key)
        if not r or not r.get('ok'):
            print(f'FESTIM {F.__version__}: {d}', flush=True)
            try:
                r = simulate(d, doses, args.refine, args.dt_relative)
            except Exception as exc:
                traceback.print_exc()
                r = {'ok': False, 'error': str(exc)}
            cache['results'][key] = r
            tmp = cache_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(cache, ensure_ascii=False, indent=2, allow_nan=False))
            tmp.replace(cache_path)
        results[d] = r
        if r['ok']:
            gap = r['relative_gap_to_steady']
            gap_text = f'отличие от N_st={gap:.3%}' if gap is not None else (
                f"остановлено при дозе {r['valid_until_dose']:.3e}")
            print(f"  N={r['N'][-1]:.5e}; заполнение={r['fill'][-1]}; "
                  f'{gap_text}; {LABELS[classify(r)]}', flush=True)
        else:
            print(f"  ОШИБКА: {r['error']}", flush=True)
    plot(results, doses, args.output_dir/'d3_festim.png')
    print(f'Результаты: {args.output_dir.resolve()}')
    return 1 if any(not r['ok'] for r in results.values()) else 0


if __name__ == '__main__':
    sys.exit(main())
