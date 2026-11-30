#!/usr/bin/env python3
"""Experimental full NVIDIA ALCHEMI Toolkit MD + MACE-Polar/CuEq adapter.
Target: nvalchemi-toolkit 0.2.0 and mace-torch 0.3.17, CUDA.
Single fixed, fully periodic cell. FP32 GPU state, geometry and model.
ASE only for I/O and reference validation (native CPU precision).
No OEq, alternative potential, or replacement electrostatics.
"""
import warnings

warnings.filterwarnings(
    "ignore",
    message="Environment variable TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD detected.*"
)

warnings.filterwarnings(
    "ignore",
    message="To copy construct from a tensor.*"
)

warnings.filterwarnings(
    "ignore",
    message="The TorchScript type system doesn't support.*"
)

warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context.*"
)

import argparse
import importlib.metadata as md
import time
import numpy as np
import torch
import torch.fx._symbolic_trace as fx_trace

# Compatibility shim used in the existing CuEq 0.10 / torch 2.8 workflow.
if not hasattr(fx_trace, 'is_fx_symbolic_tracing'):
    fx_trace.is_fx_symbolic_tracing = lambda: (fx_trace.is_fx_tracing() and not torch.compiler.is_compiling())
torch.set_default_dtype(torch.float32)
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(1)

from ase import units
from ase.io import read, write
from ase.constraints import FixCom
from nvalchemi.data import AtomicData, Batch
from nvalchemi.models.mace import MACEWrapper
from nvalchemi.dynamics import NVTLangevin
from nvalchemi.dynamics.base import DynamicsStage
from nvalchemi.hooks import NeighborListHook
from mace.calculators import mace_polar
from mace.tools import torch_tools

KB = units.kB


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('xyz_file')
    p.add_argument('--model', default='polar-1-s', choices=['polar-1-s','polar-1-m','polar-1-l'])
    p.add_argument('--steps', type=int, default=4000000)
    p.add_argument('--temp', type=float, default=300)
    p.add_argument('--timestep_fs', type=float, default=.25)
    p.add_argument('--friction', type=float, default=.01)
    p.add_argument('--equil_ps', type=float, default=1.)
    p.add_argument('--equil_timestep_fs', type=float, default=None)
    p.add_argument('--equil_friction', type=float, default=.01)
    p.add_argument('--charge', type=int, default=0)
    p.add_argument('--spin', type=int, default=1)
    p.add_argument('--seed', type=int, default=101001)
    p.add_argument('--output', default='md_out.xyz')
    p.add_argument('--log', default='md.log')
    p.add_argument('--traj_interval', type=int, default=1000)
    p.add_argument('--log_interval', type=int, default=1000)
    p.add_argument('--equil_output', default='equil.xyz')
    p.add_argument('--equil_log', default='equil.log')
    p.add_argument('--equil_traj_interval', type=int, default=1000)
    p.add_argument('--equil_log_interval', type=int, default=100)
    p.add_argument('--equilibrated_xyz', default='equilibrated.xyz')
    p.add_argument('--final_xyz', default='final.xyz')
    p.add_argument('--cell_padding', type=float, default=0.1,
                   help='Angstrom padding per side when inferring a missing cell; match md.py')
    p.add_argument('--neighbor_skin', type=float, default=.8,
                   help='Requested maximum skin in A; automatically capped at 0.8 A and reduced for small cells')
    p.add_argument('--neighbor_method', default='auto', help='Toolkit neighbor method, or auto')
    p.add_argument('--max_neighbors', type=int, default=256)
    p.add_argument('--neighbor_check_interval', type=int, default=0,
                   help='Optional warning-only reference diagnostics interval; 0 disables all parity checks')
    p.add_argument('--force_rmse_tol', type=float, default=.002, help='eV/A per Cartesian component')
    p.add_argument('--force_max_tol', type=float, default=.02, help='eV/A max atom vector error')
    p.add_argument('--energy_tol', type=float, default=.0005, help='eV/atom')
    p.add_argument('--state_dtype', choices=['float32'], default='float32')
    p.add_argument('--trajectory_format', choices=['extxyz','traj'], default='extxyz')
    p.add_argument('--require_cuda', action='store_true', help='Compatibility flag; CUDA always required')
    p.add_argument('--profile_steps', type=int, default=0, help='Profile first N production steps (excluded from benchmark if used)')
    p.add_argument('--profile_trace', default='alchemi_profile.json')
    p.add_argument('--no_fix_com', action='store_true', help='Disable COM projection (changes dynamics)')
    a = p.parse_args()
    if a.steps < 1 or a.equil_ps < 0 or a.temp <= 0 or a.timestep_fs <= 0 or a.friction < 0 or a.equil_friction < 0 or a.neighbor_skin < 0 or a.max_neighbors < 1:
        p.error('Invalid simulation parameters')
    if not np.isfinite(a.neighbor_skin):
        p.error('Neighbor skin must be finite')
    if not np.isfinite(a.cell_padding) or a.cell_padding < 0:
        p.error('Cell padding must be finite and nonnegative')
    if a.equil_timestep_fs is not None and a.equil_timestep_fs <= 0: p.error('Invalid equilibration timestep')
    if min(a.traj_interval,a.log_interval,a.equil_traj_interval,a.equil_log_interval) < 1: p.error('Intervals must be positive')
    if a.profile_steps < 0 or a.neighbor_check_interval < 0: p.error('Invalid diagnostic interval')
    return a


def sorted_edges(e, s):
    v = np.column_stack((e.T, np.rint(s).astype(np.int64)))
    return v[np.lexsort(tuple(v[:, i] for i in reversed(range(v.shape[1]))))]


class PolarAdapter(MACEWrapper):
    """Retain the native PolarMACE forward, including reciprocal-space physics.

    The reference MACE calculator builds its complete input dictionary once.
    For fixed-cell dynamics only positions and edge topology/shifts vary.
    ALCHEMI builds COO neighbors directly on the GPU before every forward.
    """
    def __init__(self, calculator, atoms, args):
        if len(calculator.models) != 1:
            raise RuntimeError('Only a single PolarMACE model is supported')
        super().__init__(calculator.models[0])
        self.eval()
        self.ref_calc = calculator
        self.ref_atoms = atoms.copy()
        self.ref_atoms.set_constraint()
        self.ref_atoms.calc = calculator
        self.args = args
        self.calls = 0
        self.n = len(atoms)
        self.physical_cutoff = float(calculator.models[0].r_max)
        if not np.isfinite(self.physical_cutoff) or self.physical_cutoff <= 0:
            raise RuntimeError('Invalid native MACE cutoff')
        if not np.isclose(float(self.cutoff), self.physical_cutoff, rtol=0, atol=1e-6):
            raise RuntimeError('ALCHEMI wrapper cutoff differs from native MACE cutoff')
        template = calculator._atoms_to_batch(atoms).to_dict()
        if int(template['ptr'].numel()) != 2:
            raise RuntimeError('Unexpected padded or multi-graph MACE input')
        dynamic = {'positions','edge_index','shifts','unit_shifts','neighbor_list_shifts','edge_vectors','edge_lengths'}
        self.static = {k: (v.detach() if torch.is_tensor(v) else v) for k,v in template.items() if k not in dynamic}
        required = {'rcell','volume','pbc','total_charge','total_spin','external_field','fermi_level','head','node_attrs','cell','batch','ptr'}
        missing = required - self.static.keys()
        if missing or any(self.static[k] is None for k in required & self.static.keys()):
            raise RuntimeError(f'Unsupported PolarMACE template; missing fields: {missing}')
        self.dtype = next(self.model.parameters()).dtype
        if self.dtype != torch.float32 or any(
            t.is_floating_point() and t.dtype != torch.float32
            for t in self.model.parameters()
        ):
            raise RuntimeError('MACE model parameters must be FP32')
        self.static = {k: (v.to(self.dtype) if torch.is_tensor(v) and v.is_floating_point() else v) for k,v in self.static.items()}
        if int(self.static['node_attrs'].shape[0]) != self.n:
            raise RuntimeError('MACE graph has unexpected atom count')
        print('Polar template fields:', sorted(required), flush=True)

    def adapt_input(self, data, **kwargs):
        # ALCHEMI may expose buffered candidate edges (r_cut + skin).
        # Filter at the native MACE cutoff on every call, not only rebuilds.
        # Use FP32 throughout GPU neighbor geometry and model input.
        with torch.no_grad():
            pos32 = data.positions.detach().to(torch.float32)
            cell32 = data.cell.detach().reshape(3, 3).to(torch.float32)
            edges = data.neighbor_list.long()
            valid = ((edges >= 0) & (edges < self.n)).all(dim=1)
            e = edges[valid].T.contiguous()
            u32 = data.neighbor_list_shifts[valid].to(torch.float32)
            shift32 = u32 @ cell32
            i, j = e
            displacement = pos32[j] - pos32[i] + shift32
            cutoff = self.physical_cutoff
            keep = displacement.square().sum(dim=1) < cutoff**2
            # Native MACE excludes zero-image self edges.
            keep &= (i != j) | (u32 != 0).any(dim=1)
            e = e[:, keep].contiguous()
            u = u32[keep].to(self.dtype).contiguous()
            shift = shift32[keep].to(self.dtype).contiguous()
            if self.calls == 0:
                print(f'Neighbor geometry: {pos32.dtype}', flush=True)
                print(f'Physical MACE cutoff: {cutoff:.6f} A', flush=True)
                print(f'ALCHEMI candidate edges: {i.numel():,}', flush=True)
                print(f'Filtered MACE edges: {e.shape[1]:,}', flush=True)
        # MACE requires gradients with respect to positions for force inference.
        pos = data.positions.detach().to(self.dtype).clone().requires_grad_(True)
        inputs = dict(self.static)
        inputs.update(positions=pos, edge_index=e, unit_shifts=u, shifts=shift)
        return inputs

    def forward(self, data, **kwargs):
        # Force inference must enable autograd through the native model even
        # when the integrator calls the wrapper in a no_grad context.
        with torch.enable_grad(), torch_tools.default_dtype(self.dtype):
            inputs = self.adapt_input(data)
            raw = self.model(inputs, training=False, compute_force=True,
                             compute_stress=False, compute_virials=False,
                             compute_displacement=False)
            result = self.adapt_output(raw, data)
        self.calls += 1
        if (self.args.neighbor_check_interval > 0 and self.calls % self.args.neighbor_check_interval == 0):
            self.validate(data, inputs, result)
        return type(result)((k, v.detach().to(data.positions.dtype) if torch.is_tensor(v) else v) for k,v in result.items())

    def validate(self, data, inputs, outputs):
        ref = self.ref_atoms
        # Reference only; not used to advance MD. Same CuEq model and parameters.
        ref.positions[:] = data.positions.detach().cpu().numpy()
        ref_batch = self.ref_calc._atoms_to_batch(ref).to_dict()
        e1 = sorted_edges(inputs['edge_index'].detach().cpu().numpy(), inputs['unit_shifts'].detach().cpu().numpy())
        e0 = sorted_edges(ref_batch['edge_index'].detach().cpu().numpy(), ref_batch['unit_shifts'].detach().cpu().numpy())
        if not np.array_equal(e0,e1):
            expected = set(map(tuple, e0))
            actual = set(map(tuple, e1))
            missing = expected - actual
            extra = actual - expected
            print(f'Graph parity diagnostics: missing={len(missing):,}, extra={len(extra):,}, duplicate ALCHEMI edges={len(e1)-len(actual):,}', flush=True)
            print(f'Examples missing: {sorted(missing)[:5]} | extra: {sorted(extra)[:5]}', flush=True)
            print(f'WARNING: ALCHEMI graph mismatch at force call {self.calls}: MACE={len(e0)} ALCHEMI={len(e1)}. Continuing to force/energy diagnostics.', flush=True)
        with torch.enable_grad():
            self.ref_calc.reset()
            fr = ref.get_forces(apply_constraint=False)
            er = ref.get_potential_energy()
        f = outputs['forces'].detach().cpu().numpy()
        e = float(outputs['energy'].detach().reshape(-1)[0].cpu())
        d = f-fr
        rms = float(np.sqrt(np.mean(d*d)))
        mx = float(np.linalg.norm(d,axis=1).max())
        de = abs(e-er)/self.n
        print(f'PARITY call={self.calls} edges={len(e0)} E={e:.6f} eV | dE/N={de:.3e} eV | force RMSE={rms:.3e} | max atom dF={mx:.3e} eV/A', flush=True)
        if not np.isfinite([rms,mx,de]).all() or rms > self.args.force_rmse_tol or mx > self.args.force_max_tol or de > self.args.energy_tol:
            print('WARNING: PolarMACE force/energy reference parity exceeded tolerance; MD continues. Inspect accuracy before using these results.', flush=True)


class CheckedNeighbors(NeighborListHook):
    def __call__(self, ctx, stage):
        super().__call__(ctx,stage)
        # The Toolkit checks its capacity on the first build. Also guard later
        # rebuilds against filling the buffer (conservatively treat full as overflow).
        counts = getattr(self,'_num_neighbors',None)
        matrix = getattr(self,'_neighbor_matrix',None)
        if counts is not None and matrix is not None:
            condition = (counts < matrix.shape[1]).all()
            if hasattr(torch,'_assert_async'):
                torch._assert_async(condition, 'ALCHEMI neighbor capacity reached; increase --max_neighbors')
            elif not bool(condition):
                raise RuntimeError('ALCHEMI neighbor capacity reached; increase --max_neighbors')


class COMLangevin(NVTLangevin):
    """Toolkit BAOAB with mass-weighted translational constraint on GPU.
    Not a bitwise reproduction of ASE's Langevin/FixCom integrator.
    """
    def __init__(self, *args, fix_com=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.fix_com = fix_com
        self.com0 = None
    @torch.no_grad()
    def pre_update(self, batch):
        if self.fix_com and self.com0 is None:
            m = batch.atomic_masses.reshape(-1,1)
            self.com0 = (m*batch.positions).sum(0)/m.sum()
        super().pre_update(batch)
        if self.fix_com:
            m = batch.atomic_masses.reshape(-1,1)
            batch.positions.sub_((m*batch.positions).sum(0)/m.sum()-self.com0)
    @torch.no_grad()
    def post_update(self,batch):
        super().post_update(batch)
        if self.fix_com:
            m = batch.atomic_masses.reshape(-1,1)
            batch.velocities.sub_((m*batch.velocities).sum(0)/m.sum())


def make_batch(atoms, args):
    dtype = torch.float32
    kw = dict(device='cuda',dtype=dtype)
    pos = torch.as_tensor(atoms.positions,**kw)
    masses = torch.as_tensor(atoms.get_masses(),**kw)
    gen = torch.Generator(device='cuda').manual_seed(args.seed)
    v = torch.randn(pos.shape,generator=gen,**kw)*torch.sqrt(KB*args.temp/masses[:,None])
    if not args.no_fix_com: v -= (v*masses[:,None]).sum(0)/masses.sum()
    data = AtomicData(positions=pos, atomic_numbers=torch.as_tensor(atoms.numbers,device='cuda',dtype=torch.long),
                      atomic_masses=masses, velocities=v, forces=torch.zeros_like(pos),
                      energy=torch.zeros((1,1),**kw), cell=torch.as_tensor(atoms.cell.array,**kw).reshape(1,3,3),
                      pbc=torch.ones((1,3),device='cuda',dtype=torch.bool))
    batch = Batch.from_data_list([data],device=torch.device('cuda'))
    check_state_dtype(batch)
    print(f'GPU MD state: {batch.positions.dtype}', flush=True)
    return batch


def check_state_dtype(batch):
    for name in ('positions', 'velocities', 'forces', 'atomic_masses', 'cell', 'energy'):
        value = getattr(batch, name)
        if value.dtype != torch.float32:
            raise RuntimeError(f'Unexpected GPU state dtype: {name}={value.dtype}')


def snapshot(batch, atoms, stage, step, t):
    a = atoms.copy()
    a.calc = None
    a.set_constraint()
    a.positions[:] = batch.positions.detach().cpu().numpy()
    # Toolkit internal velocity = sqrt(eV/amu), same as ASE internal velocity.
    a.set_velocities(batch.velocities.detach().cpu().numpy())
    a.info.update(stage=stage,step=step,time_ps=t)
    return a


def run_stage(batch, model, atoms, args, stage, steps, dt, gamma, seed, path, logpath, ti, li):
    if not steps: return batch
    hook = CheckedNeighbors(model.model_config.neighbor_config,skin=args.neighbor_skin,
                            max_neighbors=args.max_neighbors,stage=DynamicsStage.BEFORE_COMPUTE,
                            method=None if args.neighbor_method=='auto' else args.neighbor_method)
    dyn = COMLangevin(model=model,dt=dt,temperature=args.temp,friction=gamma,
                      random_seed=seed,n_steps=steps,fix_com=not args.no_fix_com)
    dyn.register_hook(hook)
    print(f'\n{stage.upper()} | {steps:,} steps | dt {dt} fs | skin {args.neighbor_skin} A',flush=True)
    dof = 3*len(atoms)-(0 if args.no_fix_com else 3)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter(); last=begin; last_step=0
    # Optional diagnostic profile; use a separate run for timing comparisons.
    prof = None
    if stage=='production' and args.profile_steps:
        prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=False)
        prof.start()
    from ase.io.trajectory import Trajectory
    out = Trajectory(path,'w') if args.trajectory_format=='traj' else open(path,'w',buffering=1024*1024)
    try:
        with open(logpath,'w',buffering=65536) as log:
            log.write('step time_ps temperature_K Epot_eV Ekin_eV total_eV ms_per_step ns_per_day allocated_GiB reserved_GiB\n')
            for step in range(1,steps+1):
                batch,_ = dyn.step(batch)
                if prof is not None:
                    prof.step()
                    if step==min(steps,args.profile_steps):
                        prof.stop(); prof.export_chrome_trace(args.profile_trace); prof=None
                if step%ti==0 or step%li==0 or step==steps:
                    # Check the actual MD state, not agreement with a reference graph.
                    finite = torch.stack([torch.isfinite(getattr(batch, name)).all()
                                          for name in ('positions', 'velocities', 'forces', 'energy')]).all()
                    if not bool(finite):
                        raise RuntimeError(f'MD numerical instability: nonfinite state at {stage} step {step}')
                if step%ti==0 or step==steps:
                    a = snapshot(batch,atoms,stage,step,step*dt/1000)
                    if args.trajectory_format=='traj': out.write(a)
                    else: write(out,a,format='extxyz',write_results=False)
                if step%li==0 or step==steps:
                    torch.cuda.synchronize(); now=time.perf_counter()
                    ke=float((.5*batch.atomic_masses.reshape(-1,1)*batch.velocities.square()).sum().item())
                    ep=float(batch.energy.reshape(-1)[0].item()); T=2*ke/(dof*KB)
                    if not np.isfinite([ke,ep,T]).all(): raise RuntimeError('Nonfinite MD observables')
                    ms=1000*(now-last)/(step-last_step); rate=86.4*dt/ms
                    alloc=torch.cuda.memory_allocated()/2**30; reserved=torch.cuda.memory_reserved()/2**30
                    log.write(f'{step} {step*dt/1000:.8f} {T:.6f} {ep:.8f} {ke:.8f} {ep+ke:.8f} {ms:.6f} {rate:.6f} {alloc:.4f} {reserved:.4f}\n'); log.flush()
                    print(f'{stage} {step}/{steps} T={T:.2f} K | {ms:.3f} ms/step | {rate:.5f} ns/day | GPU allocated/reserved {alloc:.2f}/{reserved:.2f} GiB',flush=True)
                    last=now; last_step=step
    finally:
        out.close()
        if prof is not None: prof.stop(); prof.export_chrome_trace(args.profile_trace)
    torch.cuda.synchronize(); elapsed=time.perf_counter()-begin
    print(f'{stage.upper()} SUMMARY: {1000*elapsed/steps:.4f} ms/step | {steps*dt/1e6*86400/elapsed:.6f} ns/day | wall {elapsed:.2f} s | peak allocated {torch.cuda.max_memory_allocated()/2**30:.2f} GiB',flush=True)
    return batch


def select_neighbor_skin(cell, cutoff, requested):
    """Cap the skin using the shortest perpendicular cell height, not vector length."""
    heights = 1.0 / np.linalg.norm(np.linalg.inv(np.asarray(cell)), axis=0)
    hmin = float(heights.min())
    limit = 0.5 * hmin - cutoff
    # A small margin avoids equality and FP32 boundary rounding.
    margin = 0.01  # Angstrom
    if limit <= 0.0:
        raise ValueError(
            f'Unsupported periodic geometry: physical cutoff {cutoff:.6f} A '
            f'is not below half the shortest cell height {hmin/2:.6f} A. '
            'No nonnegative skin can satisfy the adapter restriction. '
            'Use native MACE neighbor construction or a physically justified larger cell.'
        )
    selected = max(0.0, min(float(requested), 0.8, limit - margin))
    # Round down to 0.01 A, never round up toward the forbidden boundary.
    selected = np.floor(selected * 100.0 + 1e-10) / 100.0
    print(f'Shortest perpendicular cell height: {hmin:.6f} A', flush=True)
    print(f'Physical MACE cutoff: {cutoff:.6f} A | requested skin: {requested:.6f} A | selected skin: {selected:.6f} A', flush=True)
    print(f'Neighbor search radius: {cutoff + selected:.6f} A | half shortest height: {hmin/2:.6f} A', flush=True)
    return float(selected)


def main():
    a=options()
    if not torch.cuda.is_available(): raise RuntimeError('NVIDIA CUDA GPU required')
    for pkg in ('nvalchemi-toolkit','nvalchemi-toolkit-ops','mace-torch','cuequivariance','torch'):
        print(pkg,md.version(pkg),flush=True)
    print('GPU:',torch.cuda.get_device_name(0),'| MACE model:',a.model,'| CuEq only; native PolarMACE electrostatics',flush=True)
    atoms = read(a.xyz_file)

    # Match the original MD cell initialization exactly.
    if atoms.cell.volume < 1e-3:

        padding = a.cell_padding  # Angstrom per side

        pos = atoms.get_positions()

        mins = pos.min(axis=0)
        maxs = pos.max(axis=0)

        cell = maxs - mins + 2 * padding

        atoms.translate(-mins + padding)
        atoms.set_cell(cell)
        atoms.set_pbc([True, True, True])

        print(f"Simulation cell inferred from atomic positions (padding {padding:g} A per side)", flush=True)

    if not np.all(atoms.pbc) or atoms.cell.volume < 1e-3:
        raise ValueError("A valid fully periodic simulation cell is required")

    print(f"Number of atoms: {len(atoms)}")
    print(f"Cell: {atoms.cell.cellpar()}")
    print(f"PBC: {atoms.pbc}")
    print(f"Volume: {atoms.cell.volume:.6f} A^3")
    if any(not isinstance(c,FixCom) for c in atoms.constraints):
        raise ValueError('Only center-of-mass constraint is supported')
    atoms.set_constraint()
    atoms.info.update(charge=a.charge,spin=a.spin,external_field=[0.,0.,0.])
    atoms.calc=None
    calc=mace_polar(model=a.model,device='cuda',default_dtype='float32',compute_stress=False,
                    enable_cueq=True,enable_oeq=False,compile_mode=None)
    if not any('cuequivariance' in type(m).__module__.lower() for m in calc.models[0].modules()):
        raise RuntimeError('CuEq not activated')
    model=PolarAdapter(calc,atoms,a)
    # Fixed NVT cell: select the skin once without changing the lattice or cutoff.
    a.neighbor_skin = select_neighbor_skin(atoms.cell.array, model.physical_cutoff, a.neighbor_skin)
    print(f'Reference diagnostics: {"disabled" if a.neighbor_check_interval == 0 else str(a.neighbor_check_interval) + " force calls (warning only)"}', flush=True)
    batch=make_batch(atoms,a)
    eq_dt=a.equil_timestep_fs or a.timestep_fs
    eq_steps=round(a.equil_ps*1000/eq_dt)
    batch=run_stage(batch,model,atoms,a,'equilibration',eq_steps,eq_dt,a.equil_friction,a.seed+1,a.equil_output,a.equil_log,a.equil_traj_interval,a.equil_log_interval)
    write(a.equilibrated_xyz,snapshot(batch,atoms,'equilibrated',eq_steps,eq_steps*eq_dt/1000),format='extxyz')
    # Different deterministic random stream for the production stage.
    batch=run_stage(batch,model,atoms,a,'production',a.steps,a.timestep_fs,a.friction,a.seed+eq_steps+2,a.output,a.log,a.traj_interval,a.log_interval)
    write(a.final_xyz,snapshot(batch,atoms,'final',a.steps,a.steps*a.timestep_fs/1000),format='extxyz')
    print('MD completed successfully',flush=True)

if __name__=='__main__': main()
