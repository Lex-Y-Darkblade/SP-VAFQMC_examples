#!/usr/bin/env python
"""Measure the 4 x 4 Fe-center spin correlation matrix of a frozen Fe4S4 VAFQMC state.

Use -x {1,2,3} and -type {GHF,pUHF} to sample one checkpoint for 40000 rounds.
Rows and columns follow Fe centers 0 through 3 in FE_ORBITALS.
"""

from __future__ import annotations

import argparse
import os
import uuid
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from loguru import logger
from torch.nn.parallel import DistributedDataParallel as DDP

os.environ["MAX_SORB"] = "128"

from pynqs.config import dtype_config
from pynqs.distributed import get_rank, get_world_size
from pynqs.utils import setup_seed
from pynqs.utils.loggings import dist_print
from pynqs.vafqmc import (
    ExactSpinProjectionParams,
    HMCParams,
    MasterVAFQMCAnsatz,
    VAFQMCEnergyParams,
    VAFQMCHamiltonian,
    VAFQMCLogParams,
    VAFQMCOptimizer,
)

from pynqs.vafqmc.hamiltonian import make_electron_info
from pynqs.vafqmc.property import calc_sisj

from Fe4S4_uhf import FE_ORBITALS, solve_flip_initial_wfn

# 1. Inputs and runtime
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("-type", choices=("pUHF", "GHF"), required=True, help="VAFQMC wavefunction type")
parser.add_argument(
    "-x", type=int, choices=(1, 2, 3), required=True, help="Select the flip0X VAFQMC checkpoint"
)
args = parser.parse_args()
state = args.type
flip_x = args.x
molecule = f"Fe4S4-flip0{flip_x}"
integrals = "ham_fe4s4_lmo.pth"
checkpoint = (
    f"checkpoint_fe4s4_BS{flip_x}_GHF_sisj.pth"
    if state == "GHF"
    else f"checkpoint_fe4s4_BS{flip_x}_pUHF_40000.pth"
)
series = "S2" if state == "GHF" else "intermediate"
run_name = f"{molecule}-VAF-AdaBelief-{state}-{series}-sisj"
device = "cuda"
seed, sampler_seed = (555, 2) if (flip_x, state) == (1, "pUHF") else (444, 1)
use_float64 = False

# 2. Wavefunction construction and spin projection
spin_structure = "uhf" if state == "pUHF" else "ghf"
target_spin = 0.0
projection_params = ExactSpinProjectionParams(target_spin=target_spin) if state == "pUHF" else None
init_random = 0.1  # Perturb the propagators.
n_aux_fields = 100

# 3. HMC sampling (global walker count; split evenly over ranks in main)
n_walkers = 1024
n_sweep = 30
sample_interval = 3
hmc_dt = 0.333
n_leapfrog = 3
iter0_extra_therm = 100
therm_step = 0
starting = "random"
use_last = True

# 4. Energy evaluation and logging
energy_params = VAFQMCEnergyParams()
property_log_interval = 100  # Combine raw Si.Sj numerators and denominators every 100 rounds.

# 5. Frozen sampling length
max_iter = 40000


integral_data = torch.load(integrals, map_location="cpu", weights_only=False)
sorb = int(integral_data["sorb"])
if not 0 < sorb <= int(os.environ["MAX_SORB"]):
    raise ValueError(
        f"sorb={sorb} exceeds MAX_SORB={os.environ['MAX_SORB']}; adjust it before importing pynqs"
    )


def main() -> None:
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"Training checkpoint not found: {checkpoint}")
    if device not in ("cpu", "cuda"):
        raise ValueError(f"unsupported device={device!r}; expected 'cpu' or 'cuda'")
    dist.init_process_group("nccl" if device == "cuda" else "gloo")
    try:
        runtime_device = torch.device(device)
        if device == "cuda":
            runtime_device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(runtime_device)
        dtype_config.apply(use_complex=True, use_float64=use_float64, device=runtime_device)
        setup_seed(seed)
        torch.set_printoptions(precision=6)
        if n_walkers < get_world_size() or n_walkers % get_world_size():
            raise ValueError("Global n_walkers must be positive and divisible by world_size")

        run_id = [uuid.uuid4().hex if get_rank() == 0 else None]
        dist.broadcast_object_list(run_id, src=0, device=runtime_device)
        label = f"{run_name}-{run_id[0]}"
        log_file = Path(f"log/{label}.log")
        prefix = Path(f"tmp/{label}")
        collision = [
            log_file.exists() or any(prefix.parent.glob(f"{prefix.name}*")) if get_rank() == 0 else None
        ]
        dist.broadcast_object_list(collision, src=0, device=runtime_device)
        if collision[0]:
            raise FileExistsError(f"{molecule} VAFQMC output label already exists: {label}")
        logger.remove()
        logger.add(dist_print, format="{message}", enqueue=True, level="INFO")

        # Own the file sink from startup so SCF diagnostics survive driver.run().
        if get_rank() == 0:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            logger.add(str(log_file), format="{message}", enqueue=True, level="INFO", mode="x")

        electron_info = make_electron_info(integral_data, device=runtime_device)
        hamiltonian = VAFQMCHamiltonian.from_electron_info(electron_info)
        uhf_result = [None, None]
        if get_rank() == 0:
            try:
                uhf_result[0] = solve_flip_initial_wfn(integral_data, flip_x)
            except Exception as exc:
                uhf_result[1] = f"{type(exc).__name__}: {exc}"
                logger.error("UHF initialization failed: {}", uhf_result[1], master=True)
        # Broadcast failures too, so every rank exits before ansatz/DDP construction.
        dist.broadcast_object_list(uhf_result, src=0, device=runtime_device)
        if uhf_result[1] is not None:
            raise RuntimeError(uhf_result[1])
        coeff, uhf_info = uhf_result[0]
        hamiltonian.initial_wfn = tuple(
            torch.as_tensor(c, dtype=dtype_config.complex_dtype, device=runtime_device) for c in coeff
        )
        if get_rank() == 0:
            logger.info("UHF reference (before projection): {}", uhf_info, master=True)
        logger.info(
            "{} {} VAFQMC: integrals={}, norb={}, nele={}, nchol={}",
            molecule,
            state,
            integrals,
            hamiltonian.norb,
            hamiltonian.nele,
            hamiltonian.chol.shape[0],
            master=True,
        )

        ansatz = MasterVAFQMCAnsatz.from_hamiltonian(
            hamiltonian,
            max_nhs=n_aux_fields,
            init_random=init_random,
            spin_structure=spin_structure,
        )
        logger.info("n_aux_fields: {}", ansatz.n_aux_fields, master=True)
        logger.info("n_param: {}", sum(p.numel() for p in ansatz.parameters()), master=True)
        logger.info(
            "n_param_requires_grad: {}",
            sum(p.numel() for p in ansatz.parameters() if p.requires_grad),
            master=True,
        )
        if runtime_device.type == "cuda":
            model = DDP(ansatz, device_ids=[runtime_device.index], output_device=runtime_device.index)
        else:
            model = DDP(ansatz)

        sampler_params = HMCParams(
            starting=starting,
            n_walker=n_walkers // get_world_size(),
            iter0_extra_therm=iter0_extra_therm,
            therm_step=therm_step,
            n_sweep=n_sweep,
            sample_interval=sample_interval,
            hmc_dt=hmc_dt,
            n_leapfrog=n_leapfrog,
            use_last=use_last,
            seed=sampler_seed,
        )
        driver = VAFQMCOptimizer(
            hamiltonian=hamiltonian,
            ansatz=model,
            checkpoint=checkpoint,
            only_sample=True,
            use_spin_raising=False,
            callback=partial(calc_sisj, groups=FE_ORBITALS),
            projection_params=projection_params,
            sampler_params=sampler_params,
            energy_params=energy_params,
            log_params=VAFQMCLogParams(log_path=None, property_log_interval=property_log_interval),
            max_iter=max_iter,
            prefix=str(prefix),
        )
        logger.info(
            "Frozen checkpoint: {}; sampling rounds: {}; Si.Sj blocks use Fe orbital groups {}",
            checkpoint,
            max_iter,
            FE_ORBITALS,
            master=True,
        )
        driver.run()
    finally:
        logger.complete()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
