#!/usr/bin/env python
"""Measure the frozen VAFQMC energy of a Fe2S2 intermediate AFVAF trial.

Launch with torchrun, -step {2000,3000,5000,10000,40000}, and -type {GHF,pUHF}.
"""

from __future__ import annotations

import argparse
import os
import uuid
from pathlib import Path

import torch
import torch.distributed as dist
from loguru import logger
from torch.nn.parallel import DistributedDataParallel as DDP

os.environ["MAX_SORB"] = "64"

from pynqs.config import dtype_config
from pynqs.distributed import get_rank, get_world_size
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

# 1. Inputs and runtime
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("-type", choices=("pUHF", "GHF"), required=True, help="VAFQMC trial wavefunction type")
parser.add_argument(
    "-step",
    type=int,
    choices=(2000, 3000, 5000, 10000, 40000),
    required=True,
    help="VAFQMC optimization step",
)
args = parser.parse_args()
state = args.type
checkpoint_step = args.step
molecule = "Fe2S2"
integrals = "ham_fe2s2_lmo.pth"
run_name = f"{molecule}-VAF-intermediate-energy-{state}-{checkpoint_step}"
device = "cuda"
use_float64 = False
checkpoint_file = f"checkpoint_fe2s2_{state}_{checkpoint_step}.pth"
only_sample = True

# 2. Wavefunction construction
spin_structure = "uhf" if state == "pUHF" else "ghf"
target_spin = 0.0
projection_params = ExactSpinProjectionParams(target_spin=target_spin) if state == "pUHF" else None
n_aux_fields = 100

# 3. HMC sampling (global walker count; split evenly over ranks in main)
n_walkers = 1024
n_sweep = 30
sample_interval = 3
hmc_dt = 0.333
n_leapfrog = 3
iter0_extra_therm = 100
therm_step = 0
use_last = True
sampler_seed = 1

# 4. Energy evaluation and logging
energy_params = VAFQMCEnergyParams()

# 5. Measurement length
max_iter = 40000


# The trusted Fe2S2 archive also contains NumPy amplitudes.
integral_data = torch.load(integrals, map_location="cpu", weights_only=False)
sorb = int(integral_data["sorb"])
if not 0 < sorb <= int(os.environ["MAX_SORB"]):
    raise ValueError(
        f"sorb={sorb} exceeds MAX_SORB={os.environ['MAX_SORB']}; adjust it before importing pynqs"
    )


def main() -> None:
    if device not in ("cpu", "cuda"):
        raise ValueError(f"unsupported device={device!r}; expected 'cpu' or 'cuda'")
    dist.init_process_group("nccl" if device == "cuda" else "gloo")
    try:
        runtime_device = torch.device(device)
        if device == "cuda":
            runtime_device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(runtime_device)
        dtype_config.apply(use_complex=True, use_float64=use_float64, device=runtime_device)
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

        # Own the file sink from startup so checkpoint diagnostics survive driver.run().
        if get_rank() == 0:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            logger.add(str(log_file), format="{message}", enqueue=True, level="INFO", mode="x")

        electron_info = make_electron_info(integral_data, device=runtime_device)
        hamiltonian = VAFQMCHamiltonian.from_electron_info(electron_info)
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

        # Initial values only allocate the model; checkpoint loading restores all parameters and buffers.
        ansatz = MasterVAFQMCAnsatz.from_hamiltonian(
            hamiltonian,
            max_nhs=n_aux_fields,
            init_random=0.0,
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
            projection_params=projection_params,
            sampler_params=sampler_params,
            energy_params=energy_params,
            log_params=VAFQMCLogParams(log_path=None),
            max_iter=max_iter,
            only_sample=only_sample,
            use_spin_raising=False,
            checkpoint=checkpoint_file,
            prefix=str(prefix),
        )
        if driver.sampler_last is None:
            raise ValueError("Checkpoint has no saved HMC fields")
        driver.run()
    finally:
        logger.complete()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
