#!/usr/bin/env python
"""Measure the VAFQMC energy of a frozen Fe4S4 GHF or pUHF trial.

Select BS1, BS2, or BS3 with -x (default 2). All three have a step-40000
checkpoint (the default). BS2 also has checkpoints at steps 5000, 10000, and 20000.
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

# 1. Inputs and runtime
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("-type", choices=("pUHF", "GHF"), required=True, help="VAFQMC trial wavefunction type")
parser.add_argument("-x", type=int, choices=(1, 2, 3), default=2, help="Broken-symmetry state (default: BS2)")
parser.add_argument(
    "-step", type=int, choices=(5000, 10000, 20000, 40000), default=40000, help="VAFQMC optimization step"
)
args = parser.parse_args()
if args.x != 2 and args.step != 40000:
    parser.error("BS1 and BS3 only have step-40000 checkpoints; use -x 2 for intermediate steps")
state = args.type
flip_x = args.x
checkpoint_step = args.step
molecule = f"Fe4S4-flip0{flip_x}"
integrals = "ham_fe4s4_lmo.pth"
run_name = f"{molecule}-VAF-energy-{state}-{checkpoint_step}"
device = "cuda"
use_float64 = False
checkpoint_file = f"checkpoint_fe4s4_BS{flip_x}_{state}_{checkpoint_step}.pth"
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
# Match the frozen energy measurements, including the BS1 pUHF spin-correlation run.
seed, sampler_seed = (555, 2) if (flip_x, state) == (1, "pUHF") else (444, 1)

# 4. Energy evaluation and logging
energy_params = VAFQMCEnergyParams()

# 5. Measurement length
max_iter = 40000
# For the step-5000 pUHF checkpoint, the reported BS2 energy uses the first 30000 rounds.


# The trusted Fe4S4 archive also contains NumPy amplitudes.
integral_data = torch.load(integrals, map_location="cpu", weights_only=False)
sorb = int(integral_data["sorb"])
if not 0 < sorb <= int(os.environ["MAX_SORB"]):
    raise ValueError(
        f"sorb={sorb} exceeds MAX_SORB={os.environ['MAX_SORB']}; adjust it before importing pynqs"
    )


def main() -> None:
    if not Path(checkpoint_file).is_file():
        raise FileNotFoundError(f"Training checkpoint not found: {checkpoint_file}")
    if device not in ("cpu", "cuda"):
        raise ValueError(f"unsupported device={device!r}; expected 'cpu' or 'cuda'")
    dist.init_process_group("nccl" if device == "cuda" else "gloo")
    try:
        runtime_device = torch.device(device)
        if device == "cuda":
            runtime_device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(runtime_device)
        dtype_config.apply(use_complex=True, use_float64=use_float64, device=runtime_device)
        if checkpoint_step == 40000:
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
