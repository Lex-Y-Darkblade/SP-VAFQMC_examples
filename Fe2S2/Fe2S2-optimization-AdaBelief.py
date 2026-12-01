#!/usr/bin/env python
"""Fe2S2 pUHF/GHF VAFQMC with AdaBelief from a runtime UHF reference.

Launch with torchrun and -type pUHF or -type GHF; other settings are below.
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
from torch.optim.lr_scheduler import LambdaLR

os.environ["MAX_SORB"] = "64"

from pynqs.config import dtype_config
from pynqs.distributed import get_rank, get_world_size
from pynqs.utils import setup_seed
from pynqs.utils.loggings import dist_print
from pynqs.vafqmc import (
    AdaBelief,
    ExactSpinProjectionParams,
    HMCParams,
    MasterVAFQMCAnsatz,
    VAFQMCEnergyParams,
    VAFQMCHamiltonian,
    VAFQMCLogParams,
    VAFQMCOptimizer,
)

from pynqs.vafqmc.hamiltonian import UHFSCFParams, make_electron_info, solve_uhf_initial_wfn

# 1. Inputs and runtime
molecule = "Fe2S2"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("-type", choices=("pUHF", "GHF"), required=True, help="VAFQMC wavefunction type")
state = parser.parse_args().type
integrals = "ham_fe2s2_lmo.pth"
run_name = f"{molecule}-VAF-AdaBelief-{state}"
device = "cuda"
seed = 444
use_float64 = False

# Runtime UHF: reproduce the low-energy solution found in the local guess scan.
uhf_init_break = 2.0  # Opposite diagonal density perturbations for alpha and beta.
uhf_params = UHFSCFParams(
    conv_tol=1e-10,
    max_cycle=200,
    check_stability=True,
    reference_energy=-116.5126906094,
    energy_tolerance=1e-5,
)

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
sampler_seed = 1

# 4. Energy evaluation and logging
energy_params = VAFQMCEnergyParams()

# 5. Optimization and learning-rate schedule
max_iter = 40000
intermediate_steps = [1000, 2000, 3000, 4000, 5000, 10000, 20000]
lr_start = 3e-4
lr_delay = 5e3
lr_decay = 1.0
lr_sh = lambda step: (1.0 / (1.0 + step / lr_delay)) ** lr_decay

sign_constraint_mode = "penalty"
sign_factor = 1.0
sign_target = 0.7
grad_clip = 1.0
grad_clip_mode = "norm"


# The trusted integral archive also contains NumPy amplitudes.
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
                uhf_result[0] = solve_uhf_initial_wfn(
                    hamiltonian, params=uhf_params, init_break=uhf_init_break, device="cpu", log=False
                )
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
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        opt = AdaBelief(trainable_params, lr=lr_start)
        lr_scheduler = LambdaLR(opt, lr_lambda=lr_sh)
        driver = VAFQMCOptimizer(
            hamiltonian=hamiltonian,
            ansatz=model,
            opt=opt,
            lr_scheduler=lr_scheduler,
            projection_params=projection_params,
            sampler_params=sampler_params,
            energy_params=energy_params,
            log_params=VAFQMCLogParams(log_path=None),
            max_iter=max_iter,
            sign_constraint_mode=sign_constraint_mode,
            sign_factor=sign_factor,
            sign_target=sign_target,
            grad_clip=grad_clip,
            grad_clip_mode=grad_clip_mode,
            prefix=str(prefix),
            intermediate=intermediate_steps,
        )
        driver.run()
    finally:
        logger.complete()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
