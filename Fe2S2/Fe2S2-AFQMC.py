#!/usr/bin/env python
"""Measure the Fe2S2 phaseless AFQMC energy with an AdaBelief GHF or pUHF trial.

Select the VAFQMC checkpoint with -step and -type, for example -step 2000 -type GHF.
"""

from __future__ import annotations

import argparse
import os
import uuid
from pathlib import Path

os.environ["MAX_SORB"] = "64"

import torch
import torch.distributed as dist
from loguru import logger
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

from pynqs.afqmc import AFQMCConfig, AFQMCStage, VAFQMCAFQMC, VAFQMCTrialConfig
from pynqs.config import dtype_config
from pynqs.distributed import get_rank
from pynqs.utils import setup_seed
from pynqs.utils.loggings import dist_print
from pynqs.vafqmc import FixedMSpinProjection, MasterVAFQMCAnsatz, VAFQMCHamiltonian
from pynqs.vafqmc.hamiltonian import make_electron_info, make_initial_wfn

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
checkpoint = f"checkpoint_fe2s2_{state}_{checkpoint_step}.pth"
run_name = f"{molecule}-AFVAF-{state}-intermediate-{checkpoint_step}"
seed = 444
use_float64 = False

# 2. Trial construction and evaluation
spin_structure = "uhf" if state == "pUHF" else "ghf"
target_spin = 0.0  # pUHF only; match the VAFQMC calculation.

# 3. Common AFQMC schedule, trial HMC sampling and measurements
dt = 0.01

n_walkers = 512
trial_n_samples = 32
n_eq_steps = 20000
n_blocks = 0
n_block_steps = 200

trial_hmc_dt = 0.333
trial_n_leapfrog = 3
sample_update_steps = 2

trial_burn_in = 100
trial_rethermal_steps = 100

n_measure_samples = 10  # Energy measurements per walker at the end of each production block.

# None inherits the previous stage; stage 1 inherits the common settings.
stages = [
    AFQMCStage(),
    AFQMCStage(
        dt=0.005,
        trial_n_samples=64,
        n_eq_steps=20000,
        n_blocks=1000,
    ),
]

# 4. Per-GPU batch sizes (4 x 24 GB, FP32)
trial_sample_batch_size = 16384  # Stage 2 on four GPUs has 128 local walkers x 64 samples.
# Retain the Fe4S4 batch limits; Fe2S2's projection node count is inferred automatically.
trial_estimator_batch_size = 8192 * 5 if state == "pUHF" else 16384

# 5. AFQMC propagation and population control
ortho_freq = 5
pop_control_freq = 5
min_weight = 1.0e-8
max_weight = 100.0


def main() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    try:
        dtype_config.apply(use_complex=True, use_float64=use_float64, device=device)
        setup_seed(seed)
        data = torch.load(integrals, map_location="cpu", weights_only=False)
        electron_info = make_electron_info(data, device=device)
        hamiltonian = VAFQMCHamiltonian.from_electron_info(electron_info)
        hamiltonian.initial_wfn = make_initial_wfn(data, device=device)

        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model_state = saved["model"]
        consume_prefix_in_state_dict_if_present(model_state, "module.")

        # Infer model size from tensors; use the explicit trial settings above.
        ansatz = MasterVAFQMCAnsatz.from_hamiltonian(
            hamiltonian,
            spin_structure=spin_structure,
            init_tsteps=(0.01,) * model_state["ts_v"].numel(),  # Placeholders; overwritten below.
            max_nhs=model_state["vhs_linears.0.weight"].shape[1],
        )
        ansatz.load_state_dict(model_state)
        ansatz.requires_grad_(False).eval()
        e_estimate_init = float(torch.as_tensor(saved["energy"][-2000:], dtype=torch.float64).mean())
        projection = None
        if state == "pUHF":
            projection = FixedMSpinProjection(
                norb=hamiltonian.norb,
                n_alpha=hamiltonian.noa,
                n_beta=hamiltonian.nob,
                target_spin=target_spin,
                device=device,
                dtype=dtype_config.real_dtype,
            )

        run_id = [uuid.uuid4().hex if get_rank() == 0 else None]
        dist.broadcast_object_list(run_id, src=0, device=device)
        label = f"{run_name}-{run_id[0]}"
        log_file = Path(f"log/{label}.log")
        prefix = Path(f"tmp/{label}")
        collision = [
            log_file.exists() or any(prefix.parent.glob(f"{prefix.name}*")) if get_rank() == 0 else None
        ]
        dist.broadcast_object_list(collision, src=0, device=device)
        if collision[0]:
            raise FileExistsError(f"{molecule} AFQMC output label already exists: {label}")
        logger.remove()
        logger.add(dist_print, format="{message}", enqueue=True, level="INFO")
        if get_rank() == 0:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            logger.add(str(log_file), format="{message}", enqueue=True, level="INFO", mode="x")

        trial_cfg = VAFQMCTrialConfig(
            n_samples=trial_n_samples,
            burn_in=trial_burn_in,
            sample_update_steps=sample_update_steps,
            hmc_dt=trial_hmc_dt,
            n_leapfrog=trial_n_leapfrog,
            sample_batch_size=trial_sample_batch_size,
            estimator_batch_size=trial_estimator_batch_size,
            seed=seed,
        )
        afqmc_cfg = AFQMCConfig(
            dt=dt,
            nsample=trial_n_samples,
            seed=seed,
            e_estimate_init=e_estimate_init,
            n_walkers=n_walkers,
            burn_in=trial_burn_in,
            sample_update_steps=sample_update_steps,
            trial_rethermal_steps=trial_rethermal_steps,
            n_eq_steps=n_eq_steps,
            n_block_steps=n_block_steps,
            n_blocks=n_blocks,
            stages=stages,
            n_measure_samples=n_measure_samples,
            measure_equil_energy=True,
            ortho_freq=ortho_freq,
            pop_control_freq=pop_control_freq,
            min_weight=min_weight,
            max_weight=max_weight,
            device=device,
            save_stage_checkpoints=True,
        )
        logger.info(
            "{} {} AFQMC: checkpoint={}, norb={}, nele={}, nchol={}, E_T(init)={:.12f}",
            molecule,
            state,
            checkpoint,
            hamiltonian.norb,
            hamiltonian.nele,
            hamiltonian.chol.shape[0],
            e_estimate_init,
            master=True,
        )
        # Omit phi0 so the backend samples initial ket walkers from the VAFQMC trial.
        driver = VAFQMCAFQMC(
            ansatz=ansatz,
            hamiltonian=hamiltonian,
            electron_info=electron_info,
            cfg=afqmc_cfg,
            trial_cfg=trial_cfg,
            projection=projection,
            prefix=str(prefix),
            measure_spin=False,
        )
        energies, _ = driver.run()
        if get_rank() == 0:
            offset = 0
            for index, stage in enumerate(driver.stages, 1):
                if stage.n_blocks == 0:
                    continue
                values = energies[offset : offset + stage.n_blocks].real
                offset += stage.n_blocks
                mean = values.mean().item()
                sem = values.std().item() / values.numel() ** 0.5
                logger.info(
                    "{} {} stage {}: mean={:.12f} Ha, naive SEM={:.3e} Ha, dt={}",
                    molecule,
                    state,
                    index,
                    mean,
                    sem,
                    stage.dt,
                    master=True,
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
