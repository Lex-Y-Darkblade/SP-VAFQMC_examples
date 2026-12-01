# SP-VAFQMC examples

This repository contains the calculation scripts, Hamiltonian integrals, and optimized trial wavefunctions for **Spin-Projected Variational Auxiliary-Field Quantum Monte Carlo for Strongly Correlated Molecules**.

## PyNQS

The calculations use PyNQS, PyTorch, and PySCF. The PyNQS extensions must support 64 spin orbitals for N2 and Fe2S2 and 128 for Fe4S4. The SP-VAFQMC implementation used in the paper is awaiting synchronization with the [public PyNQS repository](https://github.com/Quantum-Chemistry-Group-BNU/PyNQS).

Git LFS tracks the Hamiltonian and checkpoint files (`.pth`).

## Files

Each system directory contains its calculation scripts and inputs. Run each calculation with `torchrun` from the corresponding system directory. The measurement scripts use the supplied checkpoints by default.

In the scripts, `GHF` denotes unprojected VAFQMC[GHF] and `pUHF` denotes singlet SP-VAFQMC[UHF]. For Fe4S4, `-x 1`, `-x 2`, and `-x 3` select BS1, BS2, and BS3.

| File pattern | Description |
| --- | --- |
| `*-optimization-Muon.py`, `*-optimization-AdaBelief.py` | Optimize the wavefunction and track the energy and total spin. The Fe2S2 and Fe4S4 AdaBelief scripts also save intermediate checkpoints. |
| `*-energy.py` | Measure the variational energy of a frozen checkpoint. Fe4S4 has final checkpoints for all three spin isomers and intermediate checkpoints for BS2. |
| `*-AFQMC.py` | Estimate the phaseless AFQMC energy using a saved VAFQMC[GHF] or SP-VAFQMC[UHF] trial. |
| `Fe2S2-1rdm.py` | Measure the spatial one-particle reduced density matrix for calculating natural orbital occupations. |
| `Fe4S4-sisj.py` | Measure the spin correlations between Fe sites. |
| `Fe4S4_uhf.py` | Generate the three broken-symmetry UHF starting determinants. |
| `ham_*.pth` | Store molecular integrals for N2 at 3.6 Bohr in the cc-pVDZ RHF orbital basis and for the Fe2S2 (30 electrons, 20 orbitals) and Fe4S4 (54 electrons, 36 orbitals) active spaces in localized orbitals. |
| `checkpoint_*.pth` | Store AdaBelief wavefunctions. Numbered files identify the optimization step. The `*_1rdm.pth` and `*_sisj.pth` files hold the independently optimized trials used for those property measurements. |

The original Fe2S2 and Fe4S4 integrals are available from the [iron–sulfur active-space model repository](https://github.com/zhendongli2008/Active-space-model-for-Iron-Sulfur-Clusters/tree/main/Fe2S2_and_Fe4S4).
