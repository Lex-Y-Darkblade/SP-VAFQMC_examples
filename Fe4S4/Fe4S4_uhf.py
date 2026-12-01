"""Runtime flip UHF in the spatial basis of ham_fe4s4_lmo.pth.

Its integrals equal FCIDUMPfe4s4 elementwise, so the original Fe-site indices
and high-spin -> flipped density -> UHF/Newton procedure apply unchanged.
"""

from __future__ import annotations

import numpy as np
import pyscf
from pyscf import ao2mo, gto, scf

from pynqs.utils.pyscf_helper.integral import spin_to_spatial

FE_ORBITALS = (
    (2, 3, 4, 5, 6),
    (7, 8, 9, 10, 11),
    (24, 25, 26, 27, 28),
    (29, 30, 31, 32, 33),
)


def solve_flip_initial_wfn(data: dict, x: int) -> tuple[tuple[np.ndarray, np.ndarray], dict]:
    """Return occupied orbitals and diagnostics for one unprojected M_S=0 UHF.

    SCF uses the archive's original integrals in native PySCF arithmetic;
    the caller casts the occupied orbitals to the VAF runtime precision.
    """
    if x not in (1, 2, 3):
        raise ValueError(f"expected x in (1, 2, 3), got {x}")
    h1e, eri = spin_to_spatial(data["h1e"], data["h2e"], int(data["sorb"]))
    h1e, eri = h1e.numpy(), eri.numpy()
    norb = h1e.shape[0]
    mol = gto.M()
    mol.nelectron = int(data["nele"])
    mol.spin = 18
    mol.verbose = 0
    mol.enuc = float(data["ecore"])
    high_spin = scf.UHF(mol)
    high_spin.get_hcore = lambda *args: h1e
    high_spin.get_ovlp = lambda *args: np.eye(norb)
    high_spin._eri = ao2mo.restore(8, eri, norb)
    high_spin.max_cycle = 1000
    high_spin.level_shift = 0.0
    high_spin.conv_tol = 1e-10
    high_spin.kernel()
    if not high_spin.converged:
        raise RuntimeError("High-spin UHF did not converge")

    da, db = high_spin.make_rdm1()
    high_spin_energy = float(high_spin.e_tot)
    mol.spin = 0
    for center in (0, x):
        index = np.ix_(FE_ORBITALS[center], FE_ORBITALS[center])
        # Swap only each local diagonal block, as in the original flip helper.
        da[index], db[index] = db[index].copy(), da[index].copy()
    mf = high_spin.copy()
    mf.level_shift = 1.0
    mf.conv_tol = 1e-4
    mf.kernel(dm0=(da, db))
    mf = scf.newton(mf)
    mf.conv_tol = 1e-10
    mf.kernel()
    if not mf.converged or not np.isfinite(mf.e_tot):
        raise RuntimeError(f"flip0{x} Newton-UHF did not converge to a finite energy")

    coeff = tuple(mf.mo_coeff[s][:, mf.mo_occ[s] > 0].copy() for s in (0, 1))
    for c, nocc in zip(coeff, (int(data["noa"]), int(data["nob"]))):
        if c.shape != (norb, nocc) or not np.allclose(c.T @ c, np.eye(nocc), atol=1e-8):
            raise RuntimeError(f"Invalid flip0{x} occupied orbitals: shape={c.shape}")
    da, db = mf.make_rdm1()
    fe_populations = [
        (float(da.diagonal()[list(idx)].sum()), float(db.diagonal()[list(idx)].sum())) for idx in FE_ORBITALS
    ]
    expected_signs = np.array([-1 if i in (0, x) else 1 for i in range(4)])
    local_spin = np.array([a - b for a, b in fe_populations])
    if not np.all(expected_signs * local_spin > 0):
        raise RuntimeError(f"flip0{x} converged to a different Fe spin pattern: {local_spin}")
    return coeff, {
        "flip": f"flip0{x}",
        "energy": float(mf.e_tot),
        "high_spin_energy": high_spin_energy,
        "spin_square": float(mf.spin_square()[0]),
        "converged": bool(mf.converged),
        "fe_alpha_beta_populations": fe_populations,
        "pyscf_version": pyscf.__version__,
    }
