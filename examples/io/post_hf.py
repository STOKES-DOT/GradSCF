"""LiH/STO-3G on CPU. Record one HF reference, MP3, CCSD and (T) in Hartree.

Run with PYTHONPATH=src JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python examples/io/post_hf.py
The optional io extra provides HDF5 support. Each run uses a new directory.
"""
from pathlib import Path
from tempfile import mkdtemp

from gradscf import cc, gto, io, mp, scf


def main():
    root = Path("artifacts")
    root.mkdir(exist_ok=True)
    directory = Path(mkdtemp(prefix="lih-", dir=root))
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", unit="Angstrom")
    with io.record(directory, verbose=4, save="restart") as job:
        mf = scf.RHF(mol).run()
        mp.MP3(mf).run()
        ground = cc.CCSD(mf).run()
        ground.ccsd_t()

    # The last record contains the corrected energy. The CCSD object is unchanged.
    result = io.load(directory / "results.h5")
    print(f"CCSD      {float(ground.e_tot): .12f} Ha")
    print(f"(T)       {result.triples_correction: .12f} Ha")
    print(f"CCSD(T)   {result.total_energy: .12f} Ha")
    print("Reference record", job.records[0].key)
    print("Saved results in", directory)


if __name__ == "__main__":
    main()
