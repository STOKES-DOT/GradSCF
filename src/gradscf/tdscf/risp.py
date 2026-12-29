"""The sp/s Coulomb/exchange variant of the molecular RIS model."""

from . import ris


class TDA(ris.TDA):
    """TDA-risp. Hydrogen carries only s functions when included."""

    _mode = "risp"


class TDDFT(ris.TDDFT):
    """TDDFT-risp, including the crossed exchange term of the B block."""

    _mode = "risp"
