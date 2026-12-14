"""Named integral requests bound to one orbital frame and AO representation."""
from collections.abc import Mapping

import jax
import jax.numpy as jnp

from gradscf._memory import (DEFAULT_MAX_MEMORY_MB, array_storage_bytes,
                             validate_memory_mb, validate_reserved_bytes)
from ..integrals.molecular.host_ri import HostRIFactors
from .blocks import transform_eri_blocks
from .df import _df_requests


def _snapshot(x):
    return x if isinstance(x, (jax.Array, jax.core.Tracer)) else jnp.array(x, copy=True)


class MOIntegralProvider:
    """Share requested MO blocks within a single, fixed orbital frame.

    Space labels are one character each. A four-letter request gives a
    chemists' ERI. A Q prefix followed by two labels gives a DF panel.
    Use request_many inside JAX transformations to share intermediates.
    Only concrete results live in the instance cache. Construct a new
    provider when changing orbitals, basis parameters or AO integrals.
    """

    def __init__(self, spaces, *, eri=None, eri_pair_matrix=None, df_factors=None,
                 direct_basis=None, max_memory=DEFAULT_MAX_MEMORY_MB, reserved_bytes=0):
        if not isinstance(spaces, Mapping) or not spaces or any(
                not isinstance(label, str) or len(label) != 1 for label in spaces):
            raise ValueError("Supply nonempty MO spaces with one-character labels")
        self._labels = {key: i for i, key in enumerate(spaces)}
        self._cs = tuple(_snapshot(c) for c in spaces.values())
        if any(c.ndim != 2 or c.shape[0] != self._cs[0].shape[0] for c in self._cs):
            raise ValueError("Coefficient matrices must share the AO dimension")
        if any(jnp.iscomplexobj(c) for c in self._cs):
            raise NotImplementedError("MO block transformation requires real coefficients")
        sources = dict(eri=eri, eri_pair_matrix=eri_pair_matrix,
                       df_factors=df_factors, direct_basis=direct_basis)
        if sum(x is not None for x in sources.values()) != 1:
            raise ValueError("Supply exactly one of eri, eri_pair_matrix, df_factors, direct_basis")
        if isinstance(df_factors, HostRIFactors):
            self._source = {"df_factors": df_factors}
        elif direct_basis is None:
            self._source = {k: _snapshot(v) for k, v in sources.items() if v is not None}
        else:
            # Preserve the immutable native preparation. Only a mutable
            # host projection needs to be detached from the caller.
            from dataclasses import replace
            from ..integrals.backends.native.jk import ProjectedNativeDirectBasis
            if isinstance(direct_basis, ProjectedNativeDirectBasis):
                direct_basis = replace(direct_basis, transform=_snapshot(direct_basis.transform))
            self._source = {"direct_basis": direct_basis}
        self._maximum = validate_memory_mb(max_memory)
        self._reserved = validate_reserved_bytes(reserved_bytes)
        self._cache = {}

    def _key(self, name):
        if isinstance(name, str) and len(name) == 3 and name.startswith("Q"):
            if "df_factors" not in self._source:
                raise ValueError("Three-index MO requests require df_factors")
            name = name[1:]
        elif not isinstance(name, str) or len(name) != 4:
            raise ValueError("Expected four MO labels or Q followed by two labels")
        try:
            return tuple(self._labels[k] for k in name)
        except KeyError as exc:
            raise ValueError(f"Unknown MO space {exc.args[0]!r}") from None

    def request(self, name):
        """Return one block, for example 'ovov' or 'Qov'."""
        return self.request_many(name)[0]

    def request_many(self, *names):
        """Preflight uncached outputs jointly and return them in request order."""
        keys = tuple(self._key(name) for name in names)
        pending = tuple(dict.fromkeys(k for k in keys if k not in self._cache))
        found = dict(self._cache)
        if pending:
            reserved = self._reserved + array_storage_bytes(*found.values())
            factors = self._source.get("df_factors")
            if isinstance(factors, HostRIFactors) and any(len(k) != 2 for k in pending):
                raise NotImplementedError("Host RI supports three-index MO panel requests only")
            if factors is not None and (factors.ndim == 2 or any(len(k) == 2 for k in pending)
                                        or any(k[:2] in found or k[2:] in found for k in pending)):
                values = _df_requests(factors, self._cs, pending, found, self._maximum, reserved)
            else:
                arrays = transform_eri_blocks(self._cs, pending, **self._source,
                    max_memory=self._maximum, reserved_bytes=reserved)
                values = dict(zip(pending, arrays))
            found.update(values)
            if not any(isinstance(v, jax.core.Tracer) for v in values.values()):
                self._cache.update(values)
        return tuple(found[k] for k in keys)

    def clear(self):
        """Release this provider's references to all retained results."""
        self._cache.clear()
