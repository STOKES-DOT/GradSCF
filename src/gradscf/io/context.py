"""Host-side calculation records. A session owns streams, never a JAX executable."""
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter
import weakref

import jax
import numpy as np

from . import archive, logger, methods, scf
from ._hooks import _current, tracing
from .archive import Snapshot, write_snapshot
from .davidson import davidson
from .derivatives import DerivativeRecorder
from .properties import record_property


def _preview(stream, interval):
    """Live text only. Never capture a job or a file handle in the JIT cache."""
    target = None if stream is None else weakref.ref(stream)

    def emit(cycle, rms, gradient):
        output = sys.stdout if target is None else target()
        if output is not None and (int(cycle) == 1 or int(cycle) % interval == 0):
            print(f"SCF progress {int(cycle):4d}  RMS(dD)={float(rms):.4e}  |g|={float(gradient):.4e}",
                  file=output, flush=True)

    return emit


def _memory_stats(values):
    """Process and allocator high-water marks, not per-stage allocations."""
    stats = {}
    try:
        import resource
    except ImportError:
        pass
    else:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        stats["process_peak_rss_bytes"] = peak if sys.platform == "darwin" else peak * 1024
    devices = {d for leaf in jax.tree.leaves(values) if isinstance(leaf, jax.Array)
               for d in leaf.devices() if d.platform == "gpu"}
    for device in devices:
        data = device.memory_stats() or {}
        for key in ("bytes_in_use", "peak_bytes_in_use"):
            if key in data:
                stats[f"gpu_{device.id}_{key}"] = data[key]
    return stats


def _host(fields):
    return {k: v.item() if isinstance(v, np.ndarray) and not v.ndim else v
            for k, v in jax.device_get(fields).items() if v is not None}


def _result_id(obj):
    state = getattr(obj, "__dict__", {})
    return id(state.get("result", state.get("scf_result", obj)))


def _level(level):
    if level not in ("none", "summary", "restart", "full"):
        raise ValueError("Expected none, summary, restart or full")
    return level


def _family(obj):
    for entry in ("kernel", "run"):
        family = getattr(getattr(obj, entry, None), "io_family", None)
        if family:
            return family
    raise TypeError("Expected a completed GradSCF calculation")


def _completed(data):
    return all(np.all(data[k]) for k in ("valid", "converged") if k in data)


def _history(family, obj):
    if family == "scf":
        return scf.history(obj)
    if family not in ("cc", "mc", "gw"):
        return {}
    raw = getattr(obj, "iteration_history", None)
    if not raw:
        return {}
    data = {k: np.asarray(v) for k, v in jax.device_get(raw).items()}
    if any(v.ndim != 1 for v in data.values()) or len({v.size for v in data.values()}) != 1:
        raise ValueError("Iteration histories must contain equal-length scalar columns")
    return data


def _snapshot(obj, level):
    if tracing():
        raise RuntimeError("Save results outside JAX transformations")
    family = _family(obj)
    if family == "scf" and obj.scf_result is not None:
        from ..scf.diagnostics import _check_scf_energy
        if obj._cached_scf_key != obj._scf_signature() or obj._cached_orbital_key != obj._orbital_signature():
            raise RuntimeError("SCF inputs or orbitals changed; run SCF again")
        _check_scf_energy(obj, obj.scf_result.total_energy)
    elif family != "scf" and getattr(obj, "result", None) is None and family != "pbc_td":
        raise ValueError("Run the calculation before saving a result")
    elif family == "cc" and obj.converged:
        obj._ready()
    elif family == "mc":
        obj._check_source()
    method, fields, arrays, extra = methods.collect(family, obj, level)
    return Snapshot(f"{family}_0001", method, _host(fields), arrays | extra, _history(family, obj))


def save(path, obj, *, level="restart"):
    """Save a standalone snapshot without invoking the method again."""
    if _level(level) == "none":
        raise ValueError("Choose a storage level for an explicit save")
    snapshot = _snapshot(obj, level)
    if level != "summary" and not _completed(snapshot.fields):
        raise ValueError("Cannot checkpoint an unconverged or invalid state")
    return write_snapshot(path, snapshot)


def summary(obj):
    return _snapshot(obj, "summary").summary()


class Recording(DerivativeRecorder):
    """Isolated, append-only event stream and optional archive for one calculation."""
    davidson = davidson
    property = record_property

    def __init__(self, directory, *, verbose=4, ad_verbose=None, save="summary", checkpoint=None,
                 timings=True, memory=False, callback=None, output=None, log_interval=1,
                 log_mode="buffered", profile=None):
        self.directory = Path(directory) if directory is not None else None
        self.verbose = verbose
        self.ad_verbose = verbose if ad_verbose is None else ad_verbose
        self.save = _level(save)
        self.checkpoint = _level(checkpoint or "none")
        self.profile = ("basic" if timings else "off") if profile is None else profile
        if self.profile not in ("off", "basic", "detailed"):
            raise ValueError("profile must be off, basic or detailed")
        self.timings, self.memory = self.profile != "off", memory
        self.callback = callback
        self.output = output
        if not isinstance(log_interval, int) or log_interval < 1:
            raise ValueError("log_interval must be positive")
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable")
        self.log_interval = log_interval
        if log_mode not in ("live", "buffered"):
            raise ValueError("log_mode must be live or buffered")
        self.preview = None
        if log_mode == "live" and verbose >= 4:
            self.preview = _preview(output if hasattr(output, "write") else None, log_interval)
        self.records = []
        self._counts = {}
        self._parents = {}
        self._log = self._events = self._archive = None
        self._stack = None

    def __enter__(self):
        if tracing():
            raise RuntimeError("Enter io.record outside JAX transformations")
        if self._stack is not None:
            raise RuntimeError("Create a new recording for each run")
        with ExitStack() as stack:
            if self.directory is not None:
                root = self.directory
                root.mkdir(parents=True, exist_ok=True)
                # Reserve a fresh directory before opening any output for writing.
                with (root / "manifest.json").open("x", encoding="utf-8") as stream:
                    stream.write(logger.encode(dict(schema=1, energy_unit="Ha", length_unit="bohr",
                                                   jax_version=jax.__version__, x64=jax.config.x64_enabled,
                                                   save=self.save, timings=self.timings, profile=self.profile,
                                                   memory=self.memory,
                                                   checkpoint=self.checkpoint)) + "\n")
                self._log = stack.enter_context((root / "calculation.log").open("x", encoding="utf-8"))
                self._events = stack.enter_context((root / "events.jsonl").open("x", encoding="utf-8"))
                if self.save != "none":
                    self._archive = stack.enter_context(archive._open(root / "results.h5", "x"))
            self._token = _current.set(self)
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        _current.reset(self._token)
        self._stack.close()

    def _event(self, row, text, level, *, verbose=None):
        # Solver histories already arrive as a completed batch. Flush their
        # rows together with the result or error, leaving training events live.
        flush = row["event"] != "cycle"
        if self._events is not None:
            print(logger.encode(row), file=self._events, flush=flush)
        if self.callback is not None:
            self.callback(dict(row))
        if (self.verbose if verbose is None else verbose) < level:
            return
        if callable(text):
            text = text()
        if self._log is not None:
            print(text, file=self._log, flush=flush)
        if self.output is None:
            print(text, flush=True)
        elif hasattr(self.output, "write"):
            print(text, file=self.output, flush=True)
        else:
            with Path(self.output).open("a", encoding="utf-8") as stream:
                print(text, file=stream, flush=True)

    def failure(self, method, exc, *, obj=None):
        header = dict(method=method)
        if method == "gw" and obj is not None and getattr(obj, "iteration_history", None):
            # Preserve a nonconverging trajectory without promoting it to an
            # archive result or replacing a previously valid checkpoint.
            header.update(key=self._next_key(method), parent_id=self._parent(method, obj),
                          method=obj.method)
            self._cycles(method, header, _history(method, obj))
        self._event(dict(header, event="error", error=type(exc).__name__, message=str(exc)),
                    f"{method} failed with {type(exc).__name__} {exc}", 1)

    def training(self, fields, *, final):
        self._event(dict(event="training", method="Trainer", **fields),
                    lambda: logger.training_line(fields), 4)
        if final and self.directory is not None:
            self._record("training", "Trainer", fields, {})

    def _source_key(self, obj):
        known = self._parents.get(id(obj))
        if known is not None and known[0]() is obj and known[2] == _result_id(obj):
            return known[1]
        return None

    def _parent(self, family, obj):
        if family in ("cc_lambda", "cc_triples", "rogw", "xbse"):
            candidates = (obj,)
        else:
            state = getattr(obj, "__dict__", {})
            candidates = [state.get(k) for k in ("mf", "_scf", "source", "ground", "cc", "_cc")]
        for parent in candidates:
            key = self._source_key(parent)
            if key is not None:
                return key
        return None

    def capture(self, family, obj, output, start, stages=None):
        if family == "scf" and self.preview is not None:
            jax.effects_barrier()
        standalone = getattr(obj, "chkfile", None) if family not in ("rogw", "xbse") else None
        levels = ("none", "summary", "restart", "full")
        level = max(self.save, self.checkpoint, "restart" if standalone else "none", key=levels.index)
        method, fields, arrays, extra = methods.collect(family, obj, level, output)
        payload = {"none": {}, "summary": {}, "restart": arrays, "full": arrays | extra}
        history = _history(family, obj)
        if self.timings:
            jax.block_until_ready((fields, output))
            end = perf_counter()
            fields["wall_seconds"] = end - start
            if stages:
                fields["timing_kind"] = "synchronized_host_stages"
                stages[family + "_solve"] = end
                previous = start
                for label, timestamp in stages.items():
                    fields[f"stage_{label}_seconds"] = timestamp - previous
                    previous = timestamp
        if self.memory:
            fields.update(_memory_stats((fields, output)))
        item = self._record(family, method, fields, payload[self.save], history, self._parent(family, obj))
        if family == "scf":
            obj._last_record = self.records[-1]
        if family not in ("cc_lambda", "cc_triples"):
            owner = output if family in ("rogw", "xbse") else obj
            try:
                self._parents[id(owner)] = (weakref.ref(owner), item.key, _result_id(owner))
            except TypeError:
                pass
        if _completed(item.fields):
            if standalone:
                write_snapshot(standalone, replace(item, arrays=arrays))
            if self.checkpoint != "none" and self.directory is not None:
                write_snapshot(self.directory / "checkpoints" / (item.key + ".chk"),
                               replace(item, arrays=payload[self.checkpoint]))

    def _next_key(self, family):
        self._counts[family] = index = self._counts.get(family, 0) + 1
        return f"{family}_{index:04d}"

    def _cycles(self, family, header, history):
        if self.verbose < 4 and self._events is None and self.callback is None:
            return
        count = len(next(iter(history.values())))
        for i in range(count):
            if i and (i + 1) % self.log_interval and i + 1 != count:
                continue
            row = {k: v[i] for k, v in history.items()}
            if not i and family == "scf":
                row["energy_change"] = None
            row.update(header, event="cycle", cycle=i + 1)
            self._event(row, lambda: logger.cycle_line(row) if family == "scf"
                        else logger.iteration_line(row, history), 4)

    def _record(self, family, method, fields, arrays, history=None, parent=None, *, adjoints=()):
        key = self._next_key(family)
        for solve in adjoints:
            self._record("adjoint", solve["solver"], solve, {}, parent=key)
        item = Snapshot(key, method, _host(fields), arrays, history or {}, parent)
        if self._archive is not None:
            archive._append(self._archive, item, primary=family not in ("property", "adjoint"))
            self._archive.flush()
        # Never keep large device arrays alive through the record index.
        self.records.append(replace(item, arrays={}))
        header = dict(key=key, method=method, parent_id=parent)
        if item.history:
            self._cycles(family, header, item.history)
        verbose = self.ad_verbose if family in ("derivative", "adjoint") else self.verbose
        self._event(dict(header, event="result", fields=item.fields),
                    lambda: f"[{key}] {item.summary()}", 3 if _completed(item.fields) else 2, verbose=verbose)
        return item
