from __future__ import annotations

from copy import copy
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Mapping

import jax
import numpy as np
from flax import serialization


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with stream:
            stream.write(payload)
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def save_params_checkpoint(
    path: str | Path,
    params: Any,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path | None]:
    """Save model params as a Flax msgpack checkpoint.

    Returns the checkpoint path and optional metadata JSON path.
    """

    ckpt_path = Path(path)
    payload = serialization.msgpack_serialize(serialization.to_state_dict(params))
    _atomic_write(ckpt_path, payload)

    meta_path: Path | None = None
    if metadata is not None:
        meta_path = ckpt_path.with_suffix(ckpt_path.suffix + ".meta.json")
        _atomic_write(meta_path, json.dumps(dict(metadata), indent=2, sort_keys=True).encode())
    return ckpt_path, meta_path


def load_params_checkpoint(
    path: str | Path,
    *,
    template: Any | None = None,
) -> Any:
    """Load model params from a Flax msgpack checkpoint.

    If ``template`` is provided, the loaded state is projected onto the template
    tree structure via ``flax.serialization.from_state_dict``.
    """

    ckpt_path = Path(path)
    payload = ckpt_path.read_bytes()
    state = serialization.msgpack_restore(payload)
    if template is None:
        return state
    return serialization.from_state_dict(template, state)


_TRAINER_FORMAT = 'gradscf.neural_xc.Trainer/1'
_SETTINGS = ('mode', 'loss', 'learning_rate', 'seed', 'scf', 'adjoint')


def _functional_id(functional):
    cls = type(functional)
    return f"{cls.__module__}.{cls.__qualname__}:{getattr(functional, 'name', '')}"


def save_trainer_checkpoint(path, trainer):
    """Store data only. Callables and the compiled functions stay with the caller."""
    if (not trainer.history or trainer.params is not trainer._state.params
            or trainer.learning_rate != trainer._state_lr):
        raise ValueError('Run the trainer with its current parameters and learning rate before saving.')
    snapshot = dict(format=_TRAINER_FORMAT, functional=_functional_id(trainer.functional),
                    params_tree=str(jax.tree.structure(trainer.params)),
                    state=serialization.to_state_dict(trainer._state),
                    settings={k: getattr(trainer, k) for k in _SETTINGS},
                    steps=trainer.steps, history=trainer.history, metrics=trainer.metrics,
                    last_update=trainer._last_update)
    path = Path(path)
    _atomic_write(path, serialization.msgpack_serialize(snapshot))
    return path


def restore_trainer_checkpoint(path, trainer):
    """Rebuild Adam against the live functional and validate before replacing state."""
    saved = serialization.msgpack_restore(Path(path).read_bytes())
    if (not isinstance(saved, dict) or saved.get('format') != _TRAINER_FORMAT
            or saved.get('functional') != _functional_id(trainer.functional)):
        raise ValueError('Checkpoint format or functional is incompatible.')
    # Supplying a template preserves custom PyTrees and enforces the expected shapes.
    restored = copy(trainer)
    for key in _SETTINGS:
        setattr(restored, key, saved['settings'][key])
    restored._configuration()
    if restored.params is None:
        restored.params = saved['state']['params']
    if saved['params_tree'] != str(jax.tree.structure(restored.params)):
        raise ValueError('Checkpoint parameter structure is incompatible. Supply a matching params template.')
    restored._state = None
    restored._initialize(None)
    state = serialization.from_state_dict(restored._state, saved['state'])
    for expected, actual in zip(jax.tree.leaves(restored._state), jax.tree.leaves(state), strict=True):
        if (np.shape(actual) != np.shape(expected) or np.asarray(actual).dtype != jax.dtypes.result_type(expected)
                or not np.isfinite(actual).all()):
            raise ValueError('Checkpoint state is incompatible or non-finite.')
    steps, history = saved['steps'], saved['history']
    if (steps < 0 or any(len(column) != steps + 1 for column in history.values())
            or history['step'] != list(range(steps + 1))
            or history['optimizer_step'][-1] != int(state.step)
            or int(state.step) != sum(history['update_accepted'][1:])):
        raise ValueError('Checkpoint history and optimizer steps disagree.')
    trainer._state, trainer.metrics, trainer._last_update = jax.device_put(
        (state, saved['metrics'], saved['last_update']))
    trainer.params = trainer._state.params
    trainer.steps, trainer.history = steps, history
    for key in _SETTINGS:
        setattr(trainer, key, getattr(restored, key))
    trainer._state_lr = trainer.learning_rate
