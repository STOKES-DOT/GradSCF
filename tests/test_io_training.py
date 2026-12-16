"""Training records reuse the evaluated states and preserve the Adam trajectory."""
import io as streams
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import dft
from gradscf.model.neural_xc import training
from test_external_neural_xc import functional, molecule


def trainer():
    return training.Trainer(functional(), params={'scale': jnp.array(.3)})


def test_record_and_standalone_logging(tmp_path):
    from gradscf import io

    data = training.Sample(molecule(), energy=-2.1)
    stream = streams.StringIO()
    model = trainer()
    model.verbose, model.output = 4, stream
    model.run(data, steps=1)
    assert 'Step 1' in stream.getvalue() and 'grad_norm=' in stream.getvalue()
    with io.record(tmp_path, save='none', verbose=0):
        model.run(data, steps=2)
    events = [json.loads(line) for line in (tmp_path / 'events.jsonl').read_text().splitlines()]
    rows = [event for event in events if event['event'] == 'training']
    assert [row['step'] for row in rows] == [2, 3]
    assert rows[-1]['loss'] == model.history['loss'][-1]


def test_train_callback_and_history_share_evaluations(monkeypatch):
    model = trainer()
    data = training.Sample(molecule(), energy=-2.1)
    records = []
    model.callback = records.append
    model.log_interval = 2
    train, evaluate = model._functions(model._configuration(), (data,))
    calls = []

    def count(fn):
        def wrapper(*args):
            calls.append(fn)
            return fn(*args)
        return wrapper

    monkeypatch.setattr(model, '_functions', lambda *_: (count(train), count(evaluate)))
    model.run(data, steps=3).run(data, steps=2)
    assert calls == [train, train, train, evaluate, train, train, evaluate]
    assert [r['step'] for r in records] == [0, 2, 3, 4, 5]
    assert records[0]['grad_norm'] is None
    for row in records[1:]:
        k = row['step']
        assert row['gradient_step'] == k - 1
        assert row['loss'] == model.history['loss'][k]
        assert row['gradient_loss'] == model.history['loss'][k - 1]
        assert row['energy'] == model.history['energy'][k][0]
        assert row['grad_norm'] > 0 and row['param_update_norm'] > 0
        assert row['nonfinite_grad_fraction'] == 0
        assert row['optimizer_step'] == k and row['update_accepted'] is True


def test_trainer_checkpoint_continues_adam(tmp_path):
    data = training.Sample(molecule(), energy=-2.1)
    baseline = trainer()
    split = trainer()
    for model in (baseline, split):
        model.learning_rate = .002
        model.loss = {'energy': {'mse': 1., 'mae': 1.}}
    baseline.run(data, steps=5)
    split.checkpoint_dir = tmp_path
    split.checkpoint_interval = 2
    split.run(data, steps=3)
    resumed = training.Trainer(functional()).load_checkpoint(tmp_path / 'last.msgpack')
    assert resumed.steps == 3 and resumed.history == split.history
    assert resumed.learning_rate == .002 and resumed.loss == split.loss
    resumed.run(data, steps=2)
    assert resumed.history['step'] == list(range(6))
    np.testing.assert_allclose(resumed.history['loss'], baseline.history['loss'], atol=1e-14, rtol=0)
    for a, b in zip(jax.tree.leaves(resumed._state), jax.tree.leaves(baseline._state), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-14, rtol=0)


def test_recover_at_interval_after_callback_interrupts_run(tmp_path):
    data = training.Sample(molecule(), energy=-2.1)
    model = trainer()
    model.checkpoint_dir = tmp_path
    model.checkpoint_interval = 2

    def interrupt(row):
        if row['step'] == 2:
            raise InterruptedError

    model.callback = interrupt
    with pytest.raises(InterruptedError):
        model.run(data, steps=4)
    resumed = trainer().load_checkpoint(tmp_path / 'last.msgpack')
    assert resumed.steps == 2
    resumed.run(data, steps=2)
    expected = trainer().run(data, steps=4)
    np.testing.assert_allclose(resumed.history['loss'], expected.history['loss'], atol=1e-14, rtol=0)


def test_checkpoint_and_rejection_at_interval(tmp_path):
    f = dft.Functional(lambda s: s.rho, lambda p, x: jnp.sqrt(p['x']) * x.sum())
    model = training.Trainer(f, params={'x': jnp.array(-1.)})
    data = training.Sample(molecule(), energy=-2.)
    events = []
    model.callback = events.append
    model.log_interval = 10
    model.run(data, steps=2)
    assert [e['step'] for e in events] == [0, 1, 2]
    assert events[-1]['optimizer_step'] == 0 and not events[-1]['update_accepted']
    assert events[-1]['nonfinite_grad_fraction'] > 0
    path = tmp_path / 'failed.msgpack'
    model.save_checkpoint(path)
    retry = training.Trainer(f).load_checkpoint(path)
    assert retry.steps == 2 and int(retry._state.step) == 0
    assert retry.history['update_accepted'] == [None, False, False]
    with pytest.raises(ValueError, match='incompatible'):
        training.Trainer(f, params={'x': jnp.ones(2)}).load_checkpoint(path)


def test_logging_subclass_and_default_quiet(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)

    class LoggingTrainer(training.Trainer):
        def _record(self, metrics):
            super()._record(metrics)
            self.observed.append(self.history['loss'][-1])

    model = LoggingTrainer(functional(), params={'scale': jnp.asarray(.3)})
    model.observed = []
    data = training.Sample(molecule(), energy=-2.1)
    model.run(data, steps=2)
    assert model.observed == model.history['loss']
    assert not capsys.readouterr().out
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('option', ['log_interval', 'checkpoint_interval'])
def test_trainer_rejects_invalid_interval(option):
    model = trainer()
    setattr(model, option, 0)
    with pytest.raises(ValueError, match=option):
        model.run(training.Sample(molecule(), energy=-2.), steps=0)


def test_implicit_training_reports_adjoints_for_the_correct_update(tmp_path):
    from gradscf import io

    data = training.Sample(molecule(), energy=-2.1)
    baseline, logged = trainer(), trainer()
    for model in (baseline, logged):
        model.mode = "implicit"
        model.scf = dict(max_cycle=80, damping=.2, conv_tol_energy=1e-11,
                         conv_tol_density=1e-9, eigenvalue_jitter=0.)
    baseline.run(data, steps=3)
    with io.record(tmp_path, save="summary", ad_verbose=5, verbose=0) as job:
        logged.run(data, steps=3)
    solves = [r for r in job.records if r.fields.get("phase") == "adjoint"]
    assert [r.gradient_step for r in solves] == [0, 1, 2]
    assert [r.attempted_step for r in solves] == [1, 2, 3]
    assert all(r.adjoint_converged for r in solves)
    np.testing.assert_allclose(logged.history["loss"], baseline.history["loss"], atol=1e-12)
    np.testing.assert_allclose(logged.params["scale"], baseline.params["scale"], atol=1e-12)
    assert io.load(tmp_path/"results.h5").method == "Trainer"
