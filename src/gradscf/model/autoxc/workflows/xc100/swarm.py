"""Search pointwise exchange and correlation against an XC100 worker.

Use identical founders, numbers of agents, generations, and steps for ablations.
GA mode imports multi_agent_ga from Multi-Agent-Swarm's GA package.
Use --mutation uniform to compare against uniform sampling of legal actions.
The default founder is local-density exchange. Custom founder objects contain
a "genes" map keyed by the six slots and an optional "shared" parameter list.
Each gene uses the existing potential proposal schema.
Use the packaged swarm_campaign.json as campaign.json in the worker root.
The deployment must use the same GradSCF source on the controller and worker.
"""
import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from gradscf.model.autoxc import Candidate, CodexDesigner
from ...history import write_json
from ...swarm import Genome, SwarmConfig, run_swarm
from ...swarm.genome import SLOTS
from ...swarm.search import MUTATION_STRATEGIES
from .campaign import LDA_EXCHANGE_POTENTIAL
from .distributed import RemoteEvaluator



def _check_lanes(primary, other):
    """Compare the numerical problem independently of the Slurm CPU layout."""
    base, additional = primary.configuration, other.configuration
    if any(base.get(k) != additional.get(k) for k in base.keys() | additional.keys()
           if k not in ('fingerprint', 'worker')):
        raise ValueError('Numerical lanes differ in dataset or fitting settings')
    before, after = base['worker'], additional['worker']
    keys = ('policy', 'cases', 'core_source', 'workflow', 'reference_inputs', 'versions')
    if any(before.get(k) != after.get(k) for k in keys):
        raise ValueError('Numerical lanes differ in policy, reference, or source')
    for key in ('outer_normalization', 'xc_energy_normalization_hartree_per_electron'):
        left, right = before.get(key), after.get(key)
        if left is None and right is None:
            continue
        if left is None or right is None or not np.allclose(left, right, rtol=1e-7, atol=1e-10):
            raise ValueError(f'Numerical lanes differ in {key}')
    widths = [sum(map(len, row.get('execution', {}).get('cpu_masks', ())))
              for row in (before, after)]
    if not widths[0] or widths[0] != widths[1]:
        raise ValueError('Each numerical lane needs the same verified CPU allocation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='jy_gpu_2')
    parser.add_argument('--remote', required=True, help='Primary worker root')
    parser.add_argument('--worker', action='append', default=[], metavar='JOB_ID:/ABSOLUTE/ROOT',
                        help='Additional independent numerical lane on the same host')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--job-id', required=True)
    parser.add_argument('--agents', type=int, default=4)
    parser.add_argument('--generations', type=int, default=5)
    parser.add_argument('--steps', type=int, default=3, help='Trial slots per agent and generation')
    parser.add_argument('--concurrency', type=int, default=2, help='Concurrent complete agent segments')
    parser.add_argument('--model', default='gpt-5.6-luna')
    parser.add_argument('--codex-config-override', action='append', default=[])
    parser.add_argument('--ga', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--mutation', choices=MUTATION_STRATEGIES, default='thompson',
                        help='Contextual Thompson sampling (shared with GA) or uniform sampling')
    parser.add_argument('--founders', type=Path, help='A six-gene genome JSON or a list of genomes')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    targets = [(args.job_id, args.remote)]
    for entry in args.worker:
        job, _, root = entry.partition(':')
        targets.append((job, root))
    if (any(not job.isdigit() or not root.startswith('/') for job, root in targets)
            or len({job for job, _ in targets}) != len(targets)
            or len({str(Path(root)) for _, root in targets}) != len(targets)):
        parser.error('Each worker needs a distinct numeric job ID and absolute path')

    config = SwarmConfig(agents=args.agents, generations=args.generations, steps=args.steps,
                         ga=args.ga, mutation=args.mutation, concurrency=args.concurrency, seed=args.seed)
    if args.founders:
        values = json.loads(args.founders.read_text())
        founders = [Genome.from_dict(value) for value in (values if isinstance(values, list) else [values])]
    else:
        genes = {slot: Candidate('0') for slot in SLOTS}
        genes['x_local'] = Candidate(LDA_EXCHANGE_POTENTIAL)
        founders = [Genome(genes)]

    prompts = Path(__file__).with_name('prompts')
    system = (prompts / 'system.md').read_text() + (
        '\n\n## Swarm mutation turns\n'
        'The controller supplies a parent genome and selects a slot. '
        'A nonlocal slot uses tau, alpha, or an orbital term available in the active mode. '
        'Return only the selected gene as one potential JSON object. '
        'Build the selected gene from the supplied density fields and feature operators. '
        'The controller assembles and jointly refits the complete potential with any orbital terms.'
    )
    brief = (prompts / 'design.md').read_text()
    model, effort = args.model, 'high'

    def factory(slot, session_id):
        cwd = args.output / 'designers' / f'{slot:03d}'
        cwd.mkdir(parents=True, exist_ok=True)
        return CodexDesigner(cwd=cwd, model=model, effort=effort, system_prompt=system,
                             kind='potential', session_id=session_id, timeout=None,
                             config_overrides=args.codex_config_override)

    def receipts(job):
        directory = args.output/'numerical'
        return directory if job == args.job_id else directory/f'worker-{job}'

    guardians = [RemoteEvaluator(args.host, root, {}, receipt_directory=receipts(job))
                 for job, root in targets]
    try:
        evaluator, *lanes = [RemoteEvaluator.wait_ready(
            args.host, root, receipt_directory=receipts(job), timeout=None, job_id=job,
        ) for job, root in targets]
        for lane in lanes:
            _check_lanes(evaluator, lane)
        policy = evaluator.ready['policy']
        if policy.get('kind') != 'potential' or not policy.get('potential_is_complete'):
            raise ValueError('Swarm requires a complete local potential evaluator')
        if not policy.get('unbounded_waits') or evaluator.configuration.get('max_seconds') is not None:
            raise ValueError('Swarm requires unbounded_waits=true and max_seconds=null in the worker campaign.json')
        mode = policy.get('candidate_mode', 'standalone_potential')
        brief += f'\nActive XC100 mode: `{mode}`.\n'
        result = asyncio.run(run_swarm(
            factory, evaluator, founders, directory=args.output, config=config,
            registry=policy['features'], brief=brief,
            feature_operators=policy.get('feature_operators', ()),
            evaluation_lanes=lanes,
            protocol={'system_prompt_sha256': sha256(system.encode()).hexdigest(),
                      'model': model, 'effort': effort,
                      'codex_config_overrides': args.codex_config_override,
                      'numerical_lanes': [{'job_id': job, 'root': root}
                                          for job, root in targets]},
        ))
        print('Completed attempts', result['attempts'], 'best reward', result['best']['evaluation']['reward'])
    finally:
        for (job, _), guardian in zip(targets, guardians, strict=True):
            try:
                guardian.release()
            except Exception as exc:
                write_json(receipts(job)/'release_error.json', {'error': str(exc)})
                print(f'Worker {job} release request failed:', exc, flush=True)


if __name__ == '__main__':
    main()
