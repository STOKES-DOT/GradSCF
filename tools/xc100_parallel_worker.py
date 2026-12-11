"""Slurm entry point. Set rank affinity before importing numerical modules."""
import argparse


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root')
    parser.add_argument('--cpu', action='store_true', help='Use only the CPUs assigned to the job step')
    args = parser.parse_args()

    from gradscf.model.autoxc.workflows.xc100.parallel import run_parallel

    run_parallel(args.root, gpu=not args.cpu)
