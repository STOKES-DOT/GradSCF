"""Fit a semilocal correction to the fixed PBE/PW92 potential on XC100.

The worker uses the archived target density for Wu–Yang scoring. During SCF
deployment the correction uses the density and derivatives of the current
iteration. All 100 samples in this example participate in fitting and feedback.
"""
from importlib.resources import files
from pathlib import Path

from gradscf.model.autoxc.workflows.xc100.distributed import design_campaign


HOST = 'jy_gpu_2'
# Directory of the allocated XC100 worker prepared in candidate_mode='open'.
REMOTE = '/home/user_yuanjiao/private/homefile/gradscf-iks-open-semilocal'
OUTPUT = Path('artifacts/iks-open-semilocal')


if __name__ == '__main__':
    prompts = files('gradscf.model.autoxc.workflows.xc100').joinpath('prompts')
    brief = prompts.joinpath('design.md').read_text() + (
        "\nActive XC100 mode: `open`. Submit the correction to PBE/PW92. "
        "The worker adds PBE/PW92 once.\n"
    )
    result = design_campaign(
        HOST, REMOTE, output=OUTPUT, rounds=100, candidate_mode='open',
        system_prompt=prompts.joinpath('system.md').read_text(), brief=brief,
        replay=False,
    )
    print('Completed rounds:', len(result['records']))
    print('Retained Wu–Yang training reward:', result['incumbent']['reward'])
