"""Create an empty reproduction workspace without overwriting any saved result."""
from pathlib import Path
import argparse
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dest', type=Path, required=True)
    args = parser.parse_args()
    destination = args.dest.resolve()
    if destination.exists() and any(destination.iterdir()):
        raise RuntimeError('Destination must be new or empty; no existing files are overwritten.')
    destination.mkdir(parents=True, exist_ok=True)
    for name in ('code', 'inputs', 'notebooks', 'provenance', 'autogluon_reference'):
        source = ROOT / name
        if source.exists():
            shutil.copytree(source, destination / name, dirs_exist_ok=True)
    for name in ('requirements_baselines.txt', 'requirements_AutoGluon_reference.txt',
                 'experiment_plan_before_new_test_evaluation.json', 'README_中文.txt'):
        if (ROOT / name).exists():
            shutil.copyfile(ROOT / name, destination / name)
    for name in ('logs', 'reports', 'figures', 'provenance', 'autogluon_reference'):
        (destination / name).mkdir(exist_ok=True)
    print('Fresh baseline workspace: ' + str(destination))
    print('Run with the documented baseline interpreter:')
    print('python "' + str(destination / 'code' / 'launch_all.py') + '" --init-points 20 --n-iter 180')


if __name__ == '__main__':
    main()
