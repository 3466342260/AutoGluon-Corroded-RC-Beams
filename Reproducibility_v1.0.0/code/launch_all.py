"""Run the four independent baseline jobs with explicit, recorded search budgets."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--init-points', type=int, default=20)
    parser.add_argument('--n-iter', type=int, default=180)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    env = dict(os.environ, PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1')
    suffix = 'verification' if args.verify else 'final'
    logs = ROOT / 'logs'
    logs.mkdir(exist_ok=True)
    children = []
    for model in ('XGBoost', 'LightGBM', 'GBDT', 'RandomForest'):
        command = [sys.executable, '-B', '-u', str(ROOT / 'code' / ('run_' + model + '.py')),
                   '--init-points', str(args.init_points), '--n-iter', str(args.n_iter),
                   '--workers', str(args.workers)] + (['--verify'] if args.verify else [])
        log = (logs / (model + '_' + suffix + '.log')).open('ab', buffering=0)
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        children.append((model, process, log))
    (logs / ('processes_' + suffix + '.json')).write_text(json.dumps({
        'launcher_pid': os.getpid(), 'python': sys.executable, 'init_points': args.init_points,
        'n_iter': args.n_iter, 'verification_only': args.verify,
        'jobs': [{'model': m, 'pid': p.pid} for m, p, _ in children]}, indent=2), encoding='utf-8')
    print(json.dumps({'launched': [{'model': m, 'pid': p.pid} for m, p, _ in children],
                      'verification_only': args.verify}), flush=True)
    try:
        while any(p.poll() is None for _, p, _ in children):
            time.sleep(2)
        results = {m: p.returncode for m, p, _ in children}
        print(json.dumps({'exit_codes': results}), flush=True)
        return 0 if all(code == 0 for code in results.values()) else 1
    finally:
        for _, process, log in children:
            if process.poll() is None:
                process.terminate()
            log.close()


if __name__ == '__main__':
    raise SystemExit(main())
