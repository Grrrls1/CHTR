"""Finish the CPU comparison automatically after the independent GPU evaluation."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'models/runs/stroke_bridge/eval_20261204_original_transfer_val1000_v1'
deadline = time.monotonic() + 3 * 3600
status = OUTPUT / 'comparison_status.json'
status.write_text(json.dumps(dict(state='waiting_for_evaluation', slurm_job_id=4560)) + '\n')
while time.monotonic() < deadline:
    path = OUTPUT / 'status.json'
    if path.exists() and json.loads(path.read_text()).get('state') == 'complete':
        result = subprocess.run([sys.executable, str(ROOT / 'models/scripts/compare_original_transfer_val1000.py')],
                                cwd=ROOT, capture_output=True, text=True)
        (OUTPUT / 'comparison.log').write_text(result.stdout + '\n' + result.stderr)
        status.write_text(json.dumps(dict(state='complete' if result.returncode == 0 else 'failed',
                                          returncode=result.returncode)) + '\n')
        print(result.stdout, flush=True)
        if result.returncode:
            print(result.stderr, file=sys.stderr, flush=True)
        raise SystemExit(result.returncode)
    time.sleep(10)
status.write_text(json.dumps(dict(state='timed_out_waiting_for_evaluation')) + '\n')
raise SystemExit('Evaluation did not finish within three hours; original artifacts preserved')
