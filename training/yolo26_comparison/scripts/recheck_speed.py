"""Preserve the initial timing run, then repeat timing after anomalous n results."""
import json
import shutil

from common import ROOT, write_json
from evaluate import MODELS, OUT, speed


def main():
    import cv2
    import torch
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    initial = OUT/'initial_timing_run'
    initial.mkdir(exist_ok=True)
    for path in list(OUT.glob('*speed*.json')) + list(OUT.glob('*_result.json')):
        dest = initial/path.name
        if not dest.exists():
            shutil.copy2(path, dest)
    for name, (relative, ids) in MODELS.items():
        result = json.loads((OUT/f'{name}_result.json').read_text(encoding='utf-8'))
        trials = {'fp32': [], 'fp16': []}
        for repeat in range(2):
            for precision, half in [('fp32', False), ('fp16', True)]:
                print(f'RECHECK {name} {precision} round {repeat}', flush=True)
                row = speed(name, ROOT/relative, ids, half)
                trials[precision].append(row)
                shutil.copy2(OUT/f'{name}_speed_{precision}_samples.json', OUT/f'{name}_speed_{precision}_recheck{repeat}_samples.json')
        for precision, rows in trials.items():
            aggregated = dict(rows[-1])
            aggregated['recheck_trials'] = rows
            aggregated['aggregation'] = 'Mean of two complete independent timing trials, each 132 API calls and 150 forward calls. Initial anomalous run retained in initial_timing_run/.'
            for category in ('api', 'forward_cuda'):
                aggregated[category] = {key: sum(row[category][key] for row in rows)/len(rows)
                                       for key in ('mean_ms', 'median_ms', 'p95_ms')}
                aggregated[category]['fps'] = 1000/aggregated[category]['mean_ms']
            result['speed'][precision] = aggregated
            write_json(OUT/f'{name}_speed_{precision}.json', aggregated)
        write_json(OUT/f'{name}_result.json', result)
    write_json(OUT/'comparison.json', [json.loads((OUT/f'{name}_result.json').read_text(encoding='utf-8')) for name in MODELS])


if __name__ == '__main__':
    main()
