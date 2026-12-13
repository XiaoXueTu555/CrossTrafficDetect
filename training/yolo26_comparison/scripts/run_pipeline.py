"""Run GPU jobs sequentially and preserve command-level logs and failures."""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time

from common import ROOT,write_json


def complete(name):
    if name.startswith('yolo26'):
        path=ROOT/'runs/status'/f'{name}.json'
        if not path.exists():
            return False
        status=json.loads(path.read_text(encoding='utf-8'))
        return status.get('status')=='complete' and (ROOT/('runs/smoke' if name.endswith('smoke') else 'runs/train')/name/'weights/best.pt').exists()
    required={'evaluation':['reports/evaluation/comparison.json'],
              'speed_recheck':['reports/evaluation/finetuned_x_speed_fp16_recheck1_samples.json'],
              'video_benchmark':['reports/video_benchmark/comparison.json'],
              'verification':['reports/verification.json'],
              'report':['reports/RESULTS.md','docs/REPRODUCE.md','reports/comparison.png'],
              'archive':['archives/package_manifest.json','archives/archive_verification.json']}
    if not all((ROOT/p).exists() for p in required[name]):
        return False
    if name in ('evaluation','video_benchmark'):
        return len(json.loads((ROOT/required[name][0]).read_text(encoding='utf-8')))==4
    if name in ('verification','archive'):
        path=ROOT/('reports/verification.json' if name=='verification' else 'archives/archive_verification.json')
        return json.loads(path.read_text(encoding='utf-8')).get('status')=='passed'
    return True


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    parsed=parser.parse_args()
    os.environ['PYTHONUTF8']='1'
    logs=ROOT/'runs/logs'
    logs.mkdir(parents=True,exist_ok=True)
    jobs=[('yolo26n_smoke',['train.py','--scale','n','--batch','16','--smoke']),
          ('yolo26n_finetuned',['train.py','--scale','n','--batch','16']),
          ('yolo26x_finetuned',['train.py','--scale','x','--batch','4']),
          ('evaluation',['evaluate.py']),('speed_recheck',['recheck_speed.py']),
          ('video_benchmark',['benchmark_video.py']),('verification',['verify_results.py']),
          ('report',['make_report.py']),('archive',['package_experiment.py'])]
    for _,entrypoint in jobs:
        assert (ROOT/'scripts'/entrypoint[0]).is_file(),f'Missing entrypoint: {entrypoint[0]}'
    state={'started_at':datetime.datetime.now().astimezone().isoformat(),'status':'running','resume':parsed.resume,'jobs':[]}
    status=ROOT/'runs/status/pipeline.json'
    history=ROOT/'runs/status/pipeline_initial_failure.json'
    if status.exists() and not history.exists():
        shutil.copy2(status,history)
    for name,args in jobs:
        cmd=[sys.executable,'-B','-u',str(ROOT/'scripts'/args[0]),*args[1:]]
        entry={'name':name,'command':cmd,'started_at':datetime.datetime.now().astimezone().isoformat(),'status':'running'}
        state['jobs'].append(entry)
        if parsed.resume and complete(name):
            entry.update(status='complete',execution='recovered_existing_artifacts')
            write_json(status,state)
            print(f'RESUMED {name}',flush=True)
            continue
        if name.startswith('yolo26') and complete(name):
            raise RuntimeError('Training exists: use --resume or a fresh experiment directory.')
        write_json(status,state)
        print(f'START {name}',flush=True)
        begin=time.perf_counter()
        with (logs/f'{name}_pipeline.log').open('w',encoding='utf-8') as log:
            result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        entry.update(returncode=result.returncode,elapsed_seconds=time.perf_counter()-begin,status='complete' if result.returncode==0 else 'failed')
        if result.returncode:
            state['status']='failed'
            write_json(status,state)
            raise RuntimeError(f'{name} failed; see {logs/name}.log')
        write_json(status,state)
        print(f'DONE {name} ({entry["elapsed_seconds"]:.1f}s)',flush=True)
    state.update(status='complete',finished_at=datetime.datetime.now().astimezone().isoformat())
    write_json(status,state)


if __name__=='__main__':
    main()
