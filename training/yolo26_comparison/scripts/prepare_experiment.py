"""Copy the audited backup, freeze a temporal split, and verify official weights."""
import argparse
import collections
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE_NAME = 'project-2-at-2026-06-16-23-14-d9adb492_yolo_dataset'
OFFICIAL = {
    'yolo26n.pt': '9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef',
    'yolo26x.pt': '9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92',
}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source-root',type=Path,required=True)
    a=p.parse_args()
    inventory=json.loads((ROOT/'reports/audit/inventory.json').read_text(encoding='utf-8'))
    raw=ROOT/'datasets/raw/assembled_original'
    if raw.exists():
        raise FileExistsError(f'Refusing to overwrite prepared data: {raw}')
    shutil.copytree(a.source_root/SOURCE_NAME,raw,ignore=shutil.ignore_patterns('*.cache','__pycache__'))
    processed=ROOT/'datasets/vehicle_temporal'
    records=[]
    for rec in inventory:
        # These are extraction sequence numbers, not proven video frame timestamps.
        frame=rec['frame']
        split=('quarantine' if rec['boxes']==0 else
               'train' if frame<=400 else 'val' if 426<=frame<=600 else 'test' if frame>=823 else 'embargo')
        entry={**rec,'split':split}
        if split not in ('embargo','quarantine'):
            image_out=processed/'images'/split/rec['filename']
            label_out=processed/'labels'/split/(Path(rec['filename']).stem+'.txt')
            image_out.parent.mkdir(parents=True,exist_ok=True)
            label_out.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(raw/rec['source_image'],image_out)
            rows=[]
            for line in (raw/rec['source_label']).read_text(encoding='utf-8-sig').splitlines():
                if line.strip():
                    parts=line.split()
                    assert parts[0]=='2'
                    rows.append('0 '+' '.join(parts[1:]))
            label_out.write_text('\n'.join(rows)+ ('\n' if rows else ''),encoding='utf-8')
            entry['processed_label_sha256']=hashlib.sha256(label_out.read_bytes()).hexdigest()
        records.append(entry)
    for group in sorted(set(r['group'] for r in records)):
        export=a.source_root/group
        dest=ROOT/'datasets/raw/export_metadata'/group
        dest.mkdir(parents=True,exist_ok=True)
        for name in ('classes.txt','notes.json'):
            shutil.copy2(export/name,dest/name)
        shutil.copytree(export/'labels',dest/'labels')
    config={'path':'.','train':'images/train','val':'images/val','test':'images/test','names':{0:'vehicle'}}
    # Dataset path is resolved by our entry points to support moving the whole experiment.
    (processed/'data.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    write_json(ROOT/'datasets/split_manifest.json',records)
    summary={s:{'images':sum(r['split']==s for r in records),'boxes':sum(r['boxes'] for r in records if r['split']==s),
                'frame_range':([min(r['frame'] for r in records if r['split']==s),max(r['frame'] for r in records if r['split']==s)] if any(r['split']==s for r in records) else [])}
             for s in ('train','val','test','embargo','quarantine')}
    summary['policy']={'train':'sequence <=400','val':'426 <= sequence <=600','test':'sequence >=823',
                       'embargo':'401..425; excluded from fitting and evaluation',
                       'quarantine':'The two empty-label images visibly contain vehicles; exclude rather than treating them as negative samples.',
                       'class_mapping':'original ID 2 and export ID 0 -> vehicle ID 0; COCO baseline car/bus/truck IDs 2/5/7 -> vehicle ID 0',
                       'limitations':'Single camera. Sequence numbers imply temporal ordering, not independently verified video identity or timestamps.'}
    write_json(ROOT/'datasets/split_summary.json',summary)
    manifest=[]
    for name,expected in OFFICIAL.items():
        src=a.source_root/name
        sha=hashlib.sha256(src.read_bytes()).hexdigest()
        if sha!=expected:
            raise ValueError(f'Official SHA256 mismatch: {name}: {sha}')
        dest=ROOT/'pretrained'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,dest)
        manifest.append({'file':name,'sha256':sha,'bytes':src.stat().st_size,
                         'official_url':f'https://github.com/ultralytics/assets/releases/download/v8.4.0/{name}',
                         'verification':'Matched GitHub release asset digest from https://api.github.com/repos/ultralytics/assets/releases/tags/v8.4.0 on 2026-10-20'})
    write_json(ROOT/'pretrained/manifest.json',manifest)
    envdir=ROOT/'environment'
    envdir.mkdir(exist_ok=True)
    (envdir/'requirements-lock.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    conda=Path(sys.executable).parents[2]/'Scripts/conda.exe'
    for args,name in [(['list','--prefix',sys.prefix,'--explicit'],'conda-explicit-win64.txt'),(['env','export','--prefix',sys.prefix,'--no-builds'],'conda-environment-original.yml')]:
        (envdir/name).write_text(subprocess.check_output([str(conda),*args],text=True),encoding='utf-8')
    env={'python':sys.version,'python_executable':sys.executable,'platform':platform.platform(),
         'pytorch':torch.__version__,'cuda_runtime':torch.version.cuda,'ultralytics':importlib.metadata.version('ultralytics'),
         'gpu':torch.cuda.get_device_name(0),'gpu_memory_bytes':torch.cuda.get_device_properties(0).total_memory,
         'nvidia_smi':subprocess.check_output(['nvidia-smi'],text=True)}
    write_json(envdir/'environment.json',env)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
