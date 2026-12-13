import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
# Keep writable Ultralytics state inside the experiment.
(ROOT/'environment/ultralytics_config').mkdir(parents=True,exist_ok=True)
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'environment/ultralytics_config'))
os.environ.setdefault('YOLO_OFFLINE','true')
os.environ.setdefault('WANDB_MODE','disabled')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')


def data_config():
    import yaml
    data=ROOT/'datasets/vehicle_temporal'
    conf=yaml.safe_load((data/'data.yaml').read_text(encoding='utf-8'))
    conf['path']=str(data.resolve())
    dest=ROOT/'configs/data.resolved.yaml'
    dest.write_text(yaml.safe_dump(conf,sort_keys=False),encoding='utf-8')
    return str(dest)


def write_json(path,data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    temp.replace(path)
