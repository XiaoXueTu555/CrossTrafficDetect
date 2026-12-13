"""Train one scale. Run from this script to resolve paths and record all overrides."""
import argparse
import datetime
import json
import os
import shutil
import sys
import time

from common import ROOT,data_config,write_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scale',choices=['n','x'],required=True)
    parser.add_argument('--batch',type=int,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',type=str)
    args=parser.parse_args()
    import torch
    import yaml
    from ultralytics import YOLO,settings
    settings.update({'sync':False,'tensorboard':False,'wandb':False,'mlflow':False,'comet':False,'clearml':False,'neptune':False,'dvc':False,'hub':False})
    torch.set_num_threads(4)
    conf=yaml.safe_load((ROOT/'configs/train_common.yaml').read_text(encoding='utf-8'))
    name=f'yolo26{args.scale}'+('_smoke' if args.smoke else '_finetuned')
    conf.update(data=data_config(),batch=args.batch,project=str(ROOT/('runs/smoke' if args.smoke else 'runs/train')),name=name,exist_ok=False)
    if args.smoke:
        conf.update(epochs=1,patience=0,plots=False,save_period=-1,workers=0,cache=False)
    status_path=ROOT/'runs/status'/f'{name}.json'
    state={'name':name,'command':[sys.executable,*sys.argv],'started_at':datetime.datetime.now().astimezone().isoformat(),
           'requested_config':conf,'status':'starting'}
    write_json(status_path,state)
    # check_amp loads yolo26n.pt from cwd, so use the verified pretrained directory.
    os.chdir(ROOT/'pretrained')
    model=YOLO(args.resume or str(ROOT/f'pretrained/yolo26{args.scale}.pt'))
    start=time.perf_counter()

    def progress(trainer):
        state.update(status='training',epoch=min(trainer.epoch+1,trainer.epochs),epochs=trainer.epochs,
                     elapsed_seconds=time.perf_counter()-start,
                     metrics={k:float(v) for k,v in (trainer.metrics or {}).items()},
                     actual_batch=trainer.batch_size,
                     peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
        write_json(status_path,state)
    model.add_callback('on_fit_epoch_end',progress)
    try:
        if args.resume:
            model.train(resume=True,device=0)
        else:
            model.train(**conf)
        state.update(status='complete',elapsed_seconds=time.perf_counter()-start,save_dir=str(model.trainer.save_dir),
                     final_metrics=model.metrics.results_dict if model.metrics else None)
        # Ultralytics strips optimizer from last/best at finalization; epoch*.pt retains resumable states.
        write_json(status_path,state)
        print('EXPERIMENT_COMPLETE '+json.dumps(state,default=str),flush=True)
    except BaseException as exc:
        state.update(status='failed',error=repr(exc),elapsed_seconds=time.perf_counter()-start)
        write_json(status_path,state)
        raise


if __name__=='__main__':
    main()
