"""Check class merging, saved metric-space replay, model lineage and artifacts."""
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from common import ROOT, write_json
from evaluate import MODELS, validator_type

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import DetMetrics


def read(path):
    return json.loads((ROOT/path).read_text(encoding='utf-8'))


def main():
    # Exercise the actual postprocessor on COCO classes. Pedestrians and motorcycles
    # must not become vehicle predictions when single_cls=True.
    cls=validator_type([2,5,7])
    v=object.__new__(cls)
    v.args=SimpleNamespace(conf=.001,iou=.7,task='detect',single_cls=True,agnostic_nms=False,max_det=300)
    v.nc=1; v.end2end=True
    raw=torch.tensor([[[0,0,10,10,.9,0],[20,0,30,10,.8,2],[40,0,50,10,.7,5],
                       [60,0,70,10,.6,7],[80,0,90,10,.5,3]]])
    output=v.postprocess(raw)[0]
    assert len(output['cls'])==3 and (output['cls']==0).all()
    assert torch.allclose(output['conf'],torch.tensor([.8,.7,.6]))
    manifest=read('datasets/split_manifest.json')
    test_records={r['filename']:r for r in manifest if r['split']=='test'}
    verifier=object.__new__(DetectionValidator)
    verifier.iouv=torch.linspace(.5,.95,10); verifier.niou=10
    replay=[]
    for name,(relative,ids) in MODELS.items():
        result=read(f'reports/evaluation/{name}_result.json')
        assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==result['weights_sha256']
        predictions=read(f'reports/evaluation/{name}_predictions.json')
        assert {p['filename'] for p in predictions}==set(test_records)
        assert len(predictions)==44 and sum(p['ground_truth_boxes'] for p in predictions)==1895
        metrics=DetMetrics(names={0:'vehicle'})
        fixed_tp=fixed_fp=fixed_fn=0
        for rec in predictions:
            info=test_records[rec['filename']]
            label=ROOT/'datasets/vehicle_temporal/labels/test'/(Path(rec['filename']).stem+'.txt')
            truth=np.array([list(map(float,line.split()))[1:] for line in label.read_text().splitlines() if line.strip()],dtype=np.float32)
            # Native-coordinate replay is a diagnostic: validator letterbox rounding
            # and clipping at image edges can change matches near IoU thresholds.
            xyxy=np.concatenate((truth[:,:2]-truth[:,2:]/2,truth[:,:2]+truth[:,2:]/2),1)
            xyxy*=np.array([info['width'],info['height'],info['width'],info['height']])
            pred=np.array(rec['predictions_xyxy_conf'],dtype=np.float32).reshape(-1,5)
            batch={'bboxes':torch.from_numpy(xyxy),'cls':torch.zeros(len(truth))}
            out={'bboxes':torch.from_numpy(pred[:,:4]),'cls':torch.zeros(len(pred))}
            native_tp=verifier._process_batch(out,batch)['tp']
            space=rec['metric_space']
            batch={'bboxes':torch.tensor(space['ground_truth_xyxy']),'cls':torch.zeros(len(truth))}
            out={'bboxes':torch.tensor(space['predictions_xyxy']).reshape(-1,4),'cls':torch.zeros(len(pred))}
            tp=verifier._process_batch(out,batch)['tp']
            assert np.array_equal(tp,np.array(space['tp_iou050_to095'],dtype=bool))
            metrics.update_stats({'tp':tp,'conf':pred[:,4],'pred_cls':np.zeros(len(pred)),
                                  'target_cls':np.zeros(len(truth)),'target_img':np.array([0]),
                                  'im_name':rec['filename']})
            selected=pred[pred[:,4]>=.25]
            metric_selected=out['bboxes'][pred[:,4]>=.25]
            matched=verifier._process_batch({'bboxes':metric_selected,'cls':torch.zeros(len(selected))},batch)['tp']
            hits=int(matched[:,0].sum())
            assert (hits,len(selected)-hits,len(truth)-hits)==(rec['tp_at_conf025_iou050'],rec['fp_at_conf025_iou050'],rec['fn_at_conf025_iou050']),rec['filename']
            fixed_tp+=hits; fixed_fp+=len(selected)-hits; fixed_fn+=len(truth)-hits
        metrics.process()
        assert abs(metrics.box.map50-result['map50'])<1e-5,(name,metrics.box.map50,result['map50'])
        assert abs(metrics.box.map-result['map50_95'])<1e-5,(name,metrics.box.map,result['map50_95'])
        assert [fixed_tp,fixed_fp,fixed_fn]==[result['fixed_conf025_iou050'][key] for key in ('tp','fp','fn')]
        for precision in ('fp32','fp16'):
            row=result['speed'][precision]
            assert row['fused_parameters']>0
            assert abs(row['api']['fps']*row['api']['mean_ms']-1000)<1e-5
        replay.append({'model':name,'replayed_map50':float(metrics.box.map50),'replayed_map50_95':float(metrics.box.map),'fixed_counts_match':True})
    for row in read('pretrained/manifest.json'):
        assert hashlib.sha256((ROOT/'pretrained'/row['file']).read_bytes()).hexdigest()==row['sha256']
    training=[]
    for scale in ('n','x'):
        path=ROOT/f'runs/train/yolo26{scale}_finetuned'
        model=YOLO(str(path/'weights/best.pt'))
        # Ultralytics single_cls=True stores its generic display name 'item'.
        assert set(model.names)=={0} and model.names[0] in ('item','vehicle') and model.task=='detect'
        with (path/'results.csv').open(encoding='utf-8') as f:
            history=list(csv.DictReader(f))
        checkpoints=list((path/'weights').glob('epoch*.pt'))
        assert checkpoints
        checkpoint=torch.load(checkpoints[-1],map_location='cpu',weights_only=False)
        assert checkpoint.get('optimizer') is not None
        assert checkpoint['train_args']['seed']==42
        training.append({'scale':scale,'history_epochs':len(history),'classes':model.names,'periodic_checkpoint_optimizer_present':True})
    write_json(ROOT/'reports/verification.json',{'status':'passed','class_filter_and_mapping':'passed',
               'metric_space_replay':replay,'training_artifacts':training,
               'official_weight_hashes':'passed','test_split':'44 unique images / 1895 labels'})
    print('RESULT VERIFICATION PASSED')


if __name__=='__main__':
    main()
