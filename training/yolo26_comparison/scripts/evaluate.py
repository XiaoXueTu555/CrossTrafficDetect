"""Four-model held-out evaluation and synchronized batch-one PyTorch benchmarks."""
import argparse
import csv
import gc
import hashlib
import json
import time
from pathlib import Path

from common import ROOT, data_config, write_json

import cv2
import numpy as np
import torch
from ultralytics import YOLO, settings
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import ops
from ultralytics.utils.metrics import ConfusionMatrix

MODELS = {
    'official_n': ('pretrained/yolo26n.pt', [2, 5, 7]),
    'finetuned_n': ('runs/train/yolo26n_finetuned/weights/best.pt', [0]),
    'official_x': ('pretrained/yolo26x.pt', [2, 5, 7]),
    'finetuned_x': ('runs/train/yolo26x_finetuned/weights/best.pt', [0]),
}
OUT = ROOT / 'reports/evaluation'


def validator_type(class_ids):
    class VehicleValidator(DetectionValidator):
        def init_metrics(self, model):
            type(self).latest = self
            super().init_metrics(model)
            self.names = {0: 'vehicle'}
            self.nc = 1
            self.metrics.names = self.names
            self.confusion_matrix = ConfusionMatrix(names=self.names)
            self.image_records = []
            self.fixed_tp = self.fixed_fp = self.fixed_fn = 0

        def postprocess(self, preds):
            outputs = super().postprocess(preds)
            for pred in outputs:
                keep = torch.isin(pred['cls'], torch.tensor(class_ids, device=pred['cls'].device))
                for key in pred:
                    pred[key] = pred[key][keep]
                pred['cls'] = torch.zeros_like(pred['cls'])
            return outputs

        def update_metrics(self, preds, batch):
            for index, pred in enumerate(preds):
                prepared = self._prepare_batch(index, batch)
                keep = pred['conf'] >= 0.25
                fixed = {key: value[keep] for key, value in pred.items()}
                matched = self._process_batch(fixed, prepared)['tp']
                tp = int(matched[:, 0].sum())
                fp = int(keep.sum()) - tp
                fn = len(prepared['cls']) - tp
                self.fixed_tp += tp
                self.fixed_fp += fp
                self.fixed_fn += fn
                native = ops.scale_boxes(prepared['imgsz'], pred['bboxes'].clone(),
                                         prepared['ori_shape'], ratio_pad=prepared['ratio_pad'])
                self.image_records.append({
                    'filename': Path(prepared['im_file']).name,
                    'ground_truth_boxes': len(prepared['cls']),
                    'tp_at_conf025_iou050': tp, 'fp_at_conf025_iou050': fp, 'fn_at_conf025_iou050': fn,
                    'metric_space': {'input_hw': list(prepared['imgsz']),
                                     'ground_truth_xyxy': prepared['bboxes'].cpu().tolist(),
                                     'predictions_xyxy': pred['bboxes'].cpu().tolist(),
                                     'ratio_pad': prepared['ratio_pad'],
                                     'tp_iou050_to095': self._process_batch(pred, prepared)['tp'].tolist()},
                    'predictions_xyxy_conf': torch.cat((native, pred['conf'][:, None]), 1).cpu().tolist(),
                })
            return super().update_metrics(preds, batch)

    return VehicleValidator


def accuracy(name, path, class_ids):
    model = YOLO(str(path))
    validator_class = validator_type(class_ids)
    metrics = model.val(validator=validator_class, data=data_config(),
                        split='test', imgsz=640, batch=1, rect=False, device=0,
                        half=False, single_cls=True, conf=0.001, iou=0.7,
                        max_det=300, workers=0, plots=True, verbose=False,
                        project=str(ROOT/'runs/eval'), name=name, exist_ok=True)
    validator = validator_class.latest
    tp, fp, fn = validator.fixed_tp, validator.fixed_fp, validator.fixed_fn
    result = {'model': name, 'weights': str(path.relative_to(ROOT)),
              'weights_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
              'model_size_bytes': path.stat().st_size,
              'precision_best_f1': float(metrics.box.mp), 'recall_best_f1': float(metrics.box.mr),
              'map50': float(metrics.box.map50), 'map50_95': float(metrics.box.map),
              'fixed_conf025_iou050': {'tp': tp, 'fp': fp, 'fn': fn,
                                     'precision': tp / max(tp+fp, 1), 'recall': tp / max(tp+fn, 1)},
              'ultralytics_speed_ms': metrics.speed,
              'prediction_class_ids_before_mapping': class_ids,
              'evaluation_precision': 'FP32', 'batch': 1, 'imgsz': 640,
              'test_images': len(validator.image_records),
              'test_boxes': sum(r['ground_truth_boxes'] for r in validator.image_records)}
    write_json(OUT/f'{name}_predictions.json', validator.image_records)
    write_json(OUT/f'{name}_accuracy.json', result)
    del validator, model, metrics
    gc.collect()
    torch.cuda.empty_cache()
    return result


def distribution(values):
    return {'mean_ms': float(np.mean(values)), 'median_ms': float(np.median(values)),
            'p95_ms': float(np.percentile(values, 95)), 'fps': 1000/float(np.mean(values))}


def speed(name, path, class_ids, half):
    model = YOLO(str(path))
    paths = sorted((ROOT/'datasets/vehicle_temporal/images/test').glob('*.jpg'))
    images = [cv2.imread(str(p)) for p in paths]
    assert all(im is not None for im in images)
    options = dict(imgsz=640, rect=False, device=0, half=half, conf=0.25,
                   iou=0.7, max_det=300, classes=class_ids, verbose=False)
    for i in range(20):
        model.predict(images[i % len(images)], **options)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    api_samples = []
    for repeat in range(3):
        for i, im in enumerate(images):
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = model.predict(im, **options)[0]
            _ = result.boxes.data.cpu()
            torch.cuda.synchronize()
            api_samples.append({'repeat': repeat, 'image': paths[i].name,
                                'ms': (time.perf_counter()-start)*1000})
    tensor = torch.zeros((1, 3, 640, 640), device='cuda', dtype=torch.float16 if half else torch.float32)
    forward_ms = []
    with torch.inference_mode():
        for _ in range(20):
            model.predictor.model(tensor)
        torch.cuda.synchronize()
        for _ in range(150):
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            model.predictor.model(tensor)
            end.record()
            end.synchronize()
            forward_ms.append(begin.elapsed_time(end))
    result = {'precision': 'FP16' if half else 'FP32', 'batch': 1, 'input_tensor_shape': [1, 3, 640, 640],
              'warmup_calls': 20, 'api_samples': len(api_samples), 'forward_samples': len(forward_ms),
              'api': distribution([r['ms'] for r in api_samples]), 'forward_cuda': distribution(forward_ms),
              'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
              'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(),
              'fused_parameters': sum(p.numel() for p in model.model.parameters()),
              'api_scope': 'Preloaded CPU BGR image -> preprocess/H2D -> PyTorch forward -> postprocess -> CPU boxes; CUDA synchronized. Excludes disk decode.',
              'forward_scope': 'Fused end-to-end YOLO26 tensor forward on CUDA, including model built-in top-k. Excludes H2D/preprocess/CPU boxes.'}
    label = result['precision'].lower()
    write_json(OUT/f'{name}_speed_{label}_samples.json', {'api': api_samples, 'forward_cuda_ms': forward_ms})
    write_json(OUT/f'{name}_speed_{label}.json', result)
    del model, tensor, images
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--only', nargs='+', choices=list(MODELS))
    p.add_argument('--speed-only', action='store_true')
    a = p.parse_args()
    settings.update({'sync': False, 'tensorboard': False, 'wandb': False, 'mlflow': False})
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for name, (relative, ids) in MODELS.items():
        if a.only and name not in a.only:
            continue
        print(f'EVALUATING {name}', flush=True)
        path = ROOT/relative
        if a.speed_only:
            result = json.loads((OUT/f'{name}_result.json').read_text(encoding='utf-8'))
        else:
            result = accuracy(name, path, ids)
        result['speed'] = {precision: speed(name, path, ids, half)
                           for precision, half in [('fp32', False), ('fp16', True)]}
        results.append(result)
        write_json(OUT/f'{name}_result.json', result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    combined = [json.loads((OUT/f'{name}_result.json').read_text(encoding='utf-8'))
                for name in MODELS if (OUT/f'{name}_result.json').exists()]
    write_json(OUT/'comparison.json', combined)
    with (OUT/'comparison.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['model', 'map50', 'map50_95', 'precision_best_f1', 'recall_best_f1',
                                              'fp32_api_ms', 'fp32_api_fps', 'fp16_api_ms', 'fp16_api_fps', 'model_size_bytes'])
        writer.writeheader()
        for r in combined:
            writer.writerow({**{k:r[k] for k in ['model','map50','map50_95','precision_best_f1','recall_best_f1','model_size_bytes']},
                             **{f'{precision}_api_{key}':r['speed'][precision]['api'][field]
                                for precision in ['fp32','fp16'] for key,field in [('ms','mean_ms'),('fps','fps')]}})


if __name__ == '__main__':
    main()
