"""Offline decode/detect/BoT-SORT/count benchmark using a packaged real video clip."""
import argparse
import ast
import dataclasses
import gc
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

from common import ROOT, write_json

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils import ROOT as ULTRA_ROOT

from evaluate import MODELS, distribution


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(source_video):
    dest = ROOT/'datasets/video_benchmark'
    dest.mkdir(parents=True, exist_ok=True)
    clip = dest/'traffic_clip.mp4'
    if clip.exists():
        return
    project = ROOT.parents[1]
    snapshot = ROOT/'scripts/project_snapshot'
    snapshot.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name in ('counting_line.py', 'detection.py', 'intersection_counter.py', 'geometry.py'):
        shutil.copy2(project/name, snapshot/name)
        manifest.append({'file': name, 'sha256': sha256(snapshot/name)})
    write_json(snapshot/'manifest.json', manifest)
    config = {}
    for node in ast.parse((project/'config.py').read_text(encoding='utf-8-sig')).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ('ROI', 'COUNTING_LINES', 'LINE_TOLERANCE', 'EVENT_KEEP_SECONDS'):
                    config[target.id] = ast.literal_eval(node.value)
    write_json(ROOT/'configs/video_counting.json', config)
    shutil.copy2(ULTRA_ROOT/'cfg/trackers/botsort.yaml', ROOT/'configs/botsort.yaml')
    cap = cv2.VideoCapture(str(source_video))
    assert cap.isOpened(), source_video
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(3)), int(cap.get(4))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = 50000
    assert total > start+240, (total, start)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    assert writer.isOpened()
    for index in range(240):
        ok, frame = cap.read()
        assert ok, index
        writer.write(frame)
    writer.release()
    cap.release()
    write_json(dest/'manifest.json', {'source_video': str(source_video), 'source_sha256': sha256(source_video),
               'source_total_frames': total, 'start_frame_zero_based': start, 'frames': 240,
               'fps': fps, 'source_start_seconds': start/fps, 'width': width, 'height': height,
               'clip_sha256': sha256(clip), 'codec': 'mp4v',
               'purpose': 'Real continuous clip for speed and output inspection; no crossing-count ground truth.',
               'relation_to_annotations': 'Same camera/source named in extract_frames.py; source-to-annotation timestamps have not been independently verified.'})


def detections(result, roi):
    from detection import Detection
    boxes = result.boxes
    if boxes.id is None:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    ids = boxes.id.int().cpu().tolist()
    conf = boxes.conf.cpu().tolist()
    return [Detection.from_xyxy(track_id=track_id, class_id=0, confidence=score,
                               x1=float(box[0])+roi[0], y1=float(box[1])+roi[1],
                               x2=float(box[2])+roi[0], y2=float(box[3])+roi[1])
            for box, track_id, score in zip(xyxy, ids, conf)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source-video', type=Path)
    a = p.parse_args()
    if a.source_video:
        prepare(a.source_video)
    clip = ROOT/'datasets/video_benchmark/traffic_clip.mp4'
    metadata = json.loads((clip.parent/'manifest.json').read_text(encoding='utf-8'))
    assert sha256(clip) == metadata['clip_sha256']
    sys.path.insert(0, str(ROOT/'scripts/project_snapshot'))
    from counting_line import CountingLine
    from intersection_counter import IntersectionTrafficCounter
    config = json.loads((ROOT/'configs/video_counting.json').read_text(encoding='utf-8'))
    roi = config['ROI']
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    output = ROOT/'reports/video_benchmark'
    output.mkdir(parents=True, exist_ok=True)
    comparison = []
    for name, (relative, class_ids) in MODELS.items():
        print(f'VIDEO_BENCHMARK {name}', flush=True)
        model = YOLO(str(ROOT/relative))
        options = dict(persist=True, device=0, half=False, imgsz=(640, 864), rect=True,
                       conf=0.25, iou=0.7, classes=class_ids, max_det=300, verbose=False,
                       tracker=str(ROOT/'configs/botsort.yaml'))
        warmcap = cv2.VideoCapture(str(clip))
        for _ in range(20):
            ok, frame = warmcap.read()
            assert ok
            model.track(frame[roi[1]:roi[3], roi[0]:roi[2]], **options)
        warmcap.release()
        torch.cuda.synchronize()
        all_samples, rounds, events = [], [], []
        torch.cuda.reset_peak_memory_stats()
        preview = []
        for repeat in range(2):
            for tracker in model.predictor.trackers:
                tracker.reset()
            counter = IntersectionTrafficCounter([CountingLine(**item) for item in config['COUNTING_LINES']],
                        event_keep_seconds=config['EVENT_KEEP_SECONDS'], line_tolerance=config['LINE_TOLERANCE'])
            cap = cv2.VideoCapture(str(clip))
            samples = []
            for index in range(metadata['frames']):
                torch.cuda.synchronize()
                start = time.perf_counter()
                ok, frame = cap.read()
                assert ok
                crop = frame[roi[1]:roi[3], roi[0]:roi[2]]
                result = model.track(crop, **options)[0]
                counter.update(detections(result, roi), index/metadata['fps'])
                torch.cuda.synchronize()
                samples.append((time.perf_counter()-start)*1000)
                if repeat == 0 and index in (0, 60, 120, 180, 239):
                    preview.append((index, result.plot()))
            cap.release()
            all_samples.extend(samples)
            rounds.append({'repeat': repeat, **distribution(samples), 'counts': counter.counts})
            if repeat == 0:
                events = [dataclasses.asdict(event) for event in counter.all_events]
        for index, im in preview:
            cv2.imwrite(str(output/f'{name}_frame_{index:03}.jpg'), im)
        row = {'model': name, 'precision': 'FP32', 'input_imgsz': [640, 864], 'rect': True,
               'roi': roi, 'batch': 1, 'tracker': 'BoT-SORT', 'frames_per_round': metadata['frames'],
               'rounds': rounds, 'overall': distribution(all_samples),
               'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
               'counts_round0': rounds[0]['counts'],
               'scope': 'Video decode + ROI + PyTorch detection + BoT-SORT + CPU box transfer + existing line counter; CUDA synchronized. No display, encode, network, or signal-control thread.',
               'count_accuracy': 'Not measured: no human crossing-event ground truth. Counts are outputs, not accuracy.'}
        write_json(output/f'{name}.json', row)
        write_json(output/f'{name}_samples.json', all_samples)
        write_json(output/f'{name}_events.json', events)
        comparison.append(row)
        write_json(output/'comparison.json', comparison)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
