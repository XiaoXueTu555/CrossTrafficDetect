"""Read-only audit of the backup; write reproducible inventory and visual contact sheets."""
import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SOURCE_NAME = 'project-2-at-2026-06-16-23-14-d9adb492_yolo_dataset'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_labels(path):
    rows = []
    for lineno, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        values = [float(v) for v in line.split()]
        if len(values) != 5 or not all(np.isfinite(values)):
            raise ValueError(f'{path}:{lineno}: invalid detection row')
        c, x, y, w, h = values
        if c != int(c) or min(x, y, w, h) < 0 or max(x, y, w, h) > 1 or min(w, h) <= 0:
            raise ValueError(f'{path}:{lineno}: invalid detection values {values}')
        rows.append(values)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-root', type=Path, required=True)
    args = parser.parse_args()
    source = args.source_root / SOURCE_NAME
    out = ROOT / 'reports' / 'audit'
    out.mkdir(parents=True, exist_ok=True)
    original_by_hash = collections.defaultdict(list)
    export_counts = {}
    for export in sorted(args.source_root.glob('project-*')):
        if export == source or not (export / 'classes.txt').exists():
            continue
        paths = sorted((export / 'images').glob('*'))
        export_counts[export.name] = len(paths)
        for path in paths:
            if path.is_file():
                original_by_hash[digest(path)].append(str(path.relative_to(args.source_root)))
    records = []
    hash_to_names = collections.defaultdict(list)
    gray = []
    for split in ('train', 'val', 'test'):
        for path in sorted((source / 'images' / split).glob('*')):
            label = source / 'labels' / split / (path.stem + '.txt')
            rows = read_labels(label)
            sha = digest(path)
            origins = original_by_hash.get(sha, [])
            if len(origins) != 1:
                raise ValueError(f'Expected unique original export match: {path}: {origins}')
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                width, height = im.size
                small = np.asarray(im.convert('L').resize((64, 48)), dtype=np.float32)
            gray.append(small)
            overflow = sum(x-w/2 < -1e-5 or y-h/2 < -1e-5 or x+w/2 > 1.00001 or y+h/2 > 1.00001 for _,x,y,w,h in rows)
            records.append(dict(filename=path.name, original_split=split,
                                source_image=str(path.relative_to(source)),
                                source_label=str(label.relative_to(source)),
                                sha256=sha, label_sha256=digest(label), width=width,height=height,
                                origin=origins[0], group=Path(origins[0]).parts[0],
                                frame=int(re.search(r'frame_(\d+)',path.stem).group(1)),
                                boxes=len(rows), classes=dict(collections.Counter(int(r[0]) for r in rows)),
                                boxes_outside_image=overflow))
            hash_to_names[sha].append(f'{split}/{path.name}')
    duplicates = [names for names in hash_to_names.values() if len(names)>1]
    distances = []
    for i in range(len(gray)):
        for j in range(i):
            error = float(np.mean(np.abs(gray[i]-gray[j])))
            distances.append((error, i, j))
    nearest = [dict(mae=error, a=records[i]['filename'], b=records[j]['filename'],
                    same_export=records[i]['group']==records[j]['group'],
                    same_split=records[i]['original_split']==records[j]['original_split'])
               for error,i,j in sorted(distances)[:100]]
    summary = dict(images=len(records), boxes=sum(r['boxes'] for r in records),
                   export_counts=export_counts, original_splits=dict(collections.Counter(r['original_split'] for r in records)),
                   dimensions=dict(collections.Counter(f"{r['width']}x{r['height']}" for r in records)),
                   class_boxes=dict(sum((collections.Counter({int(k):v for k,v in r['classes'].items()}) for r in records), collections.Counter())),
                   empty_labels=[r['filename'] for r in records if r['boxes']==0],
                   boxes_outside_image=sum(r['boxes_outside_image'] for r in records),
                   exact_duplicates=duplicates,
                   warnings=['Original data.yaml val points to images/train.', 'Export group is a proxy for source clip, not a verified video identifier.'])
    for name, content in [('inventory.json',records), ('summary.json',summary), ('nearest_pairs.json',nearest)]:
        (out/name).write_text(json.dumps(content,ensure_ascii=False,indent=2),encoding='utf-8')
    groups = sorted(set(r['group'] for r in records),key=lambda x:int(x.split('-')[1]))
    for page in range((len(groups)+3)//4):
        canvas = Image.new('RGB',(1200,4*265),'white')
        draw = ImageDraw.Draw(canvas)
        for row, group in enumerate(groups[page*4:page*4+4]):
            items = sorted([r for r in records if r['group']==group],key=lambda r:r['frame'])
            indices = sorted(set([0,len(items)//2,len(items)-1]))
            for col,index in enumerate(indices):
                rec = items[index]
                im = Image.open(source/rec['source_image']).convert('RGB')
                painter = ImageDraw.Draw(im)
                for _,x,y,w,h in read_labels(source/rec['source_label']):
                    painter.rectangle(((x-w/2)*im.width,(y-h/2)*im.height,(x+w/2)*im.width,(y+h/2)*im.height),outline='lime',width=2)
                im.thumbnail((392,224))
                canvas.paste(im,(col*400,row*265+32))
                draw.text((col*400+3,row*265+2),f"project-{group.split('-')[1]} | {rec['filename']} | {rec['boxes']} boxes",fill='black')
        canvas.save(out/f'contact_{page+1}.jpg',quality=92)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
