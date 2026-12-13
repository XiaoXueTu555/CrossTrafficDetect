"""Verify frozen data, and migrate the initial prepared copy's known missing labels."""
import collections
import hashlib
import json
from pathlib import Path

from common import ROOT,write_json
from audit_dataset import read_labels


def main():
    manifest_path=ROOT/'datasets/split_manifest.json'
    records=json.loads(manifest_path.read_text(encoding='utf-8'))
    data=ROOT/'datasets/vehicle_temporal'
    for rec in records:
        if rec['boxes']==0 and rec['split'] not in ('quarantine','embargo'):
            # These new local copies are safe to remove; untouched originals remain under raw/.
            for path in (data/'images'/rec['split']/rec['filename'], data/'labels'/rec['split']/(Path(rec['filename']).stem+'.txt')):
                assert path.resolve().is_relative_to(data.resolve())
                path.unlink()
            rec['split']='quarantine'
            rec.pop('processed_label_sha256',None)
        if rec['split'] not in ('train','val','test'):
            continue
        image=data/'images'/rec['split']/rec['filename']
        label=data/'labels'/rec['split']/(Path(rec['filename']).stem+'.txt')
        assert hashlib.sha256(image.read_bytes()).hexdigest()==rec['sha256'],image
        assert hashlib.sha256(label.read_bytes()).hexdigest()==rec['processed_label_sha256'],label
        rows=read_labels(label)
        assert len(rows)==rec['boxes'] and all(row[0]==0 for row in rows),label
    for s in ('train','val','test'):
        expected=sum(r['split']==s for r in records)
        assert len(list((data/'images'/s).glob('*.jpg')))==expected
        assert len(list((data/'labels'/s).glob('*.txt')))==expected
    for a,b in [('train','val'),('train','test'),('val','test')]:
        ga={r['group'] for r in records if r['split']==a}
        gb={r['group'] for r in records if r['split']==b}
        ha={r['sha256'] for r in records if r['split']==a}
        hb={r['sha256'] for r in records if r['split']==b}
        assert ga.isdisjoint(gb) and ha.isdisjoint(hb)
    write_json(manifest_path,records)
    summary=json.loads((ROOT/'datasets/split_summary.json').read_text(encoding='utf-8'))
    for s in ('train','val','test','embargo','quarantine'):
        items=[r for r in records if r['split']==s]
        summary[s]={'images':len(items),'boxes':sum(r['boxes'] for r in items),'frame_range':[min(r['frame'] for r in items),max(r['frame'] for r in items)]}
    summary['policy']['quarantine']='Two empty labels visibly contain vehicles; excluded. See reports/audit/empty_labels.jpg.'
    write_json(ROOT/'datasets/split_summary.json',summary)
    write_json(ROOT/'reports/audit/verification.json',{'status':'passed','image_hashes':True,'label_hashes':True,'valid_boxes':True,
               'split_image_disjoint':True,'export_group_disjoint':True,'missing_annotations_excluded':2})
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
