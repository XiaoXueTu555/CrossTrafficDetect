"""Hash all artifacts, create a complete portable ZIP, and stream-check its contents."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from common import ROOT, write_json


def digest_file(path):
    digest=hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda:file.read(4*1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def files_to_package():
    paths=[]
    for path in ROOT.rglob('*'):
        if not path.is_file():
            continue
        relative=path.relative_to(ROOT)
        if any(part in ('archives','__pycache__','repro_env','ultralytics_config') for part in relative.parts):
            continue
        if path.name in ('SHA256SUMS.txt','pipeline.json') or path.suffix in ('.cache','.tmp'):
            continue
        if path.name.endswith('_pipeline.log'):
            continue
        paths.append(path)
    return sorted(paths)


def verify():
    manifest=json.loads((ROOT/'archives/package_manifest.json').read_text(encoding='utf-8'))
    archive=ROOT/'archives'/manifest['archive']
    assert archive.is_file()
    assert digest_file(archive)==manifest['archive_sha256']
    for row in manifest['files']:
        assert digest_file(ROOT/row['path'])==row['sha256'],row['path']
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None,'ZIP CRC verification failed'
        assert len(bundle.namelist())==len(manifest['files'])+1
        for row in manifest['files']:
            digest=hashlib.sha256()
            with bundle.open('yolo26_comparison/'+row['path']) as member:
                for chunk in iter(lambda:member.read(4*1024*1024),b''):
                    digest.update(chunk)
            assert digest.hexdigest()==row['sha256'],row['path']
    result={'status':'passed','archive':manifest['archive'],'archive_sha256':manifest['archive_sha256'],
            'files_sha256_verified':len(manifest['files']),'zip_crc':'passed','zip_member_sha256':'passed',
            'excluded_mutable_state':'runs/status/pipeline.json and *_pipeline.log remain outside ZIP; completion state is in archives/package_manifest.json.'}
    write_json(ROOT/'archives/archive_verification.json',result)
    print(json.dumps(result,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    if args.verify_only:
        verify(); return
    for relative in ['reports/RESULTS.md','reports/verification.json','docs/REPRODUCE.md',
                     'runs/train/yolo26n_finetuned/weights/best.pt','runs/train/yolo26x_finetuned/weights/best.pt',
                     'datasets/video_benchmark/traffic_clip.mp4']:
        assert (ROOT/relative).is_file(),relative
    assert json.loads((ROOT/'reports/verification.json').read_text(encoding='utf-8'))['status']=='passed'
    paths=files_to_package()
    entries=[{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':digest_file(p)} for p in paths]
    checksums=ROOT/'SHA256SUMS.txt'
    checksums.write_text('\n'.join(f"{row['sha256']}  {row['path']}" for row in entries)+'\n',encoding='utf-8')
    dest=ROOT/'archives'; dest.mkdir(exist_ok=True)
    archive=dest/'CrossTrafficDetect_YOLO26_experiment.zip'
    assert not archive.exists(),f'Refusing to overwrite existing ZIP: {archive}'
    print(f'PACKAGING {len(paths)} files, {sum(r["bytes"] for r in entries)/1024**3:.2f} GiB',flush=True)
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as bundle:
        for index,path in enumerate(paths):
            bundle.write(path,'yolo26_comparison/'+path.relative_to(ROOT).as_posix())
            if index%300==0:
                print(f'PACKAGED {index+1}/{len(paths)}',flush=True)
        bundle.write(checksums,'yolo26_comparison/SHA256SUMS.txt')
    manifest={'status':'complete','archive':archive.name,'archive_bytes':archive.stat().st_size,
              'archive_sha256':digest_file(archive),'files':entries,
              'archive_policy':'Complete data, weights, checkpoints, logs, reports, commands and video sample. ZIP stored mode. Excludes archives/, cache and mutable pipeline state.'}
    write_json(dest/'package_manifest.json',manifest)
    (dest/(archive.name+'.sha256')).write_text(manifest['archive_sha256']+'  '+archive.name+'\n',encoding='utf-8')
    verify()


if __name__=='__main__':
    main()
