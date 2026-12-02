"""Download the author-specified Hugging Face repositories into the expected tree."""
import argparse
from pathlib import Path
import shutil

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baselines',action='store_true'); p.add_argument('--revision',default='main'); a=p.parse_args()
    from huggingface_hub import hf_hub_download, snapshot_download
    dest=Path('pretrained_models/GynoMRFound/pretrained_GynoMRFound_best.pth')
    dest.parent.mkdir(parents=True,exist_ok=True)
    path=hf_hub_download(repo_id='khtao/GynoMRFound',filename=dest.name,revision=a.revision)
    shutil.copy2(path,dest); print(dest)
    if a.baselines:
        root=Path(snapshot_download(repo_id='khtao/pretrained_models',revision=a.revision))
        inner=root/'pretrained_models'
        if not inner.is_dir(): raise FileNotFoundError(f'Expected {inner}')
        shutil.copytree(inner,'pretrained_models',dirs_exist_ok=True); print('Baseline directory:',Path('pretrained_models').resolve())
if __name__=='__main__': main()
