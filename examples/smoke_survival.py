"""Exercise the actual R2T-MIL OS and shared-risk OS/DFS CLIs on synthetic features."""
import argparse
from pathlib import Path
import csv
import json
import subprocess
import sys
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',required=True); a=p.parse_args(); root=Path(a.output); root.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(3407); ids=[f'synthetic-{i:03}' for i in range(32)]; paths=[f'{pid}/seq{j}.nii.gz' for pid in ids for j in range(2)]
    torch.save({'patient_id':[pid for pid in ids for _ in range(2)],'path':paths,'feat':torch.randn(len(paths),8)},root/'features.pt')
    for i,split in enumerate(('train','val','test','external_test')):
        with (root/f'{split}.csv').open('w') as f:
            w=csv.writer(f); w.writerow(['patient_id','OS_time','OS_event','DFS_time','DFS_event']); w.writerows((pid,400+400*j, int(j%3!=2),300+350*j,int(j%3!=1)) for j,pid in enumerate(ids[i*8:i*8+8]))
    for ep in ('os','joint'):
        out=root/ep; cmd=[sys.executable,'survival_tasks.py','--features',str(root/'features.pt'),'--train',str(root/'train.csv'),'--val',str(root/'val.csv'),'--test',str(root/'test.csv'),'--external-test',str(root/'external_test.csv'),'--endpoint',ep,'--output',str(out),'--epochs','2','--batch-size','7','--max-feat','3','--bootstrap','40','--device','cpu']
        subprocess.run(cmd,check=True)
        state=json.loads((out/'development_state.json').read_text()); summary=json.loads((out/'summary.json').read_text()); assert summary['best_epoch'] in (1,2)
        for split in ('train','val','test','external_test'):
            assert (out/split/'predictions.csv').is_file(); assert (out/split/'OS_km.png').is_file(); assert (out/split/'OS_calibration_1095d.png').is_file(); assert summary['splits'][split]['OS']['threshold']==state['threshold']
            if ep=='joint': assert 'DFS' in summary['splits'][split]
        print(f'PASS {ep}: checkpoint, locked threshold, 4 split predictions, KM and calibration outputs',flush=True)

if __name__=='__main__': main()
