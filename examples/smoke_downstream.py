"""Synthetic frozen-feature end-to-end plumbing test; no clinical performance claim."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import torch

def main():
    torch.manual_seed(3407)
    with tempfile.TemporaryDirectory() as td:
        root=Path(td); ids=[f'p{i:02d}' for i in range(12)]
        torch.save({'patient_id':[p for p in ids for _ in range(2)],'feat':torch.randn(24,8)},root/'features.pt')
        for i,split in enumerate(('train','val','test')):
            with (root/f'{split}.csv').open('w') as f:
                w=csv.writer(f); w.writerow(['patient_id','label','structure_class','time_days','event'])
                w.writerows((p,j%2,str(j%2)*26,100+j*10,1) for j,p in enumerate(ids[i*4:i*4+4]))
        for script,extra in [('classification_tasks.py',['--num_classes','2','--lr','1e-5']),('report_generation.py',['--lr','1e-5'])]:
            out=root/script.removesuffix('.py')
            cmd=[sys.executable,script,'--features',str(root/'features.pt'),'--epochs','1','--batch_size','2','--device','cpu','--output',str(out),*extra]
            for split in ('train','val','test'): cmd.extend(['--'+split,str(root/f'{split}.csv')])
            subprocess.run(cmd,check=True)
            assert all((out/name).is_file() for name in ('best.pt','test_predictions.pt','config.json'))
if __name__=='__main__': main()
