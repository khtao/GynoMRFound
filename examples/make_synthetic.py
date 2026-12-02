"""Generate a non-clinical NIfTI example locally; no patient data."""
from pathlib import Path
import csv
import numpy as np
import nibabel as nib

def main():
    root=Path('examples/generated'); root.mkdir(exist_ok=True)
    rng=np.random.default_rng(3407)
    grid=np.indices((48,48,24),dtype=float)
    r=((grid[0]-24)/14)**2+((grid[1]-24)/12)**2+((grid[2]-12)/8)**2
    image=(np.exp(-r)*100+rng.normal(0,1,r.shape)).astype('float32')
    mask=np.zeros(r.shape,dtype='uint8'); mask[r<1]=1; mask[r<.6]=2; mask[r<.3]=3; mask[r<.12]=4
    affine=np.diag([2,2,6,1]); nib.save(nib.Nifti1Image(image,affine),root/'phantom.nii.gz'); nib.save(nib.Nifti1Image(mask,affine),root/'phantom_mask.nii.gz')
    with (root/'volumes.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['path','patient_id','label']); w.writerow(['phantom.nii.gz','synthetic-001',0])
if __name__=='__main__': main()
