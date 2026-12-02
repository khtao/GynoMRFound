import importlib.util
import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
from checkpoints import read_state, load_gyno_encoder
from create_feature_data import load_manifest
from downstream import PatientDataset, REPORT_GROUPS, cox_loss, objective

class Contracts(unittest.TestCase):
    def test_checkpoint_missing_and_prefix(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'weights.pt'
            with self.assertRaises(FileNotFoundError): read_state(p)
            torch.save({'state_dict':{'module.weight':torch.ones(2,2)}},p)
            self.assertEqual(list(read_state(p)),['weight'])
    def test_encoder_fail_closed(self):
        model=nn.Module(); model.tokenizer=nn.Linear(2,2); model.cls_token=nn.Parameter(torch.zeros(1,2)); model.output_layer=nn.Linear(2,27); model.clip_mlp=nn.Linear(2,2)
        state={k:torch.ones_like(v) for k,v in model.state_dict().items() if not k.startswith('clip_mlp.')}
        load_gyno_encoder(model,state)
        self.assertTrue(torch.equal(model.cls_token,torch.ones_like(model.cls_token)))
        del state['tokenizer.weight']
        with self.assertRaises(RuntimeError): load_gyno_encoder(model,state)
    def test_manifest_patient_ids(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); (p/'a.nii.gz').touch(); (p/'m.csv').write_text('path,patient_id,label\na.nii.gz,001,1\n')
            self.assertEqual(load_manifest(p/'m.csv',p)[0]['patient_id'],'001')
            (p/'m.csv').write_text('path,patient_id,label\na.nii.gz,001,1\na.nii.gz,002,0\n')
            with self.assertRaises(ValueError): load_manifest(p/'m.csv',p)
    def test_patient_dataset_and_report_loss(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'p.csv'; p.write_text('patient_id,structure_class\n001,'+'0'*26+'\n')
            f={'patient_id':['001','001'],'feat':torch.ones(2,8)}
            ds=PatientDataset(f,p,'report',3)
            x,y,pid=ds[0]; self.assertEqual(x.shape,(3,8)); self.assertEqual(pid,'001'); self.assertEqual(y.numel(),26)
            l=torch.zeros(1,sum(REPORT_GROUPS),requires_grad=True); loss=objective('report',l,y.unsqueeze(0)); loss.backward(); self.assertTrue(torch.isfinite(l.grad).all())
    def test_cox_breslow(self):
        r=torch.zeros(3,requires_grad=True); y=torch.tensor([[1.,1.],[2.,1.],[3.,0.]])
        l=cox_loss(r,y); self.assertAlmostEqual(float(l.detach()),float(torch.log(torch.tensor(6.))/2),places=6); l.backward(); self.assertTrue(torch.isfinite(r.grad).all())
    def test_seg_encoder_mapping(self):
        model=nn.Module(); model.patch_embedding=nn.Linear(4,2); model.norm=nn.LayerNorm(2)
        state={('tokenizer.'+k if k.startswith('patch_embedding.') else k):torch.ones_like(v) for k,v in model.state_dict().items()}
        load_gyno_encoder(model,state,segmentation=True)
        self.assertTrue(torch.equal(model.patch_embedding.weight,torch.ones_like(model.patch_embedding.weight)))

@unittest.skipUnless(importlib.util.find_spec('monai') and importlib.util.find_spec('nibabel'), 'MONAI/NiBabel unavailable')
class ImagingSmoke(unittest.TestCase):
    def test_tiny_real_encoder_and_nifti(self):
        import numpy as np
        import nibabel as nib
        from model.model_GynoMR import MAECLIP3DVIT
        from create_feature_data import get_val_transforms
        model=MAECLIP3DVIT(img_size=(16,)*3,patch_size=(8,)*3,hidden_size=48,num_layers=2,num_heads=4,mlp_dim=96,clip_dim=48,n_outputs=27).eval()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'a.nii.gz'; nib.save(nib.Nifti1Image(np.random.default_rng(0).normal(size=(16,)*3).astype('float32'),np.diag([2.,2.,1.5,1.])),p)
            x=get_val_transforms(16)(str(p)).unsqueeze(0)
            with torch.no_grad():
                f,l=model.forward_both(x); self.assertEqual(f.shape,(1,48)); self.assertEqual(l.shape,(1,27)); self.assertTrue(torch.allclose(l,model(x))); self.assertTrue(torch.allclose(f,model.forward_feature(x)))
    def test_five_channel_segmentation(self):
        from monai.networks.nets import UNet
        from finetune_segmentation import validate_mask
        model=UNet(spatial_dims=3,in_channels=1,out_channels=5,channels=(4,8),strides=(2,)); model.num_label_channels=5
        mask=torch.randint(0,5,(1,1,16,16,16)); validate_mask(mask,model)
        out=model(torch.randn(1,1,16,16,16)); self.assertEqual(out.shape[1],5)
        loss=nn.functional.cross_entropy(out,mask[:,0]); loss.backward()
        with self.assertRaises(ValueError): validate_mask(torch.full_like(mask,5),model)
