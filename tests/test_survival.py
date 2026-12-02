import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from survival.data import SurvivalDataset, check_disjoint, feature_index
from survival.losses import cox_loss, survival_loss
from survival.metrics import (concordance, bootstrap_ci, baseline, predict_risk, km_risk, cumulative_incidence, ipcw_brier, km, logrank)
from survival.convert_legacy import convert


class SurvivalContracts(unittest.TestCase):
    def test_breslow_ties_and_batch_normalization(self):
        r=torch.zeros(4,requires_grad=True); y=torch.tensor([[1.,1.],[1.,1.],[2.,0.],[3.,1.]])
        self.assertAlmostEqual(cox_loss(r,y).item(),2*np.log(4)/4,places=6)
        self.assertAlmostEqual(cox_loss(r,y,'event').item(),2*np.log(4)/3,places=6)
        self.assertAlmostEqual(survival_loss(r,torch.stack([y,y],1)).item(),np.log(4),places=6)
    def test_extreme_logits_and_no_event(self):
        r=torch.tensor([1000.,-1000.,500.],requires_grad=True); y=torch.tensor([[1.,1.],[2.,1.],[3.,0.]])
        l=cox_loss(r,y); l.backward(); self.assertTrue(torch.isfinite(l)); self.assertTrue(torch.isfinite(r.grad).all()); self.assertEqual(cox_loss(r,torch.zeros(3,2)).item(),0)
    def test_concordance_direction_and_ties(self):
        self.assertEqual(concordance([1,2,3],[1,1,0],[3,2,1]),1.)
        self.assertEqual(concordance([1,2,3],[1,1,0],[1,2,3]),0.)
        self.assertEqual(concordance([1,1],[1,0],[2,2]),.5)
        self.assertIsNone(concordance([1,1],[1,1],[2,1])); self.assertIsNone(concordance([1,2],[0,0],[1,2]))
    def test_bootstrap_sparse(self):
        a=bootstrap_ci([1,2],[1,0],[2,1],100,42); self.assertTrue(0<a['valid_bootstraps']<100); self.assertEqual(a['ci95'],[1.,1.]); self.assertEqual(a,bootstrap_ci([1,2],[1,0],[2,1],100,42))
    def test_baseline_and_calibration(self):
        b=baseline([1,2,3],[1,1,0],[0,0,0]); self.assertAlmostEqual(predict_risk(b,[0],2)[0],1-np.exp(-5/6)); self.assertIsNone(predict_risk(b,[0],4)); self.assertAlmostEqual(km_risk([1,2,3],[1,1,0],2),2/3)
        self.assertAlmostEqual(ipcw_brier([1,3],[1,1],[.5,.5],2,km([1,3],[0,0])),.25)
        self.assertIsNone(logrank([1,2],[1,1],[1,1]))
    def test_optional_position_embedding_cpu(self):
        from rrt.emb_position import PositionEmbedding
        model=PositionEmbedding(3,4)
        self.assertEqual(model(torch.zeros(2,2,4)).shape,(2,2,8))
        self.assertEqual(model(torch.zeros(2,5,4)).shape,(2,5,8))
    def test_competing_risk(self):
        self.assertAlmostEqual(cumulative_incidence([1,2,3],[2,1,0])[-1][1],1/3)
    def test_manifests_and_leakage(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); f=p/'f.pt'; torch.save({'patient_id':['001','001','002'],'feat':torch.ones(3,4)},f); grouped,d=feature_index(f); self.assertEqual(d,4)
            m=p/'m.csv'; m.write_text('patient_id,OS_time,OS_event\n001,2,1\n'); ds=SurvivalDataset(grouped,m); self.assertEqual(ds[0][2],'001'); self.assertEqual(ds[0][0].shape,(20,4))
            with self.assertRaises(ValueError): check_disjoint({'train':ds,'val':ds})
            m.write_text('patient_id,OS_time,OS_event\n001,2,0.5\n'); self.assertRaises(ValueError,SurvivalDataset,grouped,m)
            m.write_text('patient_id,OS_time,OS_event\n001,nan,1\n'); self.assertRaises(ValueError,SurvivalDataset,grouped,m)
            m.write_text('patient_id,OS_time,OS_event\n001,2,1\n001,3,0\n'); self.assertRaises(ValueError,SurvivalDataset,grouped,m)
    def test_legacy_exact_path_conversion(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); f=p/'legacy.pt'; torch.save({'path':['a/1/a.nii','b/1/a.nii'],'feat':[torch.ones(4),torch.zeros(4)]},f); m=p/'map.csv'; m.write_text('path,patient_id\na/1/a.nii,siteA-1\nb/1/a.nii,siteB-1\n'); out=p/'out.pt'; convert([f],m,out); g,_=feature_index(out); self.assertEqual(set(g),{'siteA-1','siteB-1'})
            m.write_text('path,patient_id\na/1/a.nii,siteA-1\n'); self.assertRaises(ValueError,convert,[f],m,out)

if __name__=='__main__': unittest.main()
