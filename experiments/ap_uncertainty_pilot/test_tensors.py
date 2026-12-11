import unittest
import torch
from . import training as t
from experiments.fixed_missing_labels import engine as e


def fixture():
    n = 4
    return dict(ap_mean=torch.tensor([.4,.5,.6,.5]), ap_std=torch.tensor([.03,.1,.04,.3]),
                has_ap=torch.tensor([True,False,True,False]), ap_confidence=torch.tensor([.97,1.,.96,1.]),
                values=torch.tensor([[.5,.9,0,0,0,0,0,0],[.5,0,0,0,0,0,0,0],[.5,.8,0,0,0,0,0,0],[.5,0,0,0,0,0,0,0]]),
                masks=torch.tensor([[1,1,1,1,1,1,1,0],[1,0,1,1,1,1,1,0],[1,1,1,1,1,1,1,0],[1,0,1,1,1,1,1,0]],dtype=torch.float32),
                ids=torch.zeros((n,5),dtype=torch.long), attention=torch.ones((n,5),dtype=torch.bool))


class NoiseTests(unittest.TestCase):
    def test_scale_uses_missing_only_rms_not_mean_std(self):
        d = fixture()
        self.assertAlmostEqual(t.matched_sigma(d),(.1**2/2+.3**2/2)**.5,places=7)

    def test_only_missing_mean_changes_source_and_reliability_preserved(self):
        d=fixture()
        before={k:v.clone() for k,v in d.items()}
        b,_=t.perturb(d,"posterior",.2,4)
        for key in d:
            self.assertTrue(torch.equal(d[key],before[key]))
            if key!="ap_mean": self.assertTrue(torch.equal(d[key],b[key]))
        self.assertTrue(torch.equal(b["ap_mean"][d["has_ap"]],d["ap_mean"][d["has_ap"]]))
        old=e.conditions(d,"gate")
        new=e.conditions(b,"gate")
        self.assertTrue(torch.equal(old[1],new[1]))
        self.assertTrue(torch.equal(old[2],new[2]))
        self.assertTrue(torch.equal(old[0][d["has_ap"]],new[0][d["has_ap"]]))

    def test_noise_rng_isolated_and_reproducible(self):
        d=fixture()
        torch.manual_seed(7)
        state=torch.get_rng_state().clone()
        b,_=t.perturb(d,"posterior",.2,4)
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        b2,_=t.perturb(d,"posterior",.2,4)
        b3,_=t.perturb(d,"posterior",.2,5)
        self.assertTrue(torch.equal(b["ap_mean"],b2["ap_mean"]))
        self.assertFalse(torch.equal(b["ap_mean"],b3["ap_mean"]))
        g1=torch.Generator().manual_seed(22)
        g2=torch.Generator().manual_seed(22)
        for a,b in zip(e.noise(d["ids"],d["attention"],g1),e.noise(d["ids"],d["attention"],g2)):
            self.assertTrue(torch.equal(a,b))

    def test_two_noise_arms_share_epsilon(self):
        d=fixture()
        d["ap_std"]*=.01
        scale=t.matched_sigma(d)
        b,bs=t.perturb(d,"posterior",scale,4)
        c,cs=t.perturb(d,"constant_noise",scale,4)
        m=~d["has_ap"]
        self.assertEqual(bs["clip_fraction"],0)
        self.assertEqual(cs["clip_fraction"],0)
        self.assertTrue(torch.allclose((b["ap_mean"][m]-d["ap_mean"][m])/d["ap_std"][m],
                                       (c["ap_mean"][m]-d["ap_mean"][m])/scale,atol=3e-5))

    def test_mean_arm_exact_baseline_and_clipping_logged(self):
        d=fixture()
        a,_=t.perturb(d,"mean",.2,4)
        self.assertIs(a,d)
        d["ap_std"][~d["has_ap"]]=100
        b,stats=t.perturb(d,"posterior",.2,4)
        self.assertGreater(stats["clip_fraction"],0)
        self.assertTrue(((b["ap_mean"]>=0)&(b["ap_mean"]<=1)).all())
        self.assertLess(stats["postclip_delta_mse"],stats["preclip_delta_mse"])

    def test_invalid_reliability_and_std_rejected(self):
        d=fixture()
        d["ap_confidence"][1]=.9
        with self.assertRaises(ValueError): t.perturb(d,"posterior",.2,4)
        d=fixture()
        d["ap_std"][1]=float("nan")
        with self.assertRaises(ValueError): t.matched_sigma(d)


if __name__ == "__main__":
    unittest.main()
