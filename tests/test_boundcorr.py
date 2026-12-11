"""CPU unit tests for the Single backbone and BoundCorr. No data or GPU required."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from boundcorr.models import BoundCorr, ModelConfig, SingleModel, build_model
from boundcorr.training import batch_for, period_for, run_tag


class SingleTests(unittest.TestCase):
    def test_output_shape(self):
        for period in (24, 4):
            for h in (96, 192, 336, 720):
                model = SingleModel(720, h, 7, period_len=period).eval()
                with torch.no_grad():
                    y = model(torch.randn(3, 720, 7))
                self.assertEqual(tuple(y.shape), (3, h, 7))
                self.assertTrue(torch.isfinite(y).all())

    def test_checkpoint_keys(self):
        model = SingleModel(720, 96, 7)
        keys = set(model.state_dict())
        self.assertIn("single.map.weight", keys)
        self.assertIn("single.conv1d.weight", keys)

    def test_parameter_count(self):
        # conv kernel 25 + linear map (720/24) x (96/24) = 25 + 120
        self.assertEqual(SingleModel(720, 96, 7, period_len=24).count_parameters(), 145)


class BoundCorrTests(unittest.TestCase):
    def _frozen(self, h=96, c=7, period=24, rank=8):
        single = SingleModel(720, h, c, period_len=period)
        tmp = tempfile.NamedTemporaryFile(suffix=".pt", delete=False)
        torch.save({"model": single.state_dict(), "cfg": {"pred_len": h}}, tmp.name)
        bc = BoundCorr(720, h, c, period_len=period, fallback_rank=rank)
        bc.load_frozen_single(tmp.name)
        os.unlink(tmp.name)
        return single.eval(), bc

    def test_starts_at_frozen_single(self):
        single, bc = self._frozen()
        self.assertEqual(float(bc.alpha().detach()), 0.0)
        x = torch.randn(4, 720, 7)
        bc.eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(bc(x), single(x), atol=1e-6))

    def test_backbone_is_frozen(self):
        _, bc = self._frozen()
        self.assertTrue(all(not p.requires_grad for p in bc.period_expert.parameters()))
        self.assertTrue(bc.alpha_raw.requires_grad)
        self.assertTrue(all(p.requires_grad for p in bc.local_expert.parameters()))
        # trainable parameters: fallback A (H x r) + B (r x L) + one scalar
        self.assertEqual(bc.count_parameters(), 96 * 8 + 8 * 720 + 1)

    def test_alpha_is_bounded_and_mixes(self):
        single, bc = self._frozen()
        with torch.no_grad():
            bc.alpha_raw.fill_(5.0)
        self.assertLess(abs(float(bc.alpha().detach())), 1.0)
        x = torch.randn(2, 720, 7)
        bc.eval()
        with torch.no_grad():
            xn, stats = bc.revin(x, "norm")
            xc = xn.permute(0, 2, 1)
            ys = bc.period_expert(xc)
            yf = bc.local_expert(xc)
            a = bc.alpha()
            ref = ys + a * (yf - ys)
            ref = bc.revin(ref.permute(0, 2, 1), "denorm", stats)
            self.assertTrue(torch.allclose(bc(x), ref, atol=1e-6))
            self.assertFalse(torch.allclose(bc(x), single(x)))

    def test_legacy_single_checkpoint_with_extra_keys(self):
        single = SingleModel(720, 192, 7)
        sd = dict(single.state_dict())
        sd["unused.weight"] = torch.zeros(2, 2)
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
            torch.save({"model": sd}, tmp.name)
        bc = BoundCorr(720, 192, 7)
        bc.load_frozen_single(tmp.name)
        os.unlink(tmp.name)
        for k, v in bc.period_expert.state_dict().items():
            self.assertTrue(torch.equal(v, single.single.state_dict()[k]))

    def test_factory(self):
        self.assertIsInstance(build_model(ModelConfig(model="single")), SingleModel)
        self.assertIsInstance(build_model(ModelConfig(model="boundcorr")), BoundCorr)


class ProtocolTests(unittest.TestCase):
    def test_protocol_defaults(self):
        self.assertEqual(period_for("ettm1"), 4)
        self.assertEqual(period_for("etth1"), 24)
        self.assertEqual(batch_for("ettm2"), 64)
        self.assertEqual(batch_for("traffic"), 32)
        self.assertEqual(run_tag("etth1", "boundcorr", 96, 2026), "etth1_bounded_corr_uniform_h96_s2026")


if __name__ == "__main__":
    unittest.main()
