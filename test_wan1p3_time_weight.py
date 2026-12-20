"""CPU checks for the Wan sCM runner. Run with python -m unittest test_wan1p3_time_weight."""
import math
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from rcm.utils.timestep_utils import LogNormal, rf_to_trig_time
from run_wan1p3 import (LOG_MEAN, LOG_STD, Stream, atomic_save, load_resume, options,
                        scm, time_loss_weight, training_recipe)


class TimeWeightTests(unittest.TestCase):
    def test_density_and_coordinates(self):
        # Obtain densities independently by differentiating the sampler CDF.
        t = torch.linspace(.0001, math.pi/2 - .0001, 4097, dtype=torch.float64, requires_grad=True)
        c, s = t.cos(), t.sin()
        u = s / (c+s)
        sampler = LogNormal(LOG_MEAN, LOG_STD)
        cdf = sampler.cdf_rf(u)
        qt, qu = torch.autograd.grad(cdf.sum(), (t, u), retain_graph=True)
        w_cos = time_loss_weight(t, "cos")
        w_fm = time_loss_weight(t, "fm")
        self.assertFalse(w_cos.requires_grad or w_fm.requires_grad)
        torch.testing.assert_close(qt*w_cos*c, c, atol=1e-10, rtol=1e-10)
        # Trace the same scalar denoiser along a straight teacher path in both
        # parameterizations. A separate parameter per sample exposes each Jacobian.
        theta = torch.full_like(t, .15, requires_grad=True)
        xt = c*.23 + s*.76
        xu = (1-u)*.23 + u*.76
        v = theta*(xu**2 + u)
        f = xu-u*v
        F = (c*xt-f)/s
        def derivative(y, x):
            return torch.autograd.grad(y.sum(), x, retain_graph=True)[0]
        rt, ru = derivative(f, t), derivative(f, u)
        jf, jv = derivative(F, theta), derivative(v, theta)
        # Linearized coefficient per du for the native velocity and residual.
        torch.testing.assert_close(qu*w_fm*c*rt*jf, 2*(1-u)*ru*jv, atol=1e-10, rtol=1e-10)

    def test_full_tangent_gradient(self):
        # A zero teacher trajectory and a constant student give R_t = -cos(t)*theta.
        def constant_velocity(net, x, t, cond, direction=None):
            return torch.zeros_like(x) if direction is not None else net.expand_as(x)

        with patch("run_wan1p3.velocity", constant_velocity):
            x = torch.zeros((1, 1, 1, 1, 1), dtype=torch.float64)
            for angle in (.02, .7, 1.45):
                t = torch.full_like(x, angle)
                for value in (1e-9, 3.):
                    p = torch.tensor(value, dtype=torch.float64, requires_grad=True)
                    base, norm = scm(p, x, x, None, None, t, x, 1., 1.)
                    tangent = math.cos(angle)**2 * value
                    self.assertAlmostEqual(norm.item(), tangent)
                    for mode in ("original", "cos", "fm"):
                        w = time_loss_weight(t, mode).reshape(())
                        grad = torch.autograd.grad(w*base, p, retain_graph=True)[0]
                        torch.testing.assert_close(grad, w * 200 * tangent / (.1 + tangent),
                                                   rtol=1e-10, atol=1e-15)

    def test_rng_and_bs_one(self):
        torch.manual_seed(42)
        sampler = LogNormal(LOG_MEAN, LOG_STD)
        t = rf_to_trig_time(sampler((1, 1), device="cpu", dtype=torch.float64))
        state = torch.random.get_rng_state()
        self.assertEqual(time_loss_weight(t, "original").item(), 1.)
        p = torch.tensor(1., dtype=torch.float64, requires_grad=True)
        for mode in ("cos", "fm"):
            w = time_loss_weight(t, mode).reshape(())
            self.assertNotEqual(w.item(), 1.)
            grad = torch.autograd.grad(w*(p-p.detach()-.5).square(), p)[0]
            torch.testing.assert_close(grad, -w)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_default_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder, patch("run_wan1p3.ROOT", Path(folder).resolve()):
            ckpt = Path(folder).resolve() / "rcm_ckpt"
            ckpt.mkdir()
            for names in (("teacher.pth", "vae.pth", "neg.pt"),
                          ("Wan2.1-T2V-1.3B.pth", "Wan2.1_VAE.pth", "umT5_wan_negative_emb.pt")):
                expected = tuple(ckpt / n for n in names)
                for f in expected:
                    f.touch()
                for args in (["data", "1"], [str(ckpt), "data", "1"],
                             [str(expected[0]), "data", "1", str(ckpt)]):
                    a = options([*args, "--stage", "train", "--worker"])
                    self.assertEqual((a.teacher, a.vae, a.negative), expected)
                    self.assertEqual(a.data, Path("data").resolve())
                    self.assertEqual(a.gpus, 1)
            a = options(["data", "1", "--vae", "other.pth", "--negative", "other.pt"])
            self.assertEqual(a.vae, Path("other.pth").resolve())
            self.assertEqual(a.negative, Path("other.pt").resolve())

    def test_named_gpu_count(self):
        for n in ("1", "8"):
            for old, new in (
                (["data", n], ["data", "--gpus", n]),
                (["ckpt", "data", n], ["--gpus", n, "ckpt", "data"]),
                (["ckpt", "data", n, "assets"], ["ckpt", "data", "--gpus", n, "assets"]),
            ):
                flags = ["--stage", "train", "--time-weight", "cos", "--worker"]
                a = options(new + flags)
                self.assertEqual(a, options(old + flags))
                self.assertEqual(a.accum, 256 // int(n))
        for args in (["data"], ["data", "--gpus", "0"], ["data", "1", "--gpus", "8"],
                     ["data", "--gpus", "3"]):
            with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                options(args)

    def test_resume_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            a = options(["data", "--gpus", "1", "--out", folder, "--resume", "--stage", "train",
                         "--time-weight", "cos", "--steps", "10", "--check"])
            path = a.out / "latest.pt"
            recipe = training_recipe(a, [])
            with self.assertRaises(FileNotFoundError):
                load_resume(a, recipe)
            ck = dict(step=5, cursor=(1, 0, 2), optimizer={}, master=[], ema=[], names=[], recipe=recipe)
            atomic_save(ck, path)
            self.assertEqual(load_resume(a, recipe)["cursor"], (1, 0, 2))
            for key, value in (("gpus", 8), ("time_weight", "original"), ("data", "other")):
                with self.assertRaisesRegex(ValueError, key):
                    load_resume(a, {**recipe, key: value})
            a.steps = 4
            with self.assertRaisesRegex(ValueError, "--steps"):
                load_resume(a, recipe)
            a.steps = 6
            del recipe["time_weight"]
            atomic_save(ck, path)
            self.assertEqual(load_resume(a, {**recipe, "time_weight": "original"})["step"], 5)

    def test_resume_stream(self):
        with tempfile.TemporaryDirectory() as folder, patch("run_wan1p3.pairs", side_effect=lambda p: [0, 1, 2]), \
                patch("run_wan1p3.read_pair", side_effect=lambda f, index: (f.name, index)):
            paths = [Path(folder) / name for name in ("a.tar", "b.tar")]
            for path in paths:
                path.touch()
            # Rank zero saves the shared position. Resume both ranks across shard and epoch boundaries.
            streams = [Stream(paths, 42, rank, 2) for rank in range(2)]
            for stream in streams:
                stream.take()
            resumed = [Stream(paths, 42, rank, 2, streams[0].cursor()) for rank in range(2)]
            try:
                for _ in range(6):
                    self.assertEqual([s.take() for s in streams], [s.take() for s in resumed])
            finally:
                for stream in streams + resumed:
                    if stream.handle:
                        stream.handle.close()

    def test_flags(self):
        args = ["ckpt", "data", "1", "ckpt"]
        self.assertEqual(options(args).time_weight, "original")
        for mode in ("cos", "fm"):
            self.assertEqual(options([*args, "--time-weight", mode]).time_weight, mode)


if __name__ == "__main__":
    unittest.main()
