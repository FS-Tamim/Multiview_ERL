"""P2.2 tests: TMC / RCML ports match the authors' code; training loop; P4 aux selector."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from src.models.baselines.view_mlp import PerViewCE, per_view_predictions, train_p4_aux  # noqa: E402
from src.models.evidential.rcml import RCML  # noqa: E402
from src.models.evidential.tmc import TMC  # noqa: E402
from src.models.train import fit, predict  # noqa: E402

EXT = EXP_ROOT.parent / "_ext"
DIMS, K, N = [7, 3, 5], 4, 64


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    X = [torch.randn(N, d, generator=g) for d in DIMS]
    y = torch.randint(0, K, (N,), generator=g)
    return X, y


@unittest.skipUnless((EXT / "TMC" / "TMC ICLR" / "model.py").exists(), "author TMC repo not available")
class TestTMCParity(unittest.TestCase):
    def test_forward_and_loss_match_author(self):
        orig_cuda = torch.Tensor.cuda
        torch.Tensor.cuda = lambda self, *a, **k: self   # author KL() calls .cuda()
        try:
            author = _load("author_tmc", EXT / "TMC" / "TMC ICLR" / "model.py")
            torch.manual_seed(0)
            ref = author.TMC(K, len(DIMS), [[d] for d in DIMS], lambda_epochs=50)
            ours = TMC(DIMS, K, hidden_layers=0, lambda_epochs=50)
            for v in range(len(DIMS)):
                ours.heads[v].net[0].load_state_dict(ref.Classifiers[v].fc[0].state_dict())
            X, y = _batch()
            for epoch in (1, 25, 80):
                ev_ref, ea_ref, loss_ref = ref(X, y, epoch)
                ev, ea = ours(X)
                torch.testing.assert_close(ea, ea_ref, rtol=1e-5, atol=1e-5)
                for v in range(len(DIMS)):
                    torch.testing.assert_close(ev[v], ev_ref[v])
                torch.testing.assert_close(ours.loss(X, y, epoch), loss_ref, rtol=1e-5, atol=1e-6)
        finally:
            torch.Tensor.cuda = orig_cuda


@unittest.skipUnless((EXT / "RCML" / "model.py").exists(), "author RCML repo not available")
class TestRCMLParity(unittest.TestCase):
    def test_forward_and_loss_match_author(self):
        author_model = _load("author_rcml_model", EXT / "RCML" / "model.py")
        author_loss = _load("author_rcml_loss", EXT / "RCML" / "loss_function.py")
        torch.manual_seed(0)
        ref = author_model.RCML(len(DIMS), [[d] for d in DIMS], K)
        ours = RCML(DIMS, K, hidden_layers=0)
        for v in range(len(DIMS)):
            ours.heads[v].net[0].load_state_dict(ref.EvidenceCollectors[v].net[0].state_dict())
        X, y = _batch(1)
        ev_ref, ea_ref = ref(X)
        ev, ea = ours(X)
        torch.testing.assert_close(ea, ea_ref)
        for epoch in (1, 25, 80):
            loss_ref = author_loss.get_loss(ev_ref, ea_ref, y, epoch, K, 50, 1, torch.device("cpu"))
            torch.testing.assert_close(ours.loss(X, y, epoch), loss_ref, rtol=1e-5, atol=1e-6)


@unittest.skipUnless((EXT / "DBF_uncertainty" / "model.py").exists(), "author DBF repo not available")
class TestDBFParity(unittest.TestCase):
    def test_forward_and_loss_match_author(self):
        from src.models.evidential.dbf import DBF
        author_model = _load("author_dbf_model", EXT / "DBF_uncertainty" / "model.py")
        author_loss = _load("author_dbf_loss", EXT / "DBF_uncertainty" / "loss_function.py")
        torch.manual_seed(0)
        ref = author_model.DBFModel(len(DIMS), [[d] for d in DIMS], K, aggregation="dbf", flambda=1)
        ours = DBF(DIMS, K, hidden_layers=0, gamma=0.7, flambda=1.0)
        for v in range(len(DIMS)):
            ours.heads[v].net[0].load_state_dict(ref.EvidenceCollectors[v].net[0].state_dict())
        X, y = _batch(2)
        ev_ref, ea_ref = ref(X)
        ev, ea = ours(X)
        torch.testing.assert_close(ea, ea_ref, rtol=1e-5, atol=1e-5)
        for epoch in (1, 80):
            loss_ref = author_loss.get_loss(ev_ref, ea_ref, y, epoch, K, 50, 0.7, torch.device("cpu"))
            torch.testing.assert_close(ours.loss(X, y, epoch), loss_ref, rtol=1e-5, atol=1e-6)
        # gradients must flow (and match the author model's, where its backward works)
        ours.zero_grad()
        ours.loss(X, y, 10).backward()
        g_ours = ours.heads[0].net[0].weight.grad.clone()
        try:
            ref.zero_grad()
            ev_ref, ea_ref = ref(X)
            author_loss.get_loss(ev_ref, ea_ref, y, 10, K, 50, 0.7, torch.device("cpu")).backward()
        except RuntimeError:
            return   # author's in-place discount breaks autograd in this torch version; ours is checked above
        torch.testing.assert_close(g_ours, ref.EvidenceCollectors[0].net[0].weight.grad, rtol=1e-4, atol=1e-6)


@unittest.skipUnless((EXT / "TMUR" / "src" / "release" / "main.py").exists(), "author TMUR repo not available")
class TestTMUR(unittest.TestCase):
    def test_schedules_match_author(self):
        from src.models.evidential.tmur import TMUR
        sys.path.insert(0, str(EXT / "TMUR" / "src"))
        try:
            from release.config import get_tmur_config
            from release.main import router_temperature
            import release.main as author_main
        finally:
            sys.path.pop(0)
        cfg = get_tmur_config("HandWritten")
        ours = TMUR(DIMS, K, beta=cfg.beta, gamma=cfg.gamma, schedule_epochs=cfg.epochs)
        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
        ref_sched = author_main.create_scheduler(opt, cfg)
        for e in range(1, cfg.epochs + 1):
            ours.on_epoch_start(e)
            self.assertAlmostEqual(ours.net.router_temperature, router_temperature(e - 1, cfg), places=9)
            self.assertAlmostEqual(ours.lr_lambda(e - 1), ref_sched.lr_lambdas[0](e - 1), places=12)

    def test_tmur_trains(self):
        from src.models.evidential.tmur import TMUR
        views, y = _toy()
        tr, va = np.arange(200), np.arange(200, 300)
        dev = torch.device("cpu")
        m = TMUR(DIMS, K, beta=0.1, gamma=0.0, schedule_epochs=30, unified_dim=16, expert_hidden_dim=16,
                 router_hidden_dim=16, num_attention_heads=2)
        fit(m, [v[tr] for v in views], y[tr], [v[va] for v in views], y[va], seed=0, device=dev,
            lr=1e-2, weight_decay=0, max_epochs=30, patience=10)
        out = predict(m, [v[va] for v in views], dev)
        self.assertEqual(out["per_view_raw"].shape[0], len(DIMS))
        self.assertGreater((out["probs"].argmax(1) == y[va]).mean(), 0.6)


def _toy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, K, n)
    views = [(rng.normal(size=(n, d)) + y[:, None] * 0.8).astype(np.float32) for d in DIMS]
    return views, y


class TestTraining(unittest.TestCase):
    def test_fit_early_stopping_and_learning(self):
        views, y = _toy()
        tr, va = np.arange(200), np.arange(200, 300)
        dev = torch.device("cpu")
        for model in (TMC(DIMS, K, hidden_layers=1, width=16), RCML(DIMS, K, hidden_layers=1, width=16)):
            res = fit(model, [v[tr] for v in views], y[tr], [v[va] for v in views], y[va], seed=0,
                      device=dev, lr=1e-2, weight_decay=0.0, max_epochs=60, patience=5)
            self.assertLessEqual(res.best_epoch, res.epochs_run)
            out = predict(model, [v[va] for v in views], dev)
            np.testing.assert_allclose(out["probs"].sum(1), 1, rtol=1e-5)
            self.assertTrue(np.all((out["uncertainty"] > 0) & (out["uncertainty"] <= 1)))
            self.assertGreater((out["probs"].argmax(1) == y[va]).mean(), 0.6)

    def test_seed_reproducible(self):
        views, y = _toy()
        dev = torch.device("cpu")
        outs = []
        for _ in range(2):
            m = TMC(DIMS, K)
            fit(m, views, y, None, None, seed=3, device=dev, lr=1e-2, weight_decay=0, max_epochs=5, patience=None)
            outs.append(predict(m, views, dev)["probs"])
        np.testing.assert_array_equal(outs[0], outs[1])

    def test_p4_aux(self):
        views, y = _toy()
        tr, va = np.arange(200), np.arange(200, 300)
        dev = torch.device("cpu")
        m, _ = train_p4_aux([v[tr] for v in views], y[tr], [v[va] for v in views], y[va], device=dev,
                            max_epochs=20, patience=5)
        preds = per_view_predictions(m, [v[va] for v in views], dev)
        self.assertEqual(preds.shape, (100, len(DIMS)))
        with self.assertRaises(ValueError):
            train_p4_aux(views, y, views, y, device=dev, seed=1)
        self.assertIsInstance(m, PerViewCE)


class TestETMCAndBaselines(unittest.TestCase):
    def test_etmc_trains(self):
        from src.models.evidential.etmc import ETMC
        views, y = _toy()
        tr, va = np.arange(200), np.arange(200, 300)
        dev = torch.device("cpu")
        m = ETMC(DIMS, K, hidden_layers=1, width=16)
        fit(m, [v[tr] for v in views], y[tr], [v[va] for v in views], y[va], seed=0, device=dev,
            lr=1e-2, weight_decay=0, max_epochs=60, patience=5)
        out = predict(m, [v[va] for v in views], dev)
        self.assertEqual(out["per_view_raw"].shape[0], len(DIMS))   # pseudo-view not exposed
        self.assertGreater((out["probs"].argmax(1) == y[va]).mean(), 0.6)

    def test_temperature_recovers_known_T(self):
        from src.models.baselines.softmax_baselines import fit_shared_temperature, softmax
        rng = np.random.default_rng(0)
        n, true_T = 4000, 2.5
        z = rng.normal(scale=3.0, size=(n, K))
        p = softmax(z, true_T)
        y = np.array([rng.choice(K, p=pi) for pi in p])
        T = fit_shared_temperature(z[None], y)      # one "view"
        self.assertAlmostEqual(T, true_T, delta=0.25)

    def test_per_view_temperature_positive(self):
        from src.models.baselines.softmax_baselines import fit_per_view_temperature
        rng = np.random.default_rng(1)
        z = rng.normal(size=(3, 500, K)) * np.array([1.0, 4.0, 0.5])[:, None, None]
        y = rng.integers(0, K, 500)
        T = fit_per_view_temperature(z, y)
        self.assertEqual(T.shape, (3,))
        self.assertTrue(np.all(T > 0))

    def test_conformal_coverage(self):
        from src.models.baselines.softmax_baselines import conformal_sets, conformal_threshold, softmax
        rng = np.random.default_rng(2)
        n = 6000
        z = rng.normal(scale=2.0, size=(n, K))
        p = softmax(z)
        y = np.array([rng.choice(K, p=pi) for pi in p])
        q = conformal_threshold(p[:3000], y[:3000], alpha=0.10)
        sets = conformal_sets(p[3000:], q)
        cov = sets[np.arange(3000), y[3000:]].mean()
        self.assertGreaterEqual(cov, 0.88)
        self.assertLess(cov, 0.93)

    def test_disagreement_scores(self):
        from src.models.baselines.softmax_baselines import disagreement_scores
        same = np.tile(np.array([[[0.7, 0.1, 0.1, 0.1]]]), (3, 1, 1))
        diff = np.array([[[1, 0, 0, 0]], [[0, 1, 0, 0]], [[0, 0, 1, 0]]], dtype=float)
        s, d = disagreement_scores(same), disagreement_scores(diff)
        self.assertAlmostEqual(float(s["jsd"][0]), 0.0, places=6)
        self.assertAlmostEqual(float(s["pairwise_disagreement"][0]), 0.0)
        self.assertAlmostEqual(float(d["pairwise_disagreement"][0]), 1.0)
        self.assertAlmostEqual(float(d["jsd"][0]), np.log(3), places=6)


if __name__ == "__main__":
    unittest.main()
