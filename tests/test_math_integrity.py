# -*- coding: utf-8 -*-
"""Numerical counterexamples for previously incorrect learning examples."""
import unittest
import numpy as np
from test_regressions import chapter_model


class IntegrityTests(unittest.TestCase):
    def test_iis_zero_observed_positive_support_feature(self):
        MaxEnt = chapter_model("ch06-logistic-maxent").MaxEnt
        # The event x=1,y=0 never occurs, but initial model gives it p=1/2.
        X = [[0], [0], [1], [1]]
        y = [0, 1, 1, 1]
        features = [lambda x, c: float(x[0] == 1 and c == 0),
                    lambda x, c: 0.0]
        model = MaxEnt(solver="iis", tol=1e-8, max_iter=20).fit(X, y, features)
        probs = model.predict_proba([[0], [1]])
        self.assertLess(probs[1, 0], 3e-8)
        self.assertAlmostEqual(probs[0, 0], 0.5)
        self.assertLess(model.w_[0], 0)
        self.assertEqual(model.w_[1], 0)
        self.assertTrue(model.iis_converged_)
        self.assertTrue(np.all(np.diff(model.loglik_history_) >= -1e-10))
        np.testing.assert_allclose(probs.sum(axis=1), 1)

    def test_iis_large_feature_sum_does_not_overflow(self):
        MaxEnt = chapter_model("ch06-logistic-maxent").MaxEnt
        # Fifty active indicator features used to make exp(30*Fsharp) overflow.
        features = [lambda x, c: float(c == 1) for _ in range(50)]
        model = MaxEnt(solver="iis", tol=1e-8, max_iter=100).fit(
            [[0]] * 10, [0] * 2 + [1] * 8, features)
        self.assertAlmostEqual(model.predict_proba([[0]])[0, 1], 0.8, places=7)
        self.assertTrue(np.all(np.isfinite(model.w_)))
        self.assertTrue(np.all(np.diff(model.loglik_history_) >= -1e-10))

    def test_maxent_rejects_invalid_features_and_shapes(self):
        MaxEnt = chapter_model("ch06-logistic-maxent").MaxEnt
        for f in (lambda x, c: -1.0, lambda x, c: np.nan, lambda x, c: np.inf):
            with self.assertRaises(ValueError):
                MaxEnt(solver="iis").fit([[0], [1]], [0, 1], [f])
        with self.assertRaises(ValueError):
            MaxEnt().fit([[0], [1]], [0])
        with self.assertRaises(ValueError):
            MaxEnt().fit([[0], [1]], [0, 1], [])
        with self.assertRaises(ValueError):
            MaxEnt(solver="iis", tol=0)

    def test_svd_zero_rank_and_small_scale_preserve_orthogonality(self):
        SVD = chapter_model("ch15-svd").SVD
        for A in (np.array([[1., 1.], [2., 2.], [0., 0.]]),
                  1e-12 * np.array([[1., 1.], [2., 2.], [0., 0.]]),
                  np.zeros((3, 5)), np.zeros((5, 3))):
            k = min(A.shape)
            solver = SVD().fit(A)
            np.testing.assert_allclose(solver.U_.T @ solver.U_, np.eye(k), atol=1e-12)
            np.testing.assert_allclose(solver.Vt_ @ solver.V_, np.eye(k), atol=1e-12)
            scale = max(float(np.max(np.abs(A))), 1e-15)
            np.testing.assert_allclose(solver.reconstruct()/scale, A/scale, atol=1e-12)
            np.testing.assert_allclose(solver.S_/scale,
                                       np.linalg.svd(A/scale, compute_uv=False), atol=1e-12)
            self.assertTrue(np.all(np.diff(solver.S_) <= 0))

    def test_svd_truncation_matches_reference_and_checks_invalid_rank(self):
        SVD = chapter_model("ch15-svd").SVD
        rng = np.random.RandomState(5)
        A = rng.normal(size=(30, 3)) @ rng.normal(size=(3, 15))
        solver = SVD(n_iter=30, tol=1e-10).fit(A, k=3)
        np.testing.assert_allclose(solver.reconstruct(), A, atol=1e-10)
        np.testing.assert_allclose(solver.U_.T @ solver.U_, np.eye(3), atol=1e-10)
        np.testing.assert_allclose(solver.Vt_ @ solver.V_, np.eye(3), atol=1e-10)
        spectrum = np.geomspace(10, .01, 20)
        A2 = np.diag(spectrum)
        trunc = SVD(n_iter=80).fit(A2, k=2)
        np.testing.assert_allclose(trunc.S_, spectrum[:2], atol=1e-8)
        self.assertAlmostEqual(np.linalg.norm(A2-trunc.reconstruct()), np.linalg.norm(spectrum[2:]), places=7)
        with self.assertRaises(ValueError):
            SVD().fit(A2, k=21)
        with self.assertRaises(ValueError):
            trunc.reconstruct(k=-1)
        with self.assertRaises(ValueError):
            SVD().fit([[np.nan]])

    def test_cart_mixed_feature_types_and_numeric_order(self):
        CART = chapter_model("ch05-decision-tree").CARTClassifier
        model = CART(categorical=[True, False], max_depth=1).fit(
            [["a", 1], ["a", 2], ["a", 10], ["a", 11]], [0, 0, 1, 1])
        self.assertEqual(model.root_.feat, 1)
        self.assertAlmostEqual(model.root_.thr, 6.0)
        np.testing.assert_array_equal(model.predict([["a", 3], ["b", 9]]), [0, 1])
        with self.assertRaises(ValueError):
            CART(categorical=[True, False]).fit([["a", np.inf], ["b", 1]], [0, 1])

    def test_c45_eps_compares_gain_ratio_not_gain(self):
        C45 = chapter_model("ch05-decision-tree").C45Tree
        X, y = [[0], [1], [2], [3]], [0, 0, 1, 1]
        # Information gain = 1, split entropy = 2, gain ratio = 0.5.
        model = C45(eps=.75).fit(X, y)
        self.assertIsNotNone(model.root_.leaf)
        model = C45(eps=.25).fit(X, y)
        self.assertIsNone(model.root_.leaf)
        np.testing.assert_array_equal(model.predict(X), y)

    def test_mh_rejects_all_nonfinite_proposed_densities(self):
        MH = chapter_model("ch19-mcmc").MetropolisHastings
        for invalid in (np.nan, np.inf, -np.inf):
            # Uniform density in a small interval; invalid outside.
            model = MH().fit(lambda x: 0.0 if abs(x[0]) <= .25 else invalid, init=[0])
            samples = model.sample(100, burn_in=10, thin=2)
            self.assertEqual(samples.shape, (100, 1))
            self.assertTrue(np.all(np.abs(samples) <= .25))
            self.assertTrue(0 < model.accept_rate_ < .5)
            with self.assertRaises(ValueError):
                MH().fit(lambda x: invalid, init=[0])
        with self.assertRaises(ValueError):
            MH(proposal_std=0)
        with self.assertRaises(ValueError):
            model.sample(0)
        with self.assertRaises(ValueError):
            model.sample(2, thin=0)

    def test_mh_normal_sample_moments_are_reasonable(self):
        MH = chapter_model("ch19-mcmc").MetropolisHastings
        model = MH().fit(lambda x: -.5 * x[0] ** 2, init=[0])
        sample = model.sample(6000, burn_in=1000)
        self.assertLess(abs(sample.mean()), .10)
        self.assertLess(abs(sample.var() - 1.0), .15)
        self.assertTrue(.60 < model.accept_rate_ < .80)


if __name__ == "__main__":
    unittest.main()
