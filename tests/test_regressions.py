import importlib.util
import io
from pathlib import Path
import tempfile
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import unittest
from unittest.mock import patch

import numpy as np

from common import datasets


ROOT = Path(__file__).resolve().parents[1]


def chapter_model(chapter):
    path = ROOT / chapter / "model.py"
    spec = importlib.util.spec_from_file_location(chapter, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ModelTests(unittest.TestCase):
    def test_original_synthetic_data_is_deterministic_and_graph_is_valid(self):
        from common.synthetic import synthetic_documents, synthetic_network
        docs, labels = synthetic_documents()
        again, again_labels = synthetic_documents()
        self.assertEqual(docs, again)
        np.testing.assert_array_equal(labels, again_labels)
        self.assertEqual(len(docs), 54)
        self.assertTrue(all(len(doc.split()) == 36 for doc in docs))
        np.testing.assert_array_equal(np.bincount(labels), [18, 18, 18])
        A = synthetic_network()
        np.testing.assert_array_equal(A, A.T)
        np.testing.assert_array_equal(np.diag(A), np.zeros(12))
        self.assertEqual(A.sum(), 50)


    def test_perceptron_primal_dual_boundaries_and_book_case(self):
        module = chapter_model("ch02-perceptron")
        X = np.array([[3., 3.], [4., 3.], [1., 1.]])
        y = [1, 1, -1]
        for cls in (module.Perceptron, module.DualPerceptron):
            model = cls().fit(X, y, shuffle=False)
            np.testing.assert_array_equal(model.predict(X), y)
            np.testing.assert_allclose(model.w, [1., 1.])
            self.assertAlmostEqual(model.b, -3.)
            np.testing.assert_array_equal(model.predict([[1.5, 1.5]]), [1])
            self.assertEqual(model.errors_[-1], 0)
            contradictory = cls(max_iter=5).fit([[1.], [1.]], [1, -1], shuffle=False)
            self.assertEqual(len(contradictory.errors_), 5)
            self.assertGreater(contradictory.errors_[-1], 0)


    def test_kd_tree_matches_brute_force_with_ties_and_multiple_neighbors(self):
        tree = chapter_model("ch03-knn").KDTree()
        rng = np.random.RandomState(42)
        X = rng.randint(-4, 5, (50, 3))
        X[1] = X[0]
        tree.fit(X)
        for x in list(X[:4]) + list(rng.randint(-8, 9, (10, 3))):
            expected = sorted((float(np.linalg.norm(row - x)), i)
                              for i, row in enumerate(X))
            for k in (1, 4, 20, 50, 55):
                self.assertEqual(tree.query(x, k), expected[:k])

    def test_knn_chebyshev_distance(self):
        knn = chapter_model("ch03-knn").KNN(k=1, p=np.inf)
        knn.fit([[2, 0], [1.8, 1.8]], ["euclidean", "chebyshev"])
        self.assertEqual(knn.predict([[0, 0]])[0], "chebyshev")

    def test_unsmoothed_bayes_uses_priors_when_evidence_is_impossible(self):
        models = (
            chapter_model("ch04a-naive-bayes").NaiveBayes(likelihood="multinomial"),
            chapter_model("ch04b-bayes-estimation").BayesNaiveBayes(lam=0),
        )
        for model in models:
            model.fit([["a", "x"], ["a", "x"], ["b", "y"]], [0, 0, 1])
            np.testing.assert_allclose(model.predict_proba([["a", "y"], ["b", "y"]]),
                                       [[2 / 3, 1 / 3], [0, 1]])
            np.testing.assert_array_equal(model.predict([["a", "y"]]), [0])

    def test_tree_label_encoding_and_unseen_category(self):
        module = chapter_model("ch05-decision-tree")
        for tree in (module.ID3Tree(), module.C45Tree()):
            tree.fit([["rare"], ["seen"], ["seen"]], ["a", "z", "z"])
            np.testing.assert_array_equal(tree.predict([["rare"], ["new"]]), ["a", "z"])
        classifier = module.CARTClassifier(categorical=[True])
        classifier.fit([["x"], ["x"], ["x"]], [-30, 7, 7])
        np.testing.assert_array_equal(classifier.predict([["x"]]), [7])
        regressor = module.CARTRegressor().fit([[2], [2]], [1, 4])
        np.testing.assert_allclose(regressor.predict([[2]]), [2.5])

    def test_maxent_bfgs_reaches_known_bernoulli_optimum(self):
        MaxEnt = chapter_model("ch06-logistic-maxent").MaxEnt
        labels = [0] * 9 + [1]
        features = [lambda x, current: 0.1 * (current == 1)]
        model = MaxEnt(max_iter=8).fit([[0]] * len(labels), labels, features)
        self.assertAlmostEqual(model.predict_proba([[0]])[0, 1], 0.1, places=6)
        self.assertTrue(np.all(np.diff(model.loglik_history_) >= -1e-12))

    def test_svm_retries_unusable_pairs_and_satisfies_margin_conditions(self):
        SVM = chapter_model("ch07-svm").SVM
        X = [[-5, 7], [1, 3], [-1, -6], [-8, 0]]
        y = np.array([-1, 1, -1, -1])
        model = SVM(C=10, tol=1e-5).fit(X, y)
        margins = y * model.decision_function(X)
        np.testing.assert_array_equal(model.predict(X), y)
        self.assertAlmostEqual(np.dot(model.alpha_, y), 0.0)
        self.assertTrue(np.all(margins >= 1 - 2e-5))
        np.testing.assert_allclose(margins[model.alpha_ > 0], 1.0, atol=2e-5)

    def test_svm_uses_box_boundary_for_duplicate_points_with_opposite_labels(self):
        SVM = chapter_model("ch07-svm").SVM
        for kernel in ("linear", "rbf"):
            model = SVM(kernel=kernel, C=1e-8).fit([[1], [1]], [-1, 1])
            np.testing.assert_array_equal(model.alpha_, [1e-8, 1e-8])
            np.testing.assert_array_equal(model.predict([[1]]), [1])
            self.assertEqual(len(model.support_vectors_), 2)

    def test_adaboost_keeps_a_perfect_stump(self):
        ada = chapter_model("ch08-boosting").AdaBoost()
        for X, y in (([[0], [1]], [-1, 1]), ([[5], [5]], [-1, -1])):
            ada.fit(X, y)
            np.testing.assert_array_equal(ada.predict(X), y)
            np.testing.assert_array_equal(ada.staged_predict(X)[-1], y)
            self.assertEqual(len(ada.estimators_), 1)
            self.assertEqual(ada.errs_[0], 0.0)

    def test_hmm_log_likelihood_and_path_survive_probability_underflow(self):
        HMM = chapter_model("ch10-hmm").HMM
        model = HMM([[0.2, 0.8], [0.2, 0.8]],
                    [[0.1, 0.9], [0.3, 0.7]], [0.2, 0.8])
        short = [0, 1]
        _, _, scales = model.forward(short)
        np.testing.assert_allclose(model.backward(short, scales),
                                   model.backward_raw(short) / np.cumprod(scales[::-1])[::-1, None])
        obs = [0] * 1500
        self.assertEqual(model.forward(obs)[0], 0.0)
        self.assertEqual(model.predict(obs), [1] * len(obs))
        model.fit(iter([obs]), n_iter=2)
        self.assertAlmostEqual(model.loglik_history_[0], len(obs) * np.log(0.26))
        self.assertGreater(model.loglik_history_[1], model.loglik_history_[0])

    def test_hmm_without_observed_transitions_or_state_visits(self):
        HMM = chapter_model("ch10-hmm").HMM
        model = HMM(np.eye(2), [[0.5, 0.5], [0.25, 0.75]], [1, 0])
        model.fit([[0], [0]], n_iter=2)
        np.testing.assert_array_equal(model.A, np.eye(2))
        np.testing.assert_allclose(model.B, [[1, 0], [0.25, 0.75]])
        _, _, scales = model.forward([1])
        with self.assertRaises(ValueError):
            model.backward([1], scales)

    def test_crf_partition_function_is_scalar_and_normalized(self):
        CRF = chapter_model("ch11-crf").LinearChainCRF
        features = [lambda prev, cur, x, i: float(cur == 1)]
        model = CRF(max_iter=0).fit([[0, 0]], [[0, 1]], features)
        self.assertAlmostEqual(model.logZ([0, 0]), np.log(4))
        self.assertAlmostEqual(model.log_prob([0, 0], [0, 1]), -np.log(4))

    def test_crf_lbfgs_reaches_known_bernoulli_optimum(self):
        CRF = chapter_model("ch11-crf").LinearChainCRF
        labels = [[0]] * 9 + [[1]]
        features = [lambda prev, cur, x, i: 0.1 * (cur == 1)]
        model = CRF(max_iter=8).fit([[0]] * len(labels), labels, features)
        self.assertAlmostEqual(np.exp(model.log_prob([0], [1])), 0.1, places=6)
        self.assertTrue(np.all(np.diff(model.loglik_history_) >= -1e-12))

    def test_kmeans_duplicate_rows_and_final_labels(self):
        KMeans = chapter_model("ch14-clustering").KMeans
        X = np.ones((5, 2))
        model = KMeans(n_clusters=4).fit(X)
        np.testing.assert_array_equal(model.cluster_centers_, np.ones((4, 2)))
        np.testing.assert_array_equal(model.labels_, model.predict(X))
        X = np.arange(8).reshape(-1, 1)
        model = KMeans(n_clusters=3, n_iter=1).fit(X)
        np.testing.assert_array_equal(model.labels_, model.predict(X))

    def test_agnes_averages_euclidean_distances(self):
        agnes = chapter_model("ch14-clustering").Agnes().fit([[0], [1], [4]])
        self.assertEqual([merge[2] for merge in agnes.merge_history_], [1.0, 3.5])

    def test_pca_reports_zero_variance_for_constant_and_single_rows(self):
        PCA = chapter_model("ch16-pca").PCA
        for X in ([[3, 4]], [[3, 4], [3, 4], [3, 4]]):
            model = PCA().fit(X)
            np.testing.assert_array_equal(model.explained_variance_ratio_, [0, 0])
            np.testing.assert_allclose(model.inverse_transform(model.transform(X)), X)

    def test_lsa_reuses_training_idf_and_refits_vocabulary(self):
        lsa = chapter_model("ch17-lsa").LSA(n_topics=2)
        docs = ["apple apple grape", "apple pear", "grape"]
        lsa.fit(docs)
        np.testing.assert_allclose(lsa.transform(docs), lsa.transform(), atol=1e-12)
        np.testing.assert_allclose(lsa.transform(docs[:1]), lsa.transform(docs)[:1])
        lsa.fit(["delta epsilon", "delta"])
        self.assertEqual(lsa.vocab_, ["delta", "epsilon"])
        np.testing.assert_array_equal(lsa.transform(["apple"]), [[0, 0]])

    def test_lda_accepts_empty_documents_and_normalizes_distributions(self):
        LDA = chapter_model("ch20-lda").LDA
        model = LDA(n_topics=2, n_iter=6).fit([[], [0, 1, 0], [1, 2], []])
        np.testing.assert_allclose(model.topic_word_.sum(axis=1), [1, 1])
        np.testing.assert_allclose(model.doc_topic_[[0, 3]], [[0.5, 0.5], [0.5, 0.5]])
        self.assertTrue(np.isfinite(model.perplexity_history_).all())
        with self.assertRaises(ValueError):
            LDA().fit([[0, -1]])

    def test_pagerank_preserves_probability_at_dangling_nodes(self):
        damping = 0.85
        model = chapter_model("ch21-pagerank").PageRank(damping=damping)
        model.fit([[0, 1], [0, 0]])
        np.testing.assert_allclose(model.M_.sum(axis=1), [1, 1])
        np.testing.assert_allclose(model.predict(),
                                   np.array([1, 1 + damping]) / (2 + damping))
        model.fit(np.zeros((3, 3)))
        np.testing.assert_allclose(model.predict(), np.full(3, 1 / 3))


class DatasetTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        override = patch.object(datasets, "DATA_DIR", self.root)
        override.start()
        self.addCleanup(override.stop)

    @staticmethod
    def response(content, size):
        response = io.BytesIO(content)
        response.headers = {"Content-Length": str(size)}
        return response

    def test_failed_refresh_keeps_cache_and_removes_partial_file(self):
        name = "example/data"
        destination = datasets.data_path(name)
        destination.write_bytes(b"cache")
        with patch.object(datasets.urllib.request, "urlopen",
                          return_value=self.response(b"short", 10)) as urlopen:
            with self.assertRaises(IOError):
                datasets.download_and_cache("https://example.com/data", name, force=True)
            self.assertEqual(datasets.download_and_cache("https://example.com/data", name),
                             destination)
            self.assertEqual(urlopen.call_count, 1)
        self.assertEqual(destination.read_bytes(), b"cache")
        self.assertEqual(list(destination.parent.glob("*.part")), [])

    def test_concurrent_downloads_use_separate_temporary_files(self):
        barrier = Barrier(2)
        payload = b"complete"

        def open_response(*args, **kwargs):
            barrier.wait(timeout=5)
            return self.response(payload, len(payload))

        with patch.object(datasets.urllib.request, "urlopen", side_effect=open_response):
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(datasets.download_and_cache, "https://example.com/data",
                                    "example/data") for _ in range(2)]
                paths = [job.result() for job in jobs]
                self.assertEqual([p.read_bytes() for p in paths], [payload, payload])
        self.assertEqual(list(self.root.rglob("*.part")), [])
