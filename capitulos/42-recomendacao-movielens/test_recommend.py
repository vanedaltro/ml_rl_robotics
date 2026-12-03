import unittest
import numpy as np
from recommend import assess, fit_bpr, item_knn, make_train, metrics, time_split, top_k


class RecommendationTests(unittest.TestCase):
    def test_same_timestamp_never_crosses_cutoff(self):
        rows = np.array([[1, 2, 5, 3], [1, 3, 5, 1], [2, 3, 5, 3], [2, 1, 4, 2]])
        train, test, cutoff = time_split(rows, 0.5)
        self.assertEqual(cutoff, 3)
        self.assertTrue(np.all(train[:, 3] < cutoff))
        self.assertTrue(np.all(test[:, 3] >= cutoff))
        self.assertEqual(len(train) + len(test), 4)

    def test_train_mask_includes_low_ratings(self):
        _, _, seen, pos = make_train(np.array([[2, 3, 1, 8], [2, 5, 4, 8]]))
        np.testing.assert_array_equal(seen, [[True, True]])
        np.testing.assert_array_equal(pos, [[False, True]])

    def test_top_k_deterministic_ties_and_exclusion(self):
        s = np.array([100., 1., 1., 1.])
        pop = np.array([0, 2, 3, 3])
        np.testing.assert_array_equal(top_k(s, np.array([1, 0, 0, 0], dtype=bool), pop, 2), [2, 3])

    def test_ndcg_prefers_earlier_hits_and_unknown_counts(self):
        rec_a, ndcg_a = metrics(np.array([2, 5]), {2}, 2, k=2)
        rec_b, ndcg_b = metrics(np.array([5, 2]), {2}, 2, k=2)
        self.assertEqual(rec_a, rec_b)
        self.assertEqual(rec_a, 0.5)
        self.assertGreater(ndcg_a, ndcg_b)
        self.assertLess(ndcg_a, 1.)
        self.assertEqual(metrics(np.array([5]), set(), 2, k=2), (0., 0.))

    def test_knn_ranks_shared_positive_profile(self):
        pos = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]], dtype=bool)
        scores = item_knn(pos, neighbors=2)
        self.assertGreater(scores[0, 1], scores[0, 2])
        self.assertEqual(scores[0, 0], 0.)

    def test_cold_user_coverage_and_popular_fallback(self):
        train = np.array([[1, 10, 5, 1], [1, 20, 4, 1], [2, 10, 5, 1]])
        test = np.array([[3, 10, 5, 2], [3, 30, 5, 2], [4, 40, 5, 2], [5, 10, 1, 2]])
        u, i, seen, pos = make_train(train)
        pop = pos.sum(axis=0)
        cold = assess(test, u, i, seen, pos, pop, item_knn(pos), {7: np.zeros_like(pos, dtype=float)}, k=1)["cold"]
        self.assertEqual(cold["counts"]["test_users"], 3)
        self.assertEqual(cold["counts"]["users_with_positive"], 2)
        self.assertEqual(cold["counts"]["users_with_rankable_positive"], 1)
        self.assertEqual(cold["counts"]["positives_outside_catalog"], 2)
        self.assertAlmostEqual(cold["counts"]["target_coverage"], 1/3)
        values = [v["all_positive"] for v in cold["metrics"].values()]
        self.assertTrue(all(v == values[0] for v in values))
        self.assertEqual(values[0]["recall"], 0.25)

    def test_bpr_learns_a_positive_and_runs_deterministically(self):
        pos = np.array([[1, 0], [0, 1]], dtype=bool)
        a = fit_bpr(pos, pos, seed=7, epochs=16, batch=2)
        b = fit_bpr(pos, pos, seed=7, epochs=16, batch=2)
        np.testing.assert_array_equal(a, b)
        self.assertGreater(a[0, 0], a[0, 1])
        self.assertGreater(a[1, 1], a[1, 0])


if __name__ == "__main__":
    unittest.main()
