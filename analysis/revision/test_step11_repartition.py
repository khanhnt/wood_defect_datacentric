"""Small exhaustive checks of Step 11 statistics, with no file writes."""

import itertools
import math
import unittest

import numpy as np
from scipy.stats import spearmanr

from analysis.revision.step11_repartition_check import (
    correlation_summary,
    evaluate_partition,
    exact_spearman_permutation,
    percentile,
)


class RepartitionTests(unittest.TestCase):
    def test_identity_rank_exact_two_sided_p(self):
        r = exact_spearman_permutation(range(7), range(7))
        self.assertEqual(r["rho"], 1)
        self.assertEqual(r["extreme_permutations"], 2)
        self.assertEqual(r["total_permutations"], 5040)
        self.assertEqual(r["p_two_sided_exact"], 2/5040)

    def test_average_ties_match_spearman(self):
        x, y = [1,1,2,3,4,4,5], [2,2,1,3,5,4,6]
        result = exact_spearman_permutation(x,y)
        self.assertAlmostEqual(result["rho"], spearmanr(x,y).statistic)
        self.assertEqual(result["total_permutations"], 5040)
        self.assertEqual(result["unique_x_values"], 5)

    def test_exhaustive_small_balanced_partition_matches_model_theory(self):
        scores = np.tile(np.array([.1,.2,.3,.4],dtype=np.float32).astype(float),(3,1))
        silence, rates = [], []
        for selected in itertools.combinations(range(4),2):
            second = sorted(set(range(4))-set(selected))
            r = evaluate_partition(scores,np.array(selected),np.array(second))["per_model",0]
            silence.append(r["counts"][0] == 0)
            rates.append(r["counts"][0]/2)
        self.assertEqual(np.mean(silence), .5)
        self.assertAlmostEqual(np.mean(rates), 1/3)

    def test_strict_shared_threshold_envelope_has_source_level_theory(self):
        scores = np.array([[.1,.3,.2,.4],[.2,.35,.1,.3],[.15,.25,.37,.33]],dtype=np.float32).astype(float)
        silence, rates = [], []
        for selected in itertools.combinations(range(4),2):
            second = sorted(set(range(4))-set(selected))
            r = evaluate_partition(scores,np.array(selected),np.array(second))["pooled",0]
            silence.append(r["envelope"][0] == 0)
            rates.append(r["envelope"][0]/2)
        self.assertEqual(np.mean(silence), .5)
        self.assertAlmostEqual(np.mean(rates), 1/3)

    def test_midrank_percentile_keeps_tie_interval(self):
        r = percentile(2,np.array([1,2,2,3]))
        self.assertEqual(r["percentile_midrank"],50)
        self.assertEqual(r["percentile_lower"],25)
        self.assertEqual(r["percentile_upper"],75)

    def test_independence_benchmark_does_not_erase_shared_failures(self):
        counts = np.array([[0]*21,[1]*21]*5)
        r = correlation_summary(counts)
        self.assertAlmostEqual(r["mean_pairwise_failure_correlation"],1)
        expected = sum(math.comb(21,k) for k in range(15,22))/2**21
        self.assertAlmostEqual(r["independent_marginal_benchmark_P_ge15"],expected)
        self.assertEqual(np.mean(np.count_nonzero(counts,axis=1)>=15),.5)


if __name__ == "__main__":
    unittest.main()
