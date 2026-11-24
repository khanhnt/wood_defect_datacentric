"""Small exhaustive checks for Step 12; no file writes."""

import itertools
import math
import unittest

import numpy as np
from scipy.stats import beta

from analysis.revision.step12_clean_set_size import (
    finite_batch_minimum_n,
    pac_minimum_n,
    revision,
    strict_predictive_tail,
    theory,
)


class CleanSetSizeTests(unittest.TestCase):
    def test_latent_beta_orientation_and_strict_pac_identity(self):
        for n in (10,59,75,299,996):
            for alpha in (.01,.02,.05):
                r=theory(n,75,0,alpha)
                self.assertAlmostEqual(r["theory_p_exceed_alpha"],(1-alpha)**n)
                self.assertAlmostEqual(r["theory_p_exceed_alpha"],beta.cdf(1-alpha,n,1))

    def test_minimum_pac_sample_sizes(self):
        for alpha,expected in [(.01,299),(.02,149),(.05,59)]:
            n=pac_minimum_n(alpha)
            self.assertEqual(n,expected)
            self.assertLessEqual((1-alpha)**n,.05)
            self.assertGreater((1-alpha)**(n-1),.05)

    def test_finite_batch_minima_are_distinct(self):
        expected={996:[347,160,60],75:[1425,259,82]}
        for m,values in expected.items():
            for alpha,n_expected in zip((.01,.02,.05),values):
                n=finite_batch_minimum_n(m,alpha)
                self.assertEqual(n,n_expected)
                self.assertLessEqual(strict_predictive_tail(n,m,alpha),.05)
                self.assertGreater(strict_predictive_tail(n-1,m,alpha),.05)

    def test_strict_predictive_product_matches_beta_binomial(self):
        for m in (2,75,996):
            for n in (2,25,75,299):
                for alpha in (.01,.02,.05):
                    self.assertAlmostEqual(theory(n,m,0,alpha)["theory_realised_p_exceed_alpha"],
                                           strict_predictive_tail(n,m,alpha),places=10)

    def test_small_exhaustive_ranks_match_predictive_tail(self):
        scores=np.array([.1,.2,.3,.4],dtype=np.float32).astype(float)
        for epsilon in (0,.5):
            results=[]
            for indices in itertools.combinations(range(4),2):
                heldout=sorted(set(range(4))-set(indices))
                t=revision.select_maxima(scores[list(indices)],epsilon,"exact")["threshold"]
                results.append(np.count_nonzero(scores[heldout]>=t))
            for alpha in (.01,.5):
                expected=theory(2,2,epsilon,alpha)
                self.assertAlmostEqual(np.mean(results)/2,expected["theory_mean"])
                self.assertAlmostEqual(np.mean(np.array(results)/2>alpha),expected["theory_realised_p_exceed_alpha"])

    def test_vn_latent_pac_is_not_finite_batch_tail(self):
        r=theory(75,75,0,.05)
        self.assertLess(r["theory_p_exceed_alpha"],.05)
        self.assertGreater(r["theory_realised_p_exceed_alpha"],.05)


if __name__=="__main__":
    unittest.main()
