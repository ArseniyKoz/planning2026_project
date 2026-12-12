import math
import unittest
from unittest.mock import patch

import numpy as np

from mpcbench.collision.statistics import interval, navigation_summary, paired_difference, rate_interval, summarize


def replay_row(method, group, repeat=1, *, gap_ms=2., outcome="certified_gap", **fields):
    row = dict(method=method, scenario=group, group=group, repeat=repeat, source="synthetic", family="family",
               interaction="crossing", exposure="isolated", outcome=outcome, error=None,
               first_gap_ms=gap_ms, first_feasible_ms=gap_ms, total_ms=10., checker_ms=1.,
               case_status="witnessed_feasible", U=0. if gap_ms is not None else None,
               miss_between_nodes=False, miss_feasible_deadline=gap_ms is None, miss_gap_deadline=gap_ms is None)
    row.update(fields)
    return row


def overall(rows, method):
    return next(row for row in summarize(rows) if row["scope"] == "all" and row["method"] == method)


class CollisionStatisticsTests(unittest.TestCase):
    def test_certified_by_deadline_counts_only_timely_error_free_attempts(self):
        for timings, expected in (([10., 110., 110.], 1), ([105., 105., 10.], 0), ([100., 110., 10.], 1)):
            with self.subTest(timings=timings):
                rows = []
                for i, time in enumerate(timings):
                    rows.append(replay_row("full-soc", str(i)))
                    rows.append(replay_row("candidate", str(i), gap_ms=time, miss_gap_deadline=time > 100,
                                           error="late failure" if i == 2 else None,
                                           outcome="error" if i == 2 else "certified_gap"))
                summary = overall(rows, "candidate")
                self.assertEqual(summary["at_gap"], 2)
                self.assertEqual(summary["certified_by_deadline"], expected)

    def test_paired_difference_covers_rare_discordance(self):
        bounds = paired_difference([0] * 19 + [1], False)
        self.assertLess(bounds["delta_ci_low"], 0.)
        self.assertGreater(bounds["delta_ci_high"], .05)

        # Enumerate a population with a 2.5% win and a 3% loss probability.
        n, p_win, p_loss = 20, .025, .03
        covered = 0.
        for wins in range(n + 1):
            for losses in range(n - wins + 1):
                ties = n - wins - losses
                limits = paired_difference([1] * wins + [-1] * losses + [0] * ties, False)
                if limits["delta_ci_low"] <= p_win - p_loss <= limits["delta_ci_high"]:
                    covered += (math.comb(n, wins) * math.comb(n - wins, losses)
                                * p_win**wins * p_loss**losses * (1 - p_win - p_loss)**ties)
        self.assertGreaterEqual(covered, .95)

    def test_tied_distinct_methods_and_self_comparison(self):
        for n in (1, 23):
            with self.subTest(n=n):
                bounds = paired_difference([0] * n, False)
                radius = 1 - (.05 / 4)**(1 / n)
                self.assertAlmostEqual(bounds["delta_ci_low"], -radius)
                self.assertAlmostEqual(bounds["delta_ci_high"], radius)
                self.assertEqual(paired_difference([0] * n, True),
                                 dict(paired_wins=0, paired_losses=0, paired_ties=n, delta_ci_low=0., delta_ci_high=0.))
        self.assertEqual(rate_interval([1]*3, ["one", "two", "two"])[1], 1.)
        self.assertEqual(rate_interval([0]*3, ["one", "two", "two"])[0], 0.)

    def test_all_repeats_and_fixed_source_weights(self):
        rows = []
        for i in range(6):
            source = "acme" if i == 0 else "navground"
            for repeat in (1, 2):
                for method in ("full-soc", "candidate"):
                    failed = (method == "full-soc" and i == 0 and repeat == 2)
                    rows.append(replay_row(method, str(i), repeat, source=source,
                                           gap_ms=None if failed else 2., outcome="no_candidate" if failed else "certified_gap"))
        row = overall(rows, "candidate")
        self.assertEqual((row["scenes"], row["trials"], row["paired_trials"], row["paired_scenes"]), (6, 12, 11, 6))
        self.assertEqual((row["paired_wins"], row["paired_losses"], row["paired_ties"]), (1, 0, 5))
        self.assertEqual(row["paired_success_delta"], 1 / 6)
        self.assertLess(row["delta_ci_low"], 0.)
        ref = overall(rows, "full-soc")
        self.assertEqual(ref["scene_gap_success_fraction"], 5 / 6)
        self.assertEqual((ref["delta_ci_low"], ref["delta_ci_high"]), (0., 0.))

    def test_conditional_timings_and_post_certificate_errors(self):
        rows = [replay_row("full-soc", "a", repeat) for repeat in (1, 2, 3)]
        rows.extend([replay_row("candidate", "a", 1, gap_ms=.2, total_ms=2.),
                     replay_row("candidate", "a", 2, gap_ms=90., total_ms=100., outcome="error", error="failed later"),
                     replay_row("candidate", "a", 3, gap_ms=None, total_ms=80., outcome="no_candidate")])
        row = overall(rows, "candidate")
        self.assertEqual((row["scene_gap_success_fraction"], row["paired_trials"], row["median_paired_gap_speedup"]), (0., 1, 10.))
        self.assertEqual((row["feasible"], row["at_gap"], row["p95_first_gap_ms"], row["p95_first_feasible_ms"]), (1, 1, .2, .2))
        self.assertEqual((row["errors"], row["errors_after_feasible"], row["errors_after_gap"], row["p50_total_ms"]), (1, 1, 1, 80.))
        self.assertIsNone(rows[-2]["paired_gap_speedup"])

    def test_median_preserves_factorial_cells_and_is_reproducible_in_batches(self):
        def experiment(source):
            rows = []
            for group in range(8):
                cell = group // 4
                rows.extend([replay_row("full-soc", str(group), source=source, design_cell=cell, gap_ms=1. + cell),
                             replay_row("candidate", str(group), source=source, design_cell=cell, gap_ms=1.)])
            return rows

        # Repeated values in each fixed simulated cell give the same median in every resample.
        sim = overall(experiment("navground"), "candidate")
        self.assertEqual(sim["median_paired_gap_speedup"], 1.5)
        self.assertEqual((sim["speedup_ci_low"], sim["speedup_ci_high"]), (None, None))
        acme = overall(experiment("acme"), "candidate")
        self.assertEqual((acme["speedup_ci_low"], acme["speedup_ci_high"]), (1., 2.))
        values, strata = list(range(21)), [i % 3 for i in range(21)]
        expected = interval(values, strata, np.median)
        with patch("mpcbench.collision.statistics._BATCH_ELEMENTS", 21 * 17):
            self.assertEqual(interval(values, strata, np.median), expected)
        self.assertEqual(interval([1, 2, 3, 4, 5], ["only"] * 5, np.median), (None, None))
        self.assertEqual(interval(values, [0] * 20 + [1], np.median), (None, None))

    def test_missing_and_duplicate_runs_cannot_change_denominators(self):
        rows = [replay_row("full-soc", "a", i) for i in (1, 2)] + [replay_row("candidate", "a")]
        with self.assertRaisesRegex(ValueError, "incomplete pairing"):
            summarize(rows)
        with self.assertRaisesRegex(ValueError, "duplicate collision run"):
            summarize(rows + [rows[-1]])
        with self.assertRaisesRegex(ValueError, "incomplete full-soc repeat grid"):
            summarize(rows[:2] + [replay_row("full-soc", "b")])

    def test_navigation_counts_nonterminal_errors_and_legacy_rows(self):
        def episode(method, group, outcome, **fields):
            return dict(method=method, group=group, repeat=1, source="acme", family="bonn", outcome=outcome, **fields)

        episodes = [episode("full-soc", group, "complete") for group in ("a", "b")]
        episodes += [episode("candidate", "a", "complete", method_errors=2), episode("candidate", "b", "method_error")]
        row = next(r for r in navigation_summary(episodes) if r["method"] == "candidate")
        self.assertEqual((row["completed"], row["errors"], row["method_error_stops"]), (1, 3, 1))
        self.assertEqual((row["paired_wins"], row["paired_losses"], row["paired_ties"]), (0, 1, 1))
        self.assertEqual(row["paired_completion_delta"], -.5)
        self.assertGreater(row["delta_ci_high"], 0.)
