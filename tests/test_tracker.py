import threading
import unittest

from spendguard.exceptions import BudgetExceededError
from spendguard.tracker import SpendTracker


class TestSpendTracker(unittest.TestCase):
    def test_starts_at_zero(self):
        t = SpendTracker(ceiling_usd=20.0)
        self.assertEqual(t.get_spent(), 0.0)
        self.assertEqual(t.get_reserved(), 0.0)

    def test_threshold_is_25_percent_of_ceiling(self):
        t = SpendTracker(ceiling_usd=20.0)
        self.assertEqual(t.get_threshold_usd(), 5.0)

    def test_blocks_when_estimate_exceeds_threshold(self):
        t = SpendTracker(ceiling_usd=20.0)
        t.check_and_reserve(1.0)  # 1 <= 5, fine
        with self.assertRaises(BudgetExceededError):
            t.check_and_reserve(10.0)  # 1 + 10 = 11 > 5

    def test_threshold_check_includes_prior_reservations(self):
        t = SpendTracker(ceiling_usd=20.0)
        t.check_and_reserve(4.0)
        with self.assertRaises(BudgetExceededError):
            t.check_and_reserve(2.0)  # 4 + 2 = 6 > 5, even though nothing committed yet

    def test_commit_moves_reserved_to_spent(self):
        t = SpendTracker(ceiling_usd=20.0)
        reservation_id = t.check_and_reserve(2.0)
        self.assertEqual(t.get_reserved(), 2.0)
        t.commit(reservation_id, actual_cost=1.5)
        self.assertEqual(t.get_reserved(), 0.0)
        self.assertEqual(t.get_spent(), 1.5)

    def test_rollback_releases_reservation_without_recording_spend(self):
        t = SpendTracker(ceiling_usd=20.0)
        reservation_id = t.check_and_reserve(2.0)
        t.rollback(reservation_id)
        self.assertEqual(t.get_reserved(), 0.0)
        self.assertEqual(t.get_spent(), 0.0)

    def test_rollback_is_idempotent(self):
        t = SpendTracker(ceiling_usd=20.0)
        reservation_id = t.check_and_reserve(2.0)
        t.rollback(reservation_id)
        t.rollback(reservation_id)  # must not raise

    def test_commit_unknown_reservation_raises(self):
        t = SpendTracker(ceiling_usd=20.0)
        with self.assertRaises(KeyError):
            t.commit("nonexistent", actual_cost=1.0)

    def test_override_bypasses_block_but_still_reserves(self):
        t = SpendTracker(ceiling_usd=20.0)
        reservation_id = t.check_and_reserve(10.0, override=True)  # would normally raise
        self.assertEqual(t.get_reserved(), 10.0)
        self.assertIsNotNone(reservation_id)

    def test_negative_ceiling_rejected(self):
        with self.assertRaises(ValueError):
            SpendTracker(ceiling_usd=-1.0)

    def test_concurrent_reservations_never_exceed_threshold(self):
        """Regression test for the race this tracker exists to close: many threads
        reserving small amounts in parallel must never let combined reservations
        cross the threshold, even though each individual check looks safe alone."""
        t = SpendTracker(ceiling_usd=20.0)  # threshold = 5.0
        successes = []
        successes_lock = threading.Lock()

        def worker():
            try:
                reservation_id = t.check_and_reserve(0.5)
                with successes_lock:
                    successes.append(reservation_id)
            except BudgetExceededError:
                pass

        threads = [threading.Thread(target=worker) for _ in range(50)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(len(successes), 10)  # exactly 5.0 / 0.5, no overshoot
        self.assertEqual(len(set(successes)), 10)  # every reservation ID is unique
        self.assertLessEqual(t.get_reserved(), 5.0)


if __name__ == "__main__":
    unittest.main()
