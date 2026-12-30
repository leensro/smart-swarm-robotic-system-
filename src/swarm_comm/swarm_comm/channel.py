"""Wireless channel model. Pure Python (no ROS) so it is easy to test.

A message sent from robot A to robot B goes through three checks:
  1. range   : if the robots are farther apart than comm_range -> dropped
  2. loss    : otherwise it is dropped with probability loss_prob
  3. latency : otherwise it is delivered after latency + random jitter
"""
import random


class Channel:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def transmit(self, distance, comm_range, loss_prob, latency, jitter):
        """Return (status, delay_seconds).

        status is 'ok', 'out_of_range' or 'lost'.
        """
        if distance > comm_range:
            return 'out_of_range', 0.0
        if self.rng.random() < loss_prob:
            return 'lost', 0.0
        return 'ok', latency + self.rng.uniform(0.0, max(jitter, 0.0))
