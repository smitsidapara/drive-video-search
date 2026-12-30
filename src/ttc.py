"""Smooth one track's distance with a Kalman filter and compute time-to-collision.

Copied unchanged from Project 1 (monocular-adas-perception, src/ttc.py).
"""
import numpy as np

# Below this closing speed the TTC is long and mostly noise.
MIN_CLOSING_SPEED = 1.0  # m/s


class DistanceFilter:
    """Constant-velocity Kalman filter with state [distance (m), relative speed (m/s)].

    Relative speed is the change of distance, so it is negative when closing in.
    """

    def __init__(self, distance, relative_noise=0.05, min_noise=0.3, accel_noise=2.0, start_speed_std=10.0):
        self.relative_noise = relative_noise  # measurement std as a fraction of distance
        self.min_noise = min_noise            # smallest measurement std (m)
        self.accel_noise = accel_noise        # unknown acceleration, std (m/s^2)
        self.x = np.array([distance, 0.0])
        # Speed is unknown at first: a large variance lets the first frames set it.
        self.P = np.diag([self._variance(distance), start_speed_std**2])

    def _variance(self, distance):
        return max(self.relative_noise * distance, self.min_noise) ** 2

    def predict(self, dt):
        """Move the state dt seconds ahead, assuming constant speed."""
        F = np.array([[1, dt], [0, 1]])
        effect = np.array([dt**2 / 2, dt])  # what a constant acceleration does to the state
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + np.outer(effect, effect) * self.accel_noise**2

    def update(self, distance):
        """Correct the prediction with a measured distance."""
        # Predicted distance sets the noise, so one bad measurement can't change its own weight.
        variance = self._variance(max(self.x[0], 0))
        S = self.P[0, 0] + variance   # H = [1, 0], so H P H^T is P[0, 0]
        K = self.P[:, 0] / S
        self.x = self.x + K * (distance - self.x[0])
        self.P = self.P - np.outer(K, self.P[0, :])

    @property
    def distance(self):
        return float(self.x[0])

    @property
    def speed(self):
        return float(self.x[1])

    @property
    def speed_std(self):
        return float(np.sqrt(self.P[1, 1]))

    def ttc(self):
        """Seconds until distance is zero at the current speed, or None.

        None unless the object is clearly closing in: faster than
        MIN_CLOSING_SPEED and at least two standard deviations from zero.
        """
        closing = -self.speed
        if self.distance <= 0 or closing < MIN_CLOSING_SPEED or closing < 2 * self.speed_std:
            return None
        return self.distance / closing


def filter_track(times, distances, **noise):
    """Run the filter over one track. NaN distances are predicted but not corrected.

    Returns arrays (distance, relative speed, TTC), with NaN where unknown.
    """
    out = np.full((len(times), 3), np.nan)
    state, last = None, None
    for i, (t, measured) in enumerate(zip(times, distances)):
        if state is None:
            if np.isnan(measured):
                continue
            state = DistanceFilter(measured, **noise)
        else:
            state.predict(t - last)
            if not np.isnan(measured):
                state.update(measured)
        last = t
        ttc = state.ttc()
        out[i] = state.distance, state.speed, np.nan if ttc is None else ttc
    return out.T
