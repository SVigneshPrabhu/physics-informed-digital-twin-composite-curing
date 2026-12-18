import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from Rl_Gym_compo import (  # noqa: E402
    CompositeCuringEnv,
    NearMissConstraintManager,
    get_industry_standard_multizone,
)


def test_environment_reset_and_step():
    env = CompositeCuringEnv(max_time=20.0)
    obs, info = env.reset(seed=42)

    assert obs.shape == (7,)
    assert info == {}

    obs, reward, terminated, truncated, info = env.step(
        np.array([0.0, 0.0], dtype=np.float32)
    )

    assert obs.shape == (7,)
    assert np.isfinite(reward)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert info == {}


def test_baseline_action_shape_and_range():
    action = get_industry_standard_multizone(0)

    assert action.shape == (2,)
    assert np.all(action >= -1.0)
    assert np.all(action <= 1.0)


def test_near_miss_constraint_penalty():
    manager = NearMissConstraintManager()

    # At 3,700 s the ramp-rate constraint is active; 0 K/s is below the
    # required 0.01 K/s, so the penalty must be negative.
    assert manager.evaluate(3700, ramp_rate=0.0, thermal_lag=0.0, penalty_scale=10.0) < 0

    # Outside the active windows, compliant values should not be penalised.
    assert manager.evaluate(0, ramp_rate=0.02, thermal_lag=0.0, penalty_scale=10.0) == 0
