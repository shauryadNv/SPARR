"""The difficulty curriculum: ramps, the advance gate, and what it never does."""

from __future__ import annotations

import pytest

from sparr_phase2_residual.curriculum import (
    Curriculum,
    CurriculumError,
    Ramp,
)


def _curriculum(**kwargs) -> Curriculum:
    defaults = dict(
        enabled=True,
        levels=5,
        success_rate_threshold=0.8,
        window=10,
        ramps=(Ramp("start_xy_half_range_m", 0.005, 0.015),),
    )
    defaults.update(kwargs)
    return Curriculum(**defaults)


def _fill(c: Curriculum, successes: int, failures: int) -> None:
    for _ in range(successes):
        c.consider(succeeded=True)
    for _ in range(failures):
        c.consider(succeeded=False)


class TestRamps:
    def test_levels_are_evenly_spaced_between_start_and_end(self):
        ramp = Ramp("start_xy_half_range_m", 0.005, 0.015)
        got = [ramp.value_at(i, 5) for i in range(5)]
        assert got == pytest.approx([0.005, 0.0075, 0.010, 0.0125, 0.015])

    def test_a_single_level_pins_the_end_value(self):
        assert Ramp("start_xy_half_range_m", 0.005, 0.015).value_at(0, 1) == 0.015

    def test_a_decreasing_ramp_is_rejected(self):
        # The curriculum only ever raises difficulty; a reversed pair is far
        # more likely a typo than an intent to make the task easier over time.
        with pytest.raises(CurriculumError):
            Ramp("start_xy_half_range_m", 0.015, 0.005)

    def test_an_unknown_parameter_is_rejected(self):
        with pytest.raises(CurriculumError):
            Ramp("reward_scale", 0.0, 1.0)

    def test_a_negative_range_is_rejected(self):
        with pytest.raises(CurriculumError):
            Ramp("start_xy_half_range_m", -0.001, 0.015)


class TestAdvancing:
    def test_nothing_advances_before_the_window_fills(self):
        c = _curriculum(window=10)
        _fill(c, 9, 0)
        assert c.level == 0
        assert c.success_rate is None

    def test_a_full_window_above_the_threshold_advances(self):
        c = _curriculum(window=10, success_rate_threshold=0.8)
        _fill(c, 10, 0)
        assert c.level == 1

    def test_below_the_threshold_it_holds(self):
        c = _curriculum(window=10, success_rate_threshold=0.8)
        _fill(c, 7, 3)
        assert c.level == 0
        assert c.success_rate == pytest.approx(0.7)

    def test_the_window_resets_on_advance(self):
        # Carrying it over would leave it full of the previous level's
        # successes and advance again on the very next attempt, walking every
        # level in a handful of trials without measuring one of them.
        c = _curriculum(window=10)
        _fill(c, 10, 0)
        assert c.level == 1
        assert c.success_rate is None
        c.consider(succeeded=True)
        assert c.level == 1

    def test_it_walks_one_level_per_full_window(self):
        c = _curriculum(levels=5, window=10)
        for expected in (1, 2, 3, 4):
            _fill(c, 10, 0)
            assert c.level == expected

    def test_it_stops_at_the_final_level(self):
        c = _curriculum(levels=3, window=10)
        for _ in range(10):
            _fill(c, 10, 0)
        assert c.level == 2
        assert c.final

    def test_the_values_track_the_level(self):
        c = _curriculum(levels=5, window=10)
        assert c.values()["start_xy_half_range_m"] == pytest.approx(0.005)
        _fill(c, 10, 0)
        assert c.values()["start_xy_half_range_m"] == pytest.approx(0.0075)

    def test_difficulty_never_decreases(self):
        c = _curriculum(levels=5, window=10)
        _fill(c, 10, 0)
        assert c.level == 1
        # A bad patch stalls the curriculum rather than reversing it.
        _fill(c, 0, 10)
        assert c.level == 1

    def test_disabled_never_advances(self):
        c = _curriculum(enabled=False, ramps=())
        _fill(c, 50, 0)
        assert c.level == 0


class TestMultipleRamps:
    def test_every_ramp_advances_together(self):
        c = _curriculum(
            levels=3,
            window=10,
            ramps=(
                Ramp("start_xy_half_range_m", 0.005, 0.015),
                Ramp("socket_obs_xy_half_range_m", 0.001, 0.003),
            ),
        )
        assert c.values() == pytest.approx(
            {"start_xy_half_range_m": 0.005, "socket_obs_xy_half_range_m": 0.001}
        )
        _fill(c, 10, 0)
        assert c.values() == pytest.approx(
            {"start_xy_half_range_m": 0.010, "socket_obs_xy_half_range_m": 0.002}
        )

    def test_a_parameter_ramped_twice_is_rejected(self):
        with pytest.raises(CurriculumError):
            _curriculum(
                ramps=(
                    Ramp("start_xy_half_range_m", 0.005, 0.015),
                    Ramp("start_xy_half_range_m", 0.001, 0.003),
                )
            )


class TestConfigurationIsRejectedEarly:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"levels": 0},
            {"success_rate_threshold": -0.1},
            {"success_rate_threshold": 1.5},
            {"window": 0},
            {"ramps": ()},
            {"level": 9},
        ],
    )
    def test_bad_values_raise(self, kwargs):
        with pytest.raises(CurriculumError):
            _curriculum(**kwargs)


class TestItActuallyRetunesTheRandomizer:
    """The seam: a level change has to reach Phase 1's TrialRandomizer."""

    @staticmethod
    def _node(**curriculum_kwargs):
        from sparr_phase1_collection.trial_state_machine import (
            PoseNoise,
            TrialRandomizer,
        )
        from sparr_phase2_residual.collector_node import Phase2CollectorNode

        instance = object.__new__(Phase2CollectorNode)
        instance._randomizer = TrialRandomizer(
            0,
            start_noise=PoseNoise(xy_half_range_m=(0.005, 0.005)),
            socket_policy_noise=PoseNoise(xy_half_range_m=(0.001, 0.001)),
        )
        defaults = dict(
            enabled=True,
            levels=3,
            window=4,
            success_rate_threshold=0.8,
            ramps=(Ramp("start_xy_half_range_m", 0.005, 0.015),),
        )
        defaults.update(curriculum_kwargs)
        instance._curriculum = Curriculum(**defaults)
        return instance

    def test_applying_a_level_pushes_the_half_ranges_through(self):
        node = self._node()
        node._apply_curriculum_level()
        assert node._randomizer.start_noise.xy_half_range_m == pytest.approx(
            (0.005, 0.005)
        )
        node._curriculum.level = 2
        node._apply_curriculum_level()
        assert node._randomizer.start_noise.xy_half_range_m == pytest.approx(
            (0.015, 0.015)
        )

    def test_an_unramped_parameter_is_left_alone(self):
        node = self._node()
        node._curriculum.level = 2
        node._apply_curriculum_level()
        # Only start noise was ramped; the socket observation noise must not
        # drift as a side effect.
        assert node._randomizer.socket_policy_noise.xy_half_range_m == pytest.approx(
            (0.001, 0.001)
        )

    def test_the_active_ranges_are_recorded_on_every_trial(self):
        # metadata/collection_config is written once at startup, so without
        # these a curriculum session misreports its own randomization.
        node = self._node()
        node._curriculum.level = 1
        node._apply_curriculum_level()
        attrs = node._extra_trial_attrs()
        assert attrs["curriculum_level"] == 1
        assert attrs["curriculum_levels"] == 3
        assert attrs["active_start_xy_half_range_m"] == pytest.approx([0.010, 0.010])

    def test_nothing_is_recorded_when_the_curriculum_is_off(self):
        node = self._node(enabled=False, ramps=())
        assert node._extra_trial_attrs() == {}
