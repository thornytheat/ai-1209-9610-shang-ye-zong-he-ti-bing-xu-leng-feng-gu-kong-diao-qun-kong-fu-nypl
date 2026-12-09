"""Unit tests for shift-handover adjudication of incomplete shared-chiller reports."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from icestorage_chiller_inv.chiller_meter_feed import MeterReading
from icestorage_chiller_inv.coordinator import ChillerCalibrationCoordinator
from icestorage_chiller_inv.load_decay_accum import LoadModelParams
from icestorage_chiller_inv.shift_handover import (
    HandoverAdjudicator,
    HandoverCandidate,
    HandoverPolicy,
    coverages_from_readings,
)


CUTOFF = 1_700_000_900
ROSTER = {"PLAZA-EAST|CH-01": ["F01", "F02", "F03"]}


def _shared_readings(floors: tuple[str, ...], seed: int = 0) -> list[MeterReading]:
    readings = [
        MeterReading(
            "PLAZA-EAST", floor, "CH-01", CUTOFF - 900 * (i % 4), 100 + seed + i, 1,
            ("PEAK", "FLAT", "VALLEY")[i % 3], 420.0 + i * 37.5, 88.0 + i * 9.0, 0.15,
        )
        for i, floor in enumerate(floors)
    ]
    readings.extend([
        MeterReading("PLAZA-EAST", "F05", "CH-02", CUTOFF, 200 + seed, 1, "PEAK", 510.0, 105.0, 0.2),
        MeterReading("PLAZA-WEST", "F07", "ICE-01", CUTOFF - 900, 201 + seed, 1, "VALLEY", 305.0, 61.0, 0.7),
    ])
    return readings


class TestHandoverAdjudicator(unittest.TestCase):
    def setUp(self) -> None:
        self.adjudicator = HandoverAdjudicator()
        self.params = LoadModelParams(tariff_version=1, step_index=1, cop_weight=0.84)

    def test_coverage_detects_missing_shared_chiller_floors(self) -> None:
        complete = coverages_from_readings(_shared_readings(("F01", "F02", "F03")), ROSTER)
        ch01 = next(c for c in complete if c.unit_id == "CH-01")
        self.assertEqual(ch01.expected_floors, ("F01", "F02", "F03"))
        self.assertEqual(ch01.missing_floors, ())
        self.assertAlmostEqual(ch01.active_coverage_ratio, 1.0)

        partial = coverages_from_readings(_shared_readings(("F01",)), ROSTER)
        ch01p = next(c for c in partial if c.unit_id == "CH-01")
        self.assertEqual(ch01p.missing_floors, ("F02", "F03"))
        self.assertAlmostEqual(ch01p.active_coverage_ratio, 1 / 3, places=6)

    def test_complete_candidate_selected_over_partial(self) -> None:
        full = self.adjudicator.build_candidate(
            "round-full", self.params, _shared_readings(("F01", "F02", "F03")), roster=ROSTER
        )
        partial = self.adjudicator.build_candidate(
            "round-partial", LoadModelParams(1, 1, 0.81), _shared_readings(("F01",)), roster=ROSTER
        )
        policy = HandoverPolicy(min_floor_coverage_ratio=0.66, min_unit_coverage_ratio=0.66)
        report = self.adjudicator.adjudicate(
            [partial, full], policy=policy, shift_id="day", active_tariff_version=1, roster=ROSTER
        )
        decisions = {d.candidate_id: d for d in report.decisions}
        self.assertTrue(decisions["round-full"].adoptable)
        self.assertFalse(decisions["round-partial"].adoptable)
        self.assertTrue(any("coverage" in reason for reason in decisions["round-partial"].reasons))
        self.assertEqual(report.selected_candidate_id, "round-full")
        self.assertTrue(report.has_usable_params)
        self.assertEqual(report.selected_params, self.params)
        self.assertTrue(report.adjudication_digest)

    def test_partial_but_within_threshold_is_adoptable_and_ranked(self) -> None:
        # 2 of 3 floors = 0.667; threshold 0.6 accepts the partial result.
        two_thirds = self.adjudicator.build_candidate(
            "round-2of3", self.params, _shared_readings(("F01", "F02")), roster=ROSTER
        )
        policy = HandoverPolicy(min_floor_coverage_ratio=0.6, min_unit_coverage_ratio=0.6)
        report = self.adjudicator.adjudicate([two_thirds], policy=policy, active_tariff_version=1, roster=ROSTER)
        self.assertTrue(report.has_usable_params)
        self.assertEqual(report.selected_candidate_id, "round-2of3")

    def test_stale_tariff_and_uncommitted_candidates_rejected(self) -> None:
        stale = HandoverCandidate(
            candidate_id="stale", tariff_version=2, zone_key="z", params=self.params,
            active_count=10, total_cooling_rt=100.0, status="FINALIZED",
        )
        open_round = HandoverCandidate(
            candidate_id="open", tariff_version=1, zone_key="z", params=self.params,
            active_count=10, total_cooling_rt=100.0, status="OPEN",
        )
        report = self.adjudicator.adjudicate(
            [stale, open_round], policy=HandoverPolicy(), active_tariff_version=1
        )
        decisions = {d.candidate_id: d for d in report.decisions}
        self.assertFalse(decisions["stale"].adoptable)
        self.assertTrue(any("stale_tariff" in r for r in decisions["stale"].reasons))
        self.assertFalse(decisions["open"].adoptable)
        self.assertFalse(report.has_usable_params)

    def test_best_effort_fallback_returns_a_choice_but_marks_unusable(self) -> None:
        partial = self.adjudicator.build_candidate(
            "only-partial", self.params, _shared_readings(("F01",)), roster=ROSTER
        )
        policy = HandoverPolicy(min_floor_coverage_ratio=0.9, best_effort_fallback=True)
        report = self.adjudicator.adjudicate([partial], policy=policy, active_tariff_version=1, roster=ROSTER)
        self.assertEqual(report.selected_candidate_id, "only-partial")
        self.assertFalse(report.has_usable_params)
        decision = report.decision_for("only-partial")
        self.assertIn("best_effort_fallback", decision.reasons)

    def test_nested_roster_format_supported(self) -> None:
        nested = {"PLAZA-EAST": {"CH-01": ["F01", "F02", "F03"]}}
        coverage = coverages_from_readings(_shared_readings(("F01", "F02", "F03")), nested)
        ch01 = next(c for c in coverage if c.group_key == "PLAZA-EAST|CH-01")
        self.assertEqual(len(ch01.expected_floors), 3)


class TestCoordinatorHandoverWiring(unittest.TestCase):
    def test_coordinator_adjudicates_rounds_and_persists_decision(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            coord = ChillerCalibrationCoordinator(db_path=Path(tmpdir) / "ho.sqlite3")
            try:
                coord.calibrate_round(
                    _shared_readings(("F01", "F02", "F03"), 0), CUTOFF,
                    round_id="HO-FULL", expected_lock_rev=1, idempotency_key="ho-full",
                )
                coord.calibrate_round(
                    _shared_readings(("F01",), 10), CUTOFF,
                    round_id="HO-PART", expected_lock_rev=None, idempotency_key="ho-part",
                )
                report = coord.adjudicate_handover(
                    policy=HandoverPolicy(min_floor_coverage_ratio=0.66, min_unit_coverage_ratio=0.66),
                    shift_id="shift-test", roster=ROSTER,
                )
                self.assertEqual(report["selected_candidate_id"], "HO-FULL")
                self.assertTrue(report["has_usable_params"])
                decisions = {d["candidate_id"]: d for d in report["decisions"]}
                self.assertTrue(decisions["HO-FULL"]["adoptable"])
                self.assertFalse(decisions["HO-PART"]["adoptable"])

                latest = coord.latest_handover("shift-test")
                self.assertIsNotNone(latest)
                self.assertEqual(latest["selected_candidate_id"], "HO-FULL")

                # Explicit candidate payloads (e.g. from another plant) also work.
                external = coord.adjudicate_handover(
                    candidates=[{
                        "candidate_id": "ext-1", "tariff_version": 1, "zone_key": "zone-x",
                        "params": asdict_params(LoadModelParams(1, 0, 0.8)),
                        "active_count": 5, "total_cooling_rt": 1000.0,
                        "coverages": [{
                            "plant_id": "P", "unit_id": "U1",
                            "expected_floors": ["A", "B"], "active_floors": ["A", "B"],
                            "offline_floors": [], "accounted_floors": ["A", "B"], "missing_floors": [],
                        }],
                    }],
                    policy=HandoverPolicy(min_floor_coverage_ratio=0.5),
                    shift_id="ext", persist=False,
                )
                self.assertEqual(external["selected_candidate_id"], "ext-1")
                self.assertTrue(external["has_usable_params"])
            finally:
                coord.close()


def asdict_params(params: LoadModelParams) -> dict:
    from dataclasses import asdict

    return asdict(params)


if __name__ == "__main__":
    unittest.main()
