"""EPS lockout above low speed (2018 Odyssey).

Over 117 h of lane-assist-on driving in this car's logs the rack went STEER_STATUS 2 -> 4 -> 3 nine times at 26-66 mph on a hard driver pull
into the turn. In 3 (LOW_SPEED_LOCKOUT) it gives no LKAS torque. It left 3 only after the LKAS request had been off
for 1.01 s (9 of 9), never on its own with the request held (up to 224 s), and not on a one-frame request drop (5 of 5).
The shipped mapping calls 3 "not worth a warning", so openpilot kept requesting and showed engaged.
"""
import pytest

from opendbc.car.honda.carstate import RACK_LOCKOUT_MIN_SPEED, update_rack_lockout

FAST = RACK_LOCKOUT_MIN_SPEED + 1.0
SLOW = RACK_LOCKOUT_MIN_SPEED - 1.0


def test_lockout_at_speed_is_flagged():
  assert update_rack_lockout(False, "LOW_SPEED_LOCKOUT", FAST)


def test_low_speed_lockout_is_not_flagged():
  # the status's ordinary meaning: below the speed the EPS steers from
  assert not update_rack_lockout(False, "LOW_SPEED_LOCKOUT", SLOW)
  assert not update_rack_lockout(False, "LOW_SPEED_LOCKOUT", 0.0)


@pytest.mark.parametrize("status", ["NORMAL", "NO_TORQUE_ALERT_1", "NO_TORQUE_ALERT_2", "TMP_FAULT", "UNKNOWN"])
def test_other_statuses_never_flag_and_clear_the_latch(status):
  assert not update_rack_lockout(False, status, FAST)
  assert not update_rack_lockout(True, status, FAST)
  assert not update_rack_lockout(True, status, SLOW)


def test_latched_through_slowing_down():
  # recorded 0x1ee: locked at 32 mph, still locked when the car had slowed to 17. The request must stay off
  # until the rack itself reports something else, whatever the speed has become.
  latched = update_rack_lockout(False, "LOW_SPEED_LOCKOUT", FAST)
  for v in (FAST, RACK_LOCKOUT_MIN_SPEED, SLOW, 0.0):
    latched = update_rack_lockout(latched, "LOW_SPEED_LOCKOUT", v)
    assert latched
  assert not update_rack_lockout(latched, "NORMAL", 0.0)


def test_exactly_at_threshold_is_not_a_new_lockout():
  assert not update_rack_lockout(False, "LOW_SPEED_LOCKOUT", RACK_LOCKOUT_MIN_SPEED)
