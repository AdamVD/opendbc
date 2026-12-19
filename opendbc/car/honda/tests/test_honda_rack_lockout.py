"""EPS lockout above low speed (2018 Odyssey).

Over 117 h of lane-assist-on driving in this car's logs the rack went STEER_STATUS (2 ->) 4 -> 3 nine times at 23-66 mph
on a hard driver pull into the turn. In 3 (LOW_SPEED_LOCKOUT) it gives no LKAS torque. With the LKAS request held it stayed
in 3 for 3-223 s; it left 3 1.00-1.02 s after the request went off. The shipped mapping calls 3 "not worth a warning",
so openpilot kept requesting and showed engaged.

The helpers are tested first, then the same cases through CarInterface.update, which is the code the car runs: the
helper tests alone still pass with the block in CarState.update deleted.
"""
import copy

import pytest

from opendbc.car import DT_CTRL, gen_empty_fingerprint
from opendbc.car.car_helpers import interfaces
from opendbc.car.honda.carstate import RACK_LOCKOUT_MIN_SPEED, RACK_LOCKOUT_RESUME_DELAY, step_rack_lockout, update_rack_lockout

FAST = RACK_LOCKOUT_MIN_SPEED + 1.0
SLOW = RACK_LOCKOUT_MIN_SPEED - 1.0
RESUME_FRAMES = round(RACK_LOCKOUT_RESUME_DELAY / DT_CTRL)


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


def test_resume_timer_runs_only_after_the_rack_has_left_the_lockout():
  latched, timer = step_rack_lockout(False, 0.0, "NORMAL", FAST)
  assert (latched, timer) == (False, 0.0)
  for _ in range(250):                                      # held full for as long as the rack stays locked
    latched, timer = step_rack_lockout(latched, timer, "LOW_SPEED_LOCKOUT", FAST)
    assert latched and timer == RACK_LOCKOUT_RESUME_DELAY
  off = 0
  while True:
    latched, timer = step_rack_lockout(latched, timer, "NORMAL", FAST)
    assert not latched
    if timer <= 0.0:
      break
    off += 1
  assert off == RESUME_FRAMES - 1                           # RESUME_FRAMES carState frames with the request held off
  assert step_rack_lockout(latched, timer, "NORMAL", FAST) == (False, 0.0)


def test_relock_during_the_resume_delay_starts_it_again():
  latched, timer = step_rack_lockout(False, 0.0, "LOW_SPEED_LOCKOUT", FAST)
  for _ in range(40):
    latched, timer = step_rack_lockout(latched, timer, "NORMAL", FAST)
  assert 0.0 < timer < RACK_LOCKOUT_RESUME_DELAY
  latched, timer = step_rack_lockout(latched, timer, "LOW_SPEED_LOCKOUT", FAST)
  assert latched and timer == RACK_LOCKOUT_RESUME_DELAY


# ---- the shipped path: CarInterface.update -> CarState.update ----

class _Status(dict):
  def __init__(self, status):
    super().__init__()
    self.status = status

  def __getitem__(self, key):
    return self.status


def _interface(platform):
  CarInterface = interfaces[platform]
  fingerprint = gen_empty_fingerprint()
  fingerprint[0][0x1a3] = 8                                 # GEARBOX_AUTO present: automatic transmission
  CP = CarInterface.get_params(platform, fingerprint, [], False, False, docs=False)
  CP_SP = CarInterface.get_params_sp(CP, platform, fingerprint, [], False, False, docs=False)
  return CarInterface(CP.copy(), copy.deepcopy(CP_SP))


def _step(CI, status, v_ego):
  CI.CS.steer_status_values = _Status(status)
  CI.CS.update_speed_kf = lambda v_ego_raw: (v_ego, 0.0)
  CS, CS_SP = CI.update([])
  return CS.steerFaultTemporary, CS_SP.steerRackLockout


def test_carstate_sets_the_fault_and_the_flag_through_a_lockout_and_the_resume_delay():
  CI = _interface("HONDA_ODYSSEY")
  assert _step(CI, "NORMAL", FAST) == (False, False)
  assert _step(CI, "NO_TORQUE_ALERT_2", FAST) == (False, False)          # unchanged: 4 alone is not a fault
  assert _step(CI, "NO_TORQUE_ALERT_1", FAST) == (True, False)           # unchanged: 2 is the ordinary fault, not a lockout
  for v in (FAST, FAST, SLOW, 0.0):
    assert _step(CI, "LOW_SPEED_LOCKOUT", v) == (True, True)
  for _ in range(RESUME_FRAMES - 1):
    assert _step(CI, "NORMAL", FAST) == (True, True)
  assert _step(CI, "NORMAL", FAST) == (False, False)
  assert _step(CI, "LOW_SPEED_LOCKOUT", SLOW) == (False, False)          # key-on / standstill lockout: as before


def test_other_hondas_are_untouched():
  CI = _interface("HONDA_PILOT")
  assert _step(CI, "LOW_SPEED_LOCKOUT", FAST) == (False, False)
