"""EPS lockout above low speed (2018 Odyssey).

Over 117 h of lane-assist-on driving in this car's logs the rack went STEER_STATUS (2 ->) 4 -> 3 nine times at 23-66 mph
on a hard driver pull into the turn. In 3 (LOW_SPEED_LOCKOUT) it gives no LKAS torque. With the LKAS request held it stayed
in 3 for 3-223 s; it left 3 1.00-1.02 s after the request went off. The shipped mapping calls 3 "not worth a warning",
so openpilot kept requesting and showed engaged.

The helpers are tested first, then the same cases through CarInterface.update, which is the code the car runs: the
helper tests alone still pass with the block in CarState.update deleted.

Ported from the Odyssey fork's opendbc 8e602a67b (pytest) to unittest; one test method per pytest case, so the
ported count is the same (13). TestRackLockoutFromCan is new: the same path driven by CAN bytes.
"""
import copy
import unittest

from opendbc.can import CANPacker
from opendbc.car import DT_CTRL, Bus, gen_empty_fingerprint
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.car_helpers import interfaces
from opendbc.car.honda.values import DBC
from opendbc.car.honda.carstate import RACK_LOCKOUT_MIN_SPEED, RACK_LOCKOUT_RESUME_DELAY, step_rack_lockout, update_rack_lockout

FAST = RACK_LOCKOUT_MIN_SPEED + 1.0
SLOW = RACK_LOCKOUT_MIN_SPEED - 1.0
RESUME_FRAMES = round(RACK_LOCKOUT_RESUME_DELAY / DT_CTRL)
OTHER_STATUSES = ["NORMAL", "NO_TORQUE_ALERT_1", "NO_TORQUE_ALERT_2", "TMP_FAULT", "UNKNOWN"]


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


class TestRackLockout(unittest.TestCase):
  def test_lockout_at_speed_is_flagged(self):
    self.assertTrue(update_rack_lockout(False, "LOW_SPEED_LOCKOUT", FAST))

  def test_low_speed_lockout_is_not_flagged(self):
    # the status's ordinary meaning: below the speed the EPS steers from
    self.assertFalse(update_rack_lockout(False, "LOW_SPEED_LOCKOUT", SLOW))
    self.assertFalse(update_rack_lockout(False, "LOW_SPEED_LOCKOUT", 0.0))

  def _other_statuses_never_flag_and_clear_the_latch(self, status):
    self.assertFalse(update_rack_lockout(False, status, FAST))
    self.assertFalse(update_rack_lockout(True, status, FAST))
    self.assertFalse(update_rack_lockout(True, status, SLOW))

  def test_latched_through_slowing_down(self):
    # recorded 0x1ee: locked at 32 mph, still locked when the car had slowed to 17. The request must stay off
    # until the rack itself reports something else, whatever the speed has become.
    latched = update_rack_lockout(False, "LOW_SPEED_LOCKOUT", FAST)
    for v in (FAST, RACK_LOCKOUT_MIN_SPEED, SLOW, 0.0):
      latched = update_rack_lockout(latched, "LOW_SPEED_LOCKOUT", v)
      self.assertTrue(latched)
    self.assertFalse(update_rack_lockout(latched, "NORMAL", 0.0))

  def test_exactly_at_threshold_is_not_a_new_lockout(self):
    self.assertFalse(update_rack_lockout(False, "LOW_SPEED_LOCKOUT", RACK_LOCKOUT_MIN_SPEED))

  def test_resume_timer_runs_only_after_the_rack_has_left_the_lockout(self):
    latched, timer = step_rack_lockout(False, 0.0, "NORMAL", FAST)
    self.assertEqual((latched, timer), (False, 0.0))
    for _ in range(250):                                      # held full for as long as the rack stays locked
      latched, timer = step_rack_lockout(latched, timer, "LOW_SPEED_LOCKOUT", FAST)
      self.assertTrue(latched and timer == RACK_LOCKOUT_RESUME_DELAY)
    off = 0
    while True:
      latched, timer = step_rack_lockout(latched, timer, "NORMAL", FAST)
      self.assertFalse(latched)
      if timer <= 0.0:
        break
      off += 1
    self.assertEqual(off, RESUME_FRAMES - 1)                  # RESUME_FRAMES carState frames with the request held off
    self.assertEqual(step_rack_lockout(latched, timer, "NORMAL", FAST), (False, 0.0))

  def test_relock_during_the_resume_delay_starts_it_again(self):
    latched, timer = step_rack_lockout(False, 0.0, "LOW_SPEED_LOCKOUT", FAST)
    for _ in range(40):
      latched, timer = step_rack_lockout(latched, timer, "NORMAL", FAST)
    self.assertTrue(0.0 < timer < RACK_LOCKOUT_RESUME_DELAY)
    latched, timer = step_rack_lockout(latched, timer, "LOW_SPEED_LOCKOUT", FAST)
    self.assertTrue(latched and timer == RACK_LOCKOUT_RESUME_DELAY)

  # ---- the shipped path: CarInterface.update -> CarState.update ----

  def test_carstate_sets_the_fault_and_the_flag_through_a_lockout_and_the_resume_delay(self):
    CI = _interface("HONDA_ODYSSEY")
    self.assertEqual(_step(CI, "NORMAL", FAST), (False, False))
    self.assertEqual(_step(CI, "NO_TORQUE_ALERT_2", FAST), (False, False))          # unchanged: 4 alone is not a fault
    self.assertEqual(_step(CI, "NO_TORQUE_ALERT_1", FAST), (True, False))           # unchanged: 2 is the ordinary fault, not a lockout
    for v in (FAST, FAST, SLOW, 0.0):
      self.assertEqual(_step(CI, "LOW_SPEED_LOCKOUT", v), (True, True))
    for _ in range(RESUME_FRAMES - 1):
      self.assertEqual(_step(CI, "NORMAL", FAST), (True, True))
    self.assertEqual(_step(CI, "NORMAL", FAST), (False, False))
    self.assertEqual(_step(CI, "LOW_SPEED_LOCKOUT", SLOW), (False, False))          # key-on / standstill lockout: as before

  def test_other_hondas_are_untouched(self):
    CI = _interface("HONDA_PILOT")
    self.assertEqual(_step(CI, "LOW_SPEED_LOCKOUT", FAST), (False, False))


class TestRackLockoutFromCan(unittest.TestCase):
  """The same path with nothing stubbed: real STEER_STATUS / WHEEL_SPEEDS / ENGINE_DATA frames packed with the Odyssey
  DBC, through CarInterface.update's CAN parsers, value mapping and speed filter. STEER_STATUS raw codes as the rack
  sends them: 0 normal, 2 no_torque_alert_1, 3 low_speed_lockout, 4 no_torque_alert_2."""
  NORMAL, NO_TORQUE_ALERT_1, LOW_SPEED_LOCKOUT, NO_TORQUE_ALERT_2 = 0, 2, 3, 4

  def setUp(self):
    self.CI = _interface("HONDA_ODYSSEY")
    self.packer = CANPacker(DBC["HONDA_ODYSSEY"][Bus.pt])
    self.counter = 0
    self.nanos = 0

  def _step(self, steer_status, v_ego, frames=1):
    for _ in range(frames):
      kph = v_ego * CV.MS_TO_KPH
      msgs = [
        self.packer.make_can_msg("STEER_STATUS", 0, {"STEER_STATUS": steer_status, "COUNTER": self.counter % 4}),
        self.packer.make_can_msg("WHEEL_SPEEDS", 0, {f"WHEEL_SPEED_{w}": kph for w in ("FL", "FR", "RL", "RR")}),
        self.packer.make_can_msg("ENGINE_DATA", 0, {"XMISSION_SPEED": kph, "COUNTER": self.counter % 4}),
      ]
      self.counter += 1
      self.nanos += int(DT_CTRL * 1e9)
      CS, CS_SP = self.CI.update([(self.nanos, msgs)])
    return CS.steerFaultTemporary, CS_SP.steerRackLockout, CS.vEgo

  def test_lockout_from_can(self):
    fast, slow = 25.0, 2.0                                     # m/s; ~56 mph and ~4.5 mph
    fault, lockout, v = self._step(self.NORMAL, fast, frames=300)  # let the speed filter settle
    self.assertAlmostEqual(fast, v, delta=0.1)
    self.assertEqual((False, False), (fault, lockout))
    self.assertEqual((False, False), self._step(self.NO_TORQUE_ALERT_2, fast)[:2])
    self.assertEqual((True, False), self._step(self.NO_TORQUE_ALERT_1, fast)[:2])
    self.assertEqual((True, True), self._step(self.LOW_SPEED_LOCKOUT, fast)[:2])
    # held through slowing down while the rack stays locked out
    for _ in range(300):
      fault, lockout, v = self._step(self.LOW_SPEED_LOCKOUT, slow)
      self.assertEqual((True, True), (fault, lockout))
    self.assertLess(v, RACK_LOCKOUT_MIN_SPEED)
    # rack back to normal: RESUME_FRAMES - 1 more frames held off, then released
    for _ in range(RESUME_FRAMES - 1):
      self.assertEqual((True, True), self._step(self.NORMAL, slow)[:2])
    self.assertEqual((False, False), self._step(self.NORMAL, slow)[:2])
    # below the threshold the status keeps its ordinary meaning
    self.assertEqual((False, False), self._step(self.LOW_SPEED_LOCKOUT, slow)[:2])


# pytest.mark.parametrize("status", OTHER_STATUSES) in the original: one test method per status
for _status in OTHER_STATUSES:
  setattr(TestRackLockout, f"test_other_statuses_never_flag_and_clear_the_latch_{_status}",
          lambda self, status=_status: self._other_statuses_never_flag_and_clear_the_latch(status))


if __name__ == "__main__":
  unittest.main()
