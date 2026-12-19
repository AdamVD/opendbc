"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Honda Nidec "Enforce Stock Longitudinal" (HondaEnforceStockLongitudinal): the factory ACC does gas and brake, openpilot only
steers. Checked end to end for the 2018 Odyssey: param -> CarParams/CarParamsSP -> what the CarController sends -> what
the panda safety model (libsafety, the same C the panda runs) lets through.
"""
import copy
import unittest

from opendbc.can import CANParser
from opendbc.car import Bus, DT_CTRL, gen_empty_fingerprint, structs
from opendbc.car.car_helpers import interfaces
from opendbc.car.honda.values import CAR, DBC, HondaFlags
from opendbc.car.structs import CarParams
from opendbc.safety.tests.libsafety import libsafety_py
from opendbc.sunnypilot.car.honda.values_ext import HondaFlagsSP, HondaSafetyFlagsSP
from opendbc.sunnypilot.car.interfaces import setup_interfaces
from opendbc.testing import parameterized

PARAM = "HondaEnforceStockLongitudinal"
SCM_BUTTONS = 0x296
CANCEL, RES_ACCEL = 2, 4
OPENPILOT_LONG_ADDRS = {0x1FA, 0x30C, 0x200, 0xE5, 0x39F, 0x1DF, 0x1EF, 0x1C8, 0x18DAB0F1}


def get_interface(car_name, params_list):
  CarInterface = interfaces[car_name]
  fingerprint = gen_empty_fingerprint()
  fingerprint[0][0x1a3] = 8  # GEARBOX_AUTO present: automatic transmission
  CP = CarInterface.get_params(car_name, fingerprint, [], False, False, False)
  CP_SP = CarInterface.get_params_sp(CP, car_name, fingerprint, [], False, False, False)
  setup_interfaces(CarInterface, CP, CP_SP, params_list)
  return CarInterface, CP, CP_SP


class TestHondaStockLongitudinalParams(unittest.TestCase):
  # card passes params.get(key, return_default=True): a bool for this BOOL key; strings are accepted too
  @parameterized("value, enabled", [(True, True), ("1", True), (1, True), (False, False), ("0", False), (0, False), (None, False)])
  def test_param_sets_the_mode(self, value, enabled):
    params = [] if value is None else [{PARAM: value}]
    _, CP, CP_SP = get_interface(CAR.HONDA_ODYSSEY, params)
    self.assertEqual(not enabled, CP.openpilotLongitudinalControl)
    self.assertEqual(enabled, bool(CP_SP.flags & HondaFlagsSP.STOCK_LONGITUDINAL))
    self.assertEqual(enabled, bool(CP_SP.safetyParam & HondaSafetyFlagsSP.STOCK_LONGITUDINAL))
    # the panda's own safety param, the safety model and pcmCruise are not touched
    self.assertEqual(CarParams.SafetyModel.hondaNidec, CP.safetyConfigs[-1].safetyModel)
    self.assertEqual(0, CP.safetyConfigs[-1].safetyParam)
    self.assertTrue(CP.pcmCruise)

  def test_other_brands_ignore_the_param(self):
    _, CP, CP_SP = get_interface("TOYOTA_RAV4_TSS2", [{PARAM: True}])
    self.assertFalse(CP_SP.safetyParam & HondaSafetyFlagsSP.STOCK_LONGITUDINAL)
    self.assertFalse(CP_SP.flags & HondaFlagsSP.STOCK_LONGITUDINAL)


class TestHondaStockLongitudinalTx(unittest.TestCase):
  """Everything the CarController sends is accepted by the panda safety model (cf. test_models.test_panda_safety_tx_cases)."""

  def _setup(self, car_name, stock_long):
    CarInterface, CP, CP_SP = get_interface(car_name, [{PARAM: stock_long}])
    self.CarInterface, self.CP, self.CP_SP = CarInterface, CP, CP_SP
    self.safety = libsafety_py.libsafety
    self.safety.set_current_safety_param_sp(CP_SP.safetyParam)
    cfg = CP.safetyConfigs[-1]
    self.assertEqual(0, self.safety.set_safety_hooks(cfg.safetyModel.raw, cfg.safetyParam))
    self.safety.init_tests()

  def _run(self, car_control, seconds=10.0):
    """Run the CarController with car_control; assert the safety model accepts every frame, return them."""
    sent = []
    now_nanos = 0
    CI = self.CarInterface(self.CP.copy(), copy.deepcopy(self.CP_SP))
    CC_SP = structs.CarControlSP()
    for _ in range(round(seconds / DT_CTRL)):
      CI.update([])
      _, sendcan = CI.apply(car_control, CC_SP, now_nanos)
      now_nanos += int(DT_CTRL * 1e9)
      for addr, dat, bus in sendcan:
        self.assertTrue(self.safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus % 4, dat)), (hex(addr), dat.hex(), bus))
        sent.append((addr, dat, bus))
    return sent

  def _cruise_buttons(self, sent):
    parser = CANParser(DBC[self.CP.carFingerprint][Bus.pt], [("SCM_BUTTONS", 0)], 0)
    buttons = set()
    for addr, dat, bus in sent:
      if addr == SCM_BUTTONS:
        self.assertEqual((4, 0), (len(dat), bus))
        parser.update([(0, [(addr, dat, bus)])])
        buttons.add(int(parser.vl["SCM_BUTTONS"]["CRUISE_BUTTONS"]))
    return buttons

  def test_odyssey_mode_on(self):
    self._setup(CAR.HONDA_ODYSSEY, True)
    self.assertTrue(self.CP.flags & HondaFlags.NIDEC)

    # idle: steering and LKAS HUD only
    sent = self._run(structs.CarControl().as_reader())
    self.assertEqual({0xE4, 0x33D}, {addr for addr, _, _ in sent})

    # cancel while the factory ACC is on and controls are not allowed: 0x296 CANCEL, nothing else new
    self.safety.set_cruise_engaged_prev(True)
    self.assertFalse(self.safety.get_controls_allowed())
    sent = self._run(structs.CarControl(cruiseControl=structs.CarControl.CruiseControl(cancel=True)).as_reader())
    self.assertEqual({0xE4, 0x33D, SCM_BUTTONS}, {addr for addr, _, _ in sent})
    self.assertEqual({CANCEL}, self._cruise_buttons(sent))
    self.assertEqual(round(10.0 / DT_CTRL), sum(addr == SCM_BUTTONS for addr, _, _ in sent))  # every frame, 100 Hz

    # resume with controls allowed
    self.safety.set_controls_allowed(True)
    sent = self._run(structs.CarControl(cruiseControl=structs.CarControl.CruiseControl(resume=True)).as_reader())
    self.assertEqual({RES_ACCEL}, self._cruise_buttons(sent))

    # steering: openpilot steers with controls allowed
    CC = structs.CarControl(latActive=True, enabled=True, longActive=True, actuators=structs.CarControl.Actuators(torque=0.5, accel=2.0))
    sent = self._run(CC.as_reader(), seconds=2.0)
    self.assertTrue(any(addr == 0xE4 and dat[:2] != b"\x00\x00" for addr, dat, _ in sent))
    # even asked for acceleration, it sends no gas or brake
    self.assertFalse(OPENPILOT_LONG_ADDRS & {addr for addr, _, _ in sent})

  def test_odyssey_mode_on_resume_without_controls_is_blocked(self):
    # the CarController does not gate RESUME itself; the panda does (force-cancel rule)
    self._setup(CAR.HONDA_ODYSSEY, True)
    CI = self.CarInterface(self.CP.copy(), copy.deepcopy(self.CP_SP))
    CI.update([])
    CC = structs.CarControl(cruiseControl=structs.CarControl.CruiseControl(resume=True)).as_reader()
    _, sendcan = CI.apply(CC, structs.CarControlSP(), 0)
    buttons = [(addr, dat, bus) for addr, dat, bus in sendcan if addr == SCM_BUTTONS]
    self.assertEqual(1, len(buttons))
    addr, dat, bus = buttons[0]
    self.assertFalse(self.safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, dat)))

  def test_odyssey_mode_off_is_openpilot_longitudinal(self):
    # mode off: the base's own Nidec openpilot longitudinal path, accepted by the base's safety TX list
    self._setup(CAR.HONDA_ODYSSEY, False)
    self.assertTrue(self.CP.openpilotLongitudinalControl)
    self.safety.set_controls_allowed(True)
    CC = structs.CarControl(latActive=True, enabled=True, longActive=True, actuators=structs.CarControl.Actuators(torque=0.5, accel=-1.0))
    sent = self._run(CC.as_reader(), seconds=2.0)
    self.assertEqual({0xE4, 0x1FA, 0x30C, 0x33D}, {addr for addr, _, _ in sent})
    self.safety.set_cruise_engaged_prev(True)
    self.safety.set_controls_allowed(False)
    sent = self._run(structs.CarControl(cruiseControl=structs.CarControl.CruiseControl(cancel=True)).as_reader())
    self.assertNotIn(SCM_BUTTONS, {addr for addr, _, _ in sent})


if __name__ == "__main__":
  unittest.main()
