"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import json
import os
import numpy as np
from typing import NamedTuple
from collections.abc import Callable

from opendbc.car import structs
from opendbc.car.carlog import carlog
from opendbc.car.can_definitions import CanRecvCallable, CanSendCallable
from opendbc.car.chrysler.values import ChryslerFlags
from opendbc.car.ford.values import FordFlags
from opendbc.car.gm.values import GMFlags
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.honda.values import CAR as HONDA, HondaFlags
from opendbc.car.hyundai.values import HyundaiFlags
from opendbc.car.subaru.values import SubaruFlags
from opendbc.car.toyota.values import ToyotaFlags, ToyotaSafetyFlags
from opendbc.car.volkswagen.values import VolkswagenFlags
from opendbc.sunnypilot.car.honda.values_ext import HondaFlagsSP, HondaSafetyFlagsSP
from opendbc.sunnypilot.car.hyundai.enable_radar_tracks import enable_radar_tracks as hyundai_enable_radar_tracks
from opendbc.sunnypilot.car.hyundai.longitudinal.helpers import LongitudinalTuningType
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP
from opendbc.sunnypilot.car.rivian.values import RivianFlagsSP
from opendbc.sunnypilot.car.subaru.values_ext import SubaruFlagsSP, SubaruSafetyFlagsSP
from opendbc.sunnypilot.car.tesla.values import MadsScreenButtonType, TeslaFlagsSP, TeslaSafetyFlagsSP
from opendbc.sunnypilot.car.toyota.values import ToyotaFlagsSP, ToyotaSafetyFlagsSP


class LatControlInputs(NamedTuple):
  lateral_acceleration: float
  roll_compensation: float
  vego: float
  aego: float


TorqueFromLateralAccelCallbackTypeTorqueSpace = Callable[[LatControlInputs, structs.CarParams.LateralTorqueTuning, bool], float]


class CarInterfaceBaseSP:
  @staticmethod
  def torque_from_lateral_accel_linear_in_torque_space(latcontrol_inputs: LatControlInputs, torque_params: structs.CarParams.LateralTorqueTuning,
                                                        gravity_adjusted: bool) -> float:
    # The default is a linear relationship between torque and lateral acceleration (accounting for road roll and steering friction)
    return latcontrol_inputs.lateral_acceleration / float(torque_params.latAccelFactor)

  def torque_from_lateral_accel_in_torque_space(self) -> TorqueFromLateralAccelCallbackTypeTorqueSpace:
    return self.torque_from_lateral_accel_linear_in_torque_space


class NanoFFModel:
  def __init__(self, weights_loc: str, platform: str):
    self.weights_loc = weights_loc
    self.platform = platform
    self.load_weights(platform)

  def load_weights(self, platform: str):
    with open(self.weights_loc) as fob:
      self.weights = {k: np.array(v) for k, v in json.load(fob)[platform].items()}

  def relu(self, x: np.ndarray):
    return np.maximum(0.0, x)

  def forward(self, x: np.ndarray):
    assert x.ndim == 1
    x = (x - self.weights['input_norm_mat'][:, 0]) / (self.weights['input_norm_mat'][:, 1] - self.weights['input_norm_mat'][:, 0])
    x = self.relu(np.dot(x, self.weights['w_1']) + self.weights['b_1'])
    x = self.relu(np.dot(x, self.weights['w_2']) + self.weights['b_2'])
    x = self.relu(np.dot(x, self.weights['w_3']) + self.weights['b_3'])
    x = np.dot(x, self.weights['w_4']) + self.weights['b_4']
    return x

  def predict(self, x: list[float], do_sample: bool = False):
    x = self.forward(np.array(x))
    if do_sample:
      pred = np.random.laplace(x[0], np.exp(x[1]) / self.weights['temperature'])
    else:
      pred = x[0]
    pred = pred * (self.weights['output_norm_mat'][1] - self.weights['output_norm_mat'][0]) + self.weights['output_norm_mat'][0]
    return pred


# upstream detects BSM per brand into each brand's HAS_BSM flag
BSM_FLAGS = {
  "chrysler": ChryslerFlags.HAS_BSM,
  "ford": FordFlags.HAS_BSM,
  "gm": GMFlags.HAS_BSM,
  "honda": HondaFlags.HAS_BSM,
  "hyundai": HyundaiFlags.HAS_BSM,
  "subaru": SubaruFlags.HAS_BSM,
  "toyota": ToyotaFlags.HAS_BSM,
  "volkswagen": VolkswagenFlags.HAS_BSM,
}


def has_bsm(CP: structs.CarParams, CP_SP: structs.CarParamsSP | None) -> bool:
  if CP.brand == "tesla":
    return True
  if CP.brand == "rivian":
    return CP_SP is not None and bool(CP_SP.flags & RivianFlagsSP.LONGITUDINAL_HARNESS_UPGRADE)
  if CP.brand == "toyota" and CP_SP is not None and bool(CP_SP.flags & ToyotaFlagsSP.ENHANCED_BSM):
    return True
  return CP.brand in BSM_FLAGS and bool(CP.flags & BSM_FLAGS[CP.brand])


def setup_interfaces(CI, CP: structs.CarParams, CP_SP: structs.CarParamsSP,
                     params_list: list[dict[str, str]] | None = None,
                     can_recv: CanRecvCallable | None = None, can_send: CanSendCallable | None = None) -> None:
  if params_list is None:
    params_list = []

  params_dict = {k: v for param in params_list for k, v in param.items()}

  _initialize_custom_longitudinal_tuning(CI, CP, CP_SP, params_dict)
  _initialize_coop_steering(CP, CP_SP, params_dict)
  _initialize_tesla_mads_screen_button(CP, CP_SP, params_dict)
  _initialize_radar_tracks(CP, CP_SP, can_recv, can_send)
  _initialize_stop_and_go(CP, CP_SP, params_dict)
  _initialize_honda(CP, CP_SP, params_dict)
  _initialize_toyota(CP, CP_SP, params_dict)


def _initialize_custom_longitudinal_tuning(CI, CP: structs.CarParams, CP_SP: structs.CarParamsSP,
                                           params_dict: dict[str, str]) -> None:

  # Hyundai Custom Longitudinal Tuning
  if CP.brand == 'hyundai':
    hyundai_longitudinal_tuning = int(params_dict.get("HyundaiLongitudinalTuning", 0))
    if hyundai_longitudinal_tuning == LongitudinalTuningType.DYNAMIC:
      CP_SP.flags |= HyundaiFlagsSP.LONG_TUNING_DYNAMIC.value
    if hyundai_longitudinal_tuning == LongitudinalTuningType.PREDICTIVE:
      CP_SP.flags |= HyundaiFlagsSP.LONG_TUNING_PREDICTIVE.value

  _ = CI.get_longitudinal_tuning_sp(CP, CP_SP)


def _initialize_coop_steering(CP: structs.CarParams, CP_SP: structs.CarParamsSP,
                              params_dict: dict[str, str]) -> None:
  if CP.brand == 'tesla':
    coop_steering = int(params_dict.get("TeslaCoopSteering", 0)) == 1
    if coop_steering:
      CP_SP.flags |= TeslaFlagsSP.COOP_STEERING.value


def _initialize_tesla_mads_screen_button(CP: structs.CarParams, CP_SP: structs.CarParamsSP,
                                         params_dict: dict[str, str]) -> None:
  if CP.brand == 'tesla' and CP_SP.flags & TeslaFlagsSP.HAS_VEHICLE_BUS:
    selection = int(params_dict.get("TeslaMadsScreenButton", MadsScreenButtonType.OFF))
    if selection == MadsScreenButtonType.THREE_FINGER:
      CP_SP.flags |= TeslaFlagsSP.MADS_SCREEN_BUTTON_3_FINGER.value
      CP_SP.safetyParam |= TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_3_FINGER
    elif selection == MadsScreenButtonType.FOUR_FINGER:
      CP_SP.flags |= TeslaFlagsSP.MADS_SCREEN_BUTTON_4_FINGER.value
      CP_SP.safetyParam |= TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_4_FINGER
    elif selection == MadsScreenButtonType.FIVE_FINGER:
      CP_SP.flags |= TeslaFlagsSP.MADS_SCREEN_BUTTON_5_FINGER.value
      CP_SP.safetyParam |= TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_5_FINGER


def _initialize_radar_tracks(CP: structs.CarParams, CP_SP: structs.CarParamsSP,
                             can_recv: CanRecvCallable | None = None, can_send: CanSendCallable | None = None) -> None:
  if can_recv is None or can_send is None or os.environ.get("REPLAY"):
    return

  if CP.brand == 'hyundai':
    if CP.flags & HyundaiFlags.MANDO_RADAR and (CP.radarUnavailable or CP_SP.flags & HyundaiFlagsSP.ENHANCED_SCC):
      tracks_enabled = hyundai_enable_radar_tracks(can_recv, can_send, bus=0, addr=0x7d0)
      CP.radarUnavailable = not tracks_enabled


def _initialize_stop_and_go(CP: structs.CarParams, CP_SP: structs.CarParamsSP, params_dict: dict[str, str]) -> None:
  if CP.brand == 'subaru' and not CP.flags & (SubaruFlags.GLOBAL_GEN2 | SubaruFlags.HYBRID):
    stop_and_go = int(params_dict.get("SubaruStopAndGo", 0)) == 1
    stop_and_go_manual_parking_brake = int(params_dict.get("SubaruStopAndGoManualParkingBrake", 0)) == 1

    if stop_and_go:
      CP_SP.flags |= SubaruFlagsSP.STOP_AND_GO.value
    if stop_and_go_manual_parking_brake:
      CP_SP.flags |= SubaruFlagsSP.STOP_AND_GO_MANUAL_PARKING_BRAKE.value
    if stop_and_go or stop_and_go_manual_parking_brake:
      CP_SP.safetyParam |= SubaruSafetyFlagsSP.STOP_AND_GO


_PARAM_TRUE = (True, 1, "1", "true", b"1", b"true")
_PARAM_FALSE = (False, 0, "0", "false", b"0", b"false")


def _honda_stock_longitudinal_param(params_dict: dict) -> bool:
  """HondaEnforceStockLongitudinal as read for a Nidec Honda.

  Absent (the superproject does not pass the key): False, the base's openpilot longitudinal, so a caller that does not
  know the param gets the base's behavior. Present: True/1/"1"/"true" -> True, False/0/"0"/"false" -> False (card passes
  params.get(key, return_default=True), a bool for this BOOL key). Present but anything else (None, "", "2", ...): True,
  the factory ACC, which is the owner's default for this setting; never an exception, which would stop car startup.
  """
  if "HondaEnforceStockLongitudinal" not in params_dict:
    return False
  value = params_dict["HondaEnforceStockLongitudinal"]
  if isinstance(value, str | bytes):
    value = value.strip().lower()
  if any(type(value) is type(v) and value == v for v in _PARAM_TRUE):
    return True
  if any(type(value) is type(v) and value == v for v in _PARAM_FALSE):
    return False
  carlog.warning(f"HondaEnforceStockLongitudinal: unreadable value {value!r}, using the factory ACC")
  return True


def _initialize_honda(CP: structs.CarParams, CP_SP: structs.CarParamsSP, params_dict: dict[str, str]) -> None:
  # Nidec only: on Bosch, openpilotLongitudinalControl has already decided pcmCruise, the BOSCH_LONG safety flag, the
  # LKAS bus and the radar disable, so flipping it here would leave a controller the panda blocks. The param is ignored
  # there (and on any Honda that is not Nidec), whatever its value.
  if CP.brand == 'honda' and CP.flags & HondaFlags.NIDEC:
    honda_stock_long = _honda_stock_longitudinal_param(params_dict)

    if honda_stock_long:
      CP.openpilotLongitudinalControl = False
      CP_SP.flags |= HondaFlagsSP.STOCK_LONGITUDINAL.value
      CP_SP.safetyParam |= HondaSafetyFlagsSP.STOCK_LONGITUDINAL

      # the factory ACC wins over a gas interceptor (0x201 seen at fingerprinting): undo what the interceptor detection
      # in honda/interface.py _get_params_sp set, so CarParams/CarParamsSP are exactly those of the same car without it
      if CP_SP.enableGasInterceptor:
        CP_SP.enableGasInterceptor = False
        CP_SP.safetyParam &= ~int(HondaSafetyFlagsSP.GAS_INTERCEPTOR)
        CP.pcmCruise = True
        CP.autoResumeSng, CP.minEnableSpeed = _honda_nidec_resume_and_enable_speed(CP.carFingerprint)


def _honda_nidec_resume_and_enable_speed(candidate) -> tuple[bool, float]:
  """(autoResumeSng, minEnableSpeed) of a Nidec without the gas interceptor: honda/interface.py _get_params, then the
  Clarity override in _get_params_sp. Kept equal to them by test_factory_acc_wins_over_the_gas_interceptor."""
  if candidate in (HONDA.HONDA_CIVIC, HONDA.HONDA_CLARITY):
    return True, -1.
  if candidate == HONDA.HONDA_ODYSSEY_TWN:
    return False, 19. * CV.MPH_TO_MS
  return False, 25.51 * CV.MPH_TO_MS


def _initialize_toyota(CP: structs.CarParams, CP_SP: structs.CarParamsSP, params_dict: dict[str, str]) -> None:
  if CP.brand == 'toyota':
    toyota_stock_long = int(params_dict.get("ToyotaEnforceStockLongitudinal", 0)) == 1
    toyota_stop_and_go_hack = int(params_dict.get("ToyotaStopAndGoHack", 0)) == 1
    toyota_enhanced_bsm = int(params_dict.get("ToyotaEnhancedBsm", 0)) == 1
    toyota_tss2_smooth = int(params_dict.get("ToyotaTSS2Smooth", 0)) == 1

    if toyota_stock_long:
      CP_SP.flags |= ToyotaFlagsSP.STOCK_LONGITUDINAL.value
      CP.alphaLongitudinalAvailable = False
      CP.openpilotLongitudinalControl = False
      CP.safetyConfigs[0].safetyParam |= ToyotaSafetyFlags.STOCK_LONGITUDINAL.value

    if toyota_stop_and_go_hack and CP.openpilotLongitudinalControl:
      CP_SP.flags |= ToyotaFlagsSP.STOP_AND_GO_HACK.value

    if toyota_enhanced_bsm and not CP.flags & ToyotaFlags.SECOC:
      CP_SP.flags |= ToyotaFlagsSP.ENHANCED_BSM.value
      CP_SP.safetyParam |= ToyotaSafetyFlagsSP.ENHANCED_BSM

    if toyota_tss2_smooth and CP.flags & ToyotaFlags.TSS2 and CP.openpilotLongitudinalControl:
      CP_SP.flags |= ToyotaFlagsSP.TSS2_SMOOTH.value
