"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

from enum import IntFlag


class HondaFlagsSP(IntFlag):
  NIDEC_HYBRID = 1
  EPS_MODIFIED = 2
  HYBRID_ALT_BRAKEHOLD = 4
  # 8 is HAS_CAMERA_MESSAGES on the fork this mode was first written on; kept at 16 so CarParamsSP.flags read the same
  STOCK_LONGITUDINAL = 16  # HondaEnforceStockLongitudinal: the factory ACC does gas and brake, openpilot only steers


class HondaSafetyFlagsSP:
  NIDEC_HYBRID = 1
  GAS_INTERCEPTOR = 2
  STOCK_LONGITUDINAL = 4
