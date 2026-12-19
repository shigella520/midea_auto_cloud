"""Fallback subtype mappings must not override sn8 or category mappings."""

import unittest

from homeassistant.const import Platform

from custom_components.midea_auto_cloud import get_device_mapping
from custom_components.midea_auto_cloud.device_mapping.T0xAC import DEVICE_MAPPING

WALL = DEVICE_MAPPING["default_wall_air_conditioner"]
BREEZELESS = DEVICE_MAPPING[("subtype", 8)]


def entity_keys(mapping):
    keys = set()
    for entities in (mapping.get("entities") or {}).values():
        keys |= set(entities)
    return keys


def select(**kwargs):
    kwargs.setdefault("sn8", "")
    return get_device_mapping(DEVICE_MAPPING, 0xAC, **kwargs)


class SubtypeFallbackTest(unittest.TestCase):

    def test_subtype_8_wall_ac_keeps_wall_mapping(self):
        # KFR-50G/N8HA1Ⅲ：sn8 22040099、subtype 8、云端品类为壁挂空调
        result = select(sn8="22040099", subtype=8, category="wall_air_conditioner")
        self.assertIs(result, WALL)
        keys = entity_keys(result)
        for key in ("wind_swing_ud_angle", "wind_swing_lr_angle", "no_wind_sense",
                    "buzzer", "prevent_super_cool", "ptc", "outdoor_temperature",
                    "screen_display"):
            self.assertIn(key, keys)
        self.assertNotIn("fan", result["entities"].get(Platform.FAN, {}))

    def test_category_with_hyphen_also_wins(self):
        result = select(sn8="22040099", subtype=8, category="wall-air-conditioner")
        self.assertIs(result, WALL)

    def test_breezeless_without_category_still_uses_subtype_8(self):
        # #263：sn8 为占位值、无品类，只能靠 subtype 识别
        for subtype in (8, "8"):
            with self.subTest(subtype=subtype):
                result = select(sn8="00000Q1F", subtype=subtype, category=None)
                self.assertIs(result, BREEZELESS)
                self.assertIn("screen_display", result["entities"][Platform.SWITCH])

    def test_unknown_category_falls_back_to_subtype_8(self):
        result = select(sn8="00000Q1F", subtype=8, category="no_such_category")
        self.assertIs(result, BREEZELESS)

    def test_sn8_mapping_beats_fallback_subtype(self):
        result = select(sn8="22012895", subtype=8, category=None)
        self.assertIs(result, DEVICE_MAPPING["22012895"])

    def test_strict_subtype_mapping_unchanged(self):
        result = select(sn8="00000Q1F", subtype=524, category="wall_air_conditioner")
        self.assertIs(result, DEVICE_MAPPING[("subtype", 524)])

    def test_no_match_uses_default(self):
        result = select(sn8="99999999", subtype=1234, category=None)
        self.assertIs(result, DEVICE_MAPPING["default"])


if __name__ == "__main__":
    unittest.main()
