"""Restart restore wiring with real Home Assistant classes and mocked I/O."""

from datetime import datetime, timedelta, timezone
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from homeassistant.core import HomeAssistant, State
from homeassistant.helpers.restore_state import RestoreEntity

from custom_components.midea_auto_cloud import sensor as sensor_mod
from custom_components.midea_auto_cloud.data_coordinator import (
    MideaDataUpdateCoordinator,
)
from custom_components.midea_auto_cloud.power_estimation import (
    POWER_ATTRIBUTE,
    PowerEstimator,
)
from custom_components.midea_auto_cloud.sensor import (
    MideaPowerSensorEntity,
    MideaSensorEntity,
)


class PowerRestoreIntegrationTest(unittest.IsolatedAsyncioTestCase):

    async def asyncSetUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.hass = HomeAssistant(self.directory.name)
        attributes = {"power": "on", POWER_ATTRIBUTE: None}
        self.device = SimpleNamespace(
            device_id=1, device_name="Test AC", device_type=0xAC,
            attributes=attributes, _attributes=attributes,
            _cloud_queries={"electricity": {"interval": 300}},
            _refresh_interval=20, _ip_address=None, connected=True,
            sn="test-sn", sn8="12345678", model="Test model",
            register_update=Mock(), refresh_status=AsyncMock(return_value=True),
        )
        self.cloud = SimpleNamespace(query_electricity=AsyncMock(
            return_value={"totalValue": "10"},
        ))
        self.coordinator = MideaDataUpdateCoordinator(
            self.hass, None, self.device, cloud=self.cloud,
        )
        self.addAsyncCleanup(self.coordinator.async_shutdown)
        self.now = 0
        self.coordinator.power_estimator = PowerEstimator(clock=lambda: self.now)
        self.clock_patch = patch(
            "custom_components.midea_auto_cloud.data_coordinator.time",
            SimpleNamespace(monotonic=lambda: self.now),
        )

    def power_sensor(self, cls=MideaSensorEntity):
        entity = cls(self.coordinator, self.device, "Midea", None, POWER_ATTRIBUTE, {})
        self.addAsyncCleanup(entity._debounced_publish_command.async_shutdown)
        return entity

    async def test_restore_before_first_data_is_published_by_first_poll(self):
        # 首次刷新在后台任务中进行，实体可能在协调器尚无数据时就恢复旧值
        self.assertIsNone(self.coordinator.data)
        with self.clock_patch:
            self.assertTrue(self.coordinator.async_restore_power_reading(
                627.0, age_seconds=200))
            self.assertIsNone(self.coordinator.data)
            self.coordinator.data = await self.coordinator.poll_device_state()
        sensor = self.power_sensor()
        self.assertEqual(sensor.native_value, 627.0)
        self.assertEqual(sensor.extra_state_attributes["power_source"], "held")
        self.assertEqual(sensor.extra_state_attributes["estimation_status"], "restored")

    async def test_restore_with_data_republishes_immediately(self):
        with self.clock_patch:
            self.coordinator.data = await self.coordinator.poll_device_state()
            self.assertIsNone(self.power_sensor().native_value)
            listener = Mock()
            remove = self.coordinator.async_add_listener(listener)
            self.addCleanup(remove)
            self.assertTrue(self.coordinator.async_restore_power_reading(
                627.0, age_seconds=200))
        listener.assert_called_once()
        self.assertEqual(self.power_sensor().native_value, 627.0)

    async def test_restore_rejected_when_ac_is_off(self):
        self.device.attributes["power"] = "off"
        with self.clock_patch:
            self.coordinator.data = await self.coordinator.poll_device_state()
            self.assertFalse(self.coordinator.async_restore_power_reading(
                627.0, age_seconds=200))
        self.assertEqual(self.power_sensor().native_value, 0)

    async def test_power_entity_restores_last_state_on_add(self):
        sensor = self.power_sensor(MideaPowerSensorEntity)
        self.assertIsInstance(sensor, RestoreEntity)
        now = datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc)
        last = State("sensor.test_power", "627.07", {
            "power_source": "estimated", "estimation_status": "ready",
            "last_energy_sample_at": (now - timedelta(minutes=4)).isoformat(),
        })
        restore = Mock(return_value=True)
        with patch.object(MideaSensorEntity, "async_added_to_hass", AsyncMock()), \
                patch.object(MideaPowerSensorEntity, "async_get_last_state",
                             AsyncMock(return_value=last)), \
                patch.object(self.coordinator, "async_restore_power_reading", restore), \
                patch.object(sensor_mod.dt_util, "utcnow", return_value=now):
            await sensor.async_added_to_hass()
        restore.assert_called_once()
        self.assertEqual(restore.call_args.args[0], 627.07)
        self.assertAlmostEqual(restore.call_args.kwargs["age_seconds"], 240)

    async def test_power_entity_ignores_unrestorable_state(self):
        sensor = self.power_sensor(MideaPowerSensorEntity)
        restore = Mock()
        for last in (None, State("sensor.test_power", "unknown", {})):
            with self.subTest(last=last), \
                    patch.object(MideaSensorEntity, "async_added_to_hass", AsyncMock()), \
                    patch.object(MideaPowerSensorEntity, "async_get_last_state",
                                 AsyncMock(return_value=last)), \
                    patch.object(self.coordinator, "async_restore_power_reading", restore):
                await sensor.async_added_to_hass()
        restore.assert_not_called()

    async def test_only_estimating_power_sensor_uses_restore_entity(self):
        added = []
        with patch.object(sensor_mod, "async_setup_platform_entities",
                          AsyncMock()) as setup:
            await sensor_mod.async_setup_entry(self.hass, None, added.extend)
        factory = setup.call_args.args[4]
        power = factory(self.coordinator, self.device, "Midea", None, POWER_ATTRIBUTE, {})
        other = factory(self.coordinator, self.device, "Midea", None, "temperature", {})
        for entity in (power, other):
            self.addAsyncCleanup(entity._debounced_publish_command.async_shutdown)
        self.assertIsInstance(power, MideaPowerSensorEntity)
        self.assertNotIsInstance(other, MideaPowerSensorEntity)
        # 不支持估算的设备（无估算器）仍使用普通传感器
        estimator = self.coordinator.power_estimator
        self.coordinator.power_estimator = None
        try:
            plain = factory(self.coordinator, self.device, "Midea", None, POWER_ATTRIBUTE, {})
        finally:
            self.coordinator.power_estimator = estimator
        self.addAsyncCleanup(plain._debounced_publish_command.async_shutdown)
        self.assertNotIsInstance(plain, MideaPowerSensorEntity)


if __name__ == "__main__":
    unittest.main()
