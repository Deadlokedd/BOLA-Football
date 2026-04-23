from __future__ import annotations

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from web.Web.BOLA.runtime_service import DashboardRuntimeService
from web.contracts import CalibrationStatusResponse, RelayStatusResponse


class _FakeObserver:
    def stop(self) -> None:
        return None

    def join(self, timeout: float | None = None) -> None:
        del timeout
        return None


class DashboardRuntimeServiceTest(unittest.IsolatedAsyncioTestCase):
    async def test_start_reuses_single_background_tasks(self) -> None:
        runtime = DashboardRuntimeService()
        hold_event = asyncio.Event()

        async def _hold_forever() -> None:
            await hold_event.wait()

        def _install_fake_observer() -> None:
            runtime._observer = _FakeObserver()

        with patch.object(runtime, "_start_observer", side_effect=_install_fake_observer), patch.object(
            runtime._service_client,
            "start",
            new=AsyncMock(),
        ), patch.object(
            runtime._service_client,
            "close",
            new=AsyncMock(),
        ), patch.object(
            runtime._service_client,
            "fetch_status",
            new=AsyncMock(return_value=RelayStatusResponse()),
        ), patch.object(
            runtime._service_client,
            "fetch_calibration_status",
            new=AsyncMock(return_value=CalibrationStatusResponse()),
        ), patch.object(
            runtime,
            "_poll_operational_state",
            new=_hold_forever,
        ), patch.object(
            runtime,
            "_poll_graph_messages",
            new=_hold_forever,
        ):
            await runtime.start()
            first_poll_task = runtime._poll_task
            first_mqtt_task = runtime._mqtt_task
            first_observer = runtime._observer

            await runtime.start()

            self.assertIs(first_poll_task, runtime._poll_task)
            self.assertIs(first_mqtt_task, runtime._mqtt_task)
            self.assertIs(first_observer, runtime._observer)

            hold_event.set()
            await runtime.close()


if __name__ == "__main__":
    unittest.main()
