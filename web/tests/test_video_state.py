from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
import time

from web.Web.BOLA.graph_state import GraficaState
from web.Web.BOLA.video_state import (
    VideoState,
    describe_live_buffer_window,
    extract_live_buffer_saved_count,
    parse_arbitration_capture_payload,
    should_keep_selected_video,
)
from web.contracts import CalibrationStatusResponse, LiveBufferStatus, RelayStatusResponse


class VideoStateHelpersTest(unittest.TestCase):
    def test_should_keep_selected_video_when_latest_saved_clip_not_yet_in_library(self) -> None:
        self.assertTrue(
            should_keep_selected_video(
                "videos/arbitraje/clip.mp4",
                "videos/arbitraje/clip.mp4",
                set(),
                False,
            )
        )

    def test_parse_arbitration_capture_payload_surfaces_player_errors(self) -> None:
        current_time, error = parse_arbitration_capture_payload(
            {"error": "No hay reproductor"}
        )

        self.assertIsNone(current_time)
        self.assertEqual(error, "No hay reproductor")

    def test_parse_arbitration_capture_payload_accepts_numeric_time(self) -> None:
        current_time, error = parse_arbitration_capture_payload({"current_time": 1.75})

        self.assertEqual(current_time, 1.75)
        self.assertIsNone(error)

    def test_describe_live_buffer_window_uses_available_seconds(self) -> None:
        self.assertEqual(
            describe_live_buffer_window(37.0, 120.0),
            "Guardando los últimos 37 segundos disponibles...",
        )

    def test_extract_live_buffer_saved_count_reads_nested_field(self) -> None:
        payload = {"live_buffer": {"saved_count": "5"}}

        self.assertEqual(extract_live_buffer_saved_count(payload), 5)


class VideoStateLifecycleTest(unittest.IsolatedAsyncioTestCase):
    async def test_apply_library_snapshot_keeps_saved_clip_selected_until_library_refresh(self) -> None:
        state = VideoState(_reflex_internal_init=True)
        state.video_actual = "videos/arbitraje/clip.mp4"
        state.video_actual_url = "/videos/arbitraje/clip.mp4"
        state.latest_saved_clip = "videos/arbitraje/clip.mp4"

        with patch.object(
            VideoState,
            "_asset_relative_to_absolute",
            return_value="/tmp/clip.mp4",
        ):
            await state._apply_library_snapshot({})

        self.assertEqual(state.video_actual, "videos/arbitraje/clip.mp4")
        self.assertEqual(state.video_actual_url, "/videos/arbitraje/clip.mp4")

    async def test_capture_from_player_error_updates_ui_without_analysis(self) -> None:
        state = VideoState(_reflex_internal_init=True)
        runtime = SimpleNamespace(analyze_frame=AsyncMock())

        with patch(
            "web.Web.BOLA.video_state.get_dashboard_runtime_service",
            return_value=runtime,
        ):
            await state.capturar_frame_desde_reproductor(
                {"error": "No se encontró el reproductor."}
            )

        runtime.analyze_frame.assert_not_called()
        self.assertEqual(state.ui_status_message, "No se encontró el reproductor.")

    async def test_operational_snapshot_updates_latest_saved_clip_without_autoselecting(self) -> None:
        state = VideoState(_reflex_internal_init=True)
        state.latest_saved_clip = "videos/arbitraje/clip_prev.mp4"
        state.video_actual = ""
        state.video_actual_url = ""
        state.biblioteca = {
            "arbitraje": ["videos/arbitraje/clip_new.mp4"],
        }

        await state._apply_operational_snapshot(
            RelayStatusResponse(
                live_buffer=LiveBufferStatus(
                    latest_saved_clip="videos/arbitraje/clip_new.mp4",
                    saved_count=1,
                ),
            ),
            CalibrationStatusResponse(),
            "",
        )

        self.assertEqual(state.latest_saved_clip, "videos/arbitraje/clip_new.mp4")
        self.assertEqual(state.video_actual, "")
        self.assertEqual(state.video_actual_url, "")

    async def test_operational_snapshot_ignores_stale_saving_status(self) -> None:
        state = VideoState(_reflex_internal_init=True)
        state.biblioteca = {
            "arbitraje": ["videos/arbitraje/clip_new.mp4"],
        }
        state.live_buffer_saved_count = 2
        state.live_buffer_saving = False
        state.latest_saved_clip = "videos/arbitraje/clip_new.mp4"
        state.video_actual = "videos/arbitraje/clip_new.mp4"
        state.video_actual_url = "/videos/arbitraje/clip_new.mp4?t=abc"

        await state._apply_operational_snapshot(
            RelayStatusResponse(
                live_buffer=LiveBufferStatus(
                    latest_saved_clip="videos/arbitraje/clip_old.mp4",
                    saved_count=1,
                    saving=True,
                ),
            ),
            CalibrationStatusResponse(),
            "",
        )

        self.assertFalse(state.live_buffer_saving)
        self.assertEqual(state.latest_saved_clip, "videos/arbitraje/clip_new.mp4")
        self.assertEqual(state.video_actual, "videos/arbitraje/clip_new.mp4")

    async def test_operational_snapshot_ignores_recent_stale_saving_flag_with_same_count(self) -> None:
        state = VideoState(_reflex_internal_init=True)
        state.biblioteca = {
            "arbitraje": ["videos/arbitraje/clip_new.mp4"],
        }
        state.live_buffer_saved_count = 2
        state.live_buffer_saving = False
        state.live_buffer_last_save_completed_at = time.monotonic()
        state.latest_saved_clip = "videos/arbitraje/clip_new.mp4"
        state.video_actual = "videos/arbitraje/clip_new.mp4"
        state.video_actual_url = "/videos/arbitraje/clip_new.mp4?t=abc"

        await state._apply_operational_snapshot(
            RelayStatusResponse(
                live_buffer=LiveBufferStatus(
                    latest_saved_clip="videos/arbitraje/clip_new.mp4",
                    saved_count=2,
                    saving=True,
                ),
            ),
            CalibrationStatusResponse(),
            "",
        )

        self.assertFalse(state.live_buffer_saving)

    async def test_operational_snapshot_does_not_autoselect_clip_missing_from_library(self) -> None:
        state = VideoState(_reflex_internal_init=True)
        state.video_actual = ""
        state.video_actual_url = ""
        state.biblioteca = {}

        await state._apply_operational_snapshot(
            RelayStatusResponse(
                live_buffer=LiveBufferStatus(
                    latest_saved_clip="videos/arbitraje/clip_deleted.mp4",
                    saved_count=2,
                ),
            ),
            CalibrationStatusResponse(),
            "",
        )

        self.assertEqual(state.video_actual, "")
        self.assertEqual(state.video_actual_url, "")

    async def test_live_sync_loop_stops_when_requested(self) -> None:
        state = VideoState(_reflex_internal_init=True)
        state.live_sync_active = True
        state.background_started = True
        runtime = SimpleNamespace(
            get_snapshot=AsyncMock(
                return_value=SimpleNamespace(
                    library={},
                    relay_status=None,
                    calibration_status=CalibrationStatusResponse(),
                    last_error="",
                )
            )
        )

        async def _stop_after_first_apply(*args, **kwargs) -> None:
            del args, kwargs
            state.live_sync_active = False

        with patch.object(VideoState, "_sync_from_runtime", new=AsyncMock()), patch(
            "web.Web.BOLA.video_state.get_dashboard_runtime_service",
            return_value=runtime,
        ), patch.object(VideoState, "_client_is_connected", return_value=True), patch.object(
            VideoState,
            "_apply_library_snapshot",
            new=AsyncMock(),
        ), patch.object(
            VideoState,
            "_apply_operational_snapshot",
            new=AsyncMock(side_effect=_stop_after_first_apply),
        ):
            await state._run_live_sync_loop(poll_interval_seconds=0)

        self.assertFalse(state.background_started)


class GuardarClipArbitrajeTest(unittest.IsolatedAsyncioTestCase):
    async def test_ignores_reentrant_click_while_save_in_progress(self) -> None:
        state = VideoState(_reflex_internal_init=True)
        state.live_buffer_saving = True

        runtime = SimpleNamespace(save_live_buffer=AsyncMock())
        with patch(
            "web.Web.BOLA.video_state.get_dashboard_runtime_service",
            return_value=runtime,
        ):
            await state._do_save_clip_arbitraje()

        runtime.save_live_buffer.assert_not_called()

    async def test_success_path_keeps_clip_deselected(self) -> None:
        state = VideoState(_reflex_internal_init=True)
        payload = SimpleNamespace(clip_path="videos/arbitraje/clip_fresh.mp4")
        runtime = SimpleNamespace(save_live_buffer=AsyncMock(return_value=payload))

        with patch(
            "web.Web.BOLA.video_state.get_dashboard_runtime_service",
            return_value=runtime,
        ), patch.object(
            VideoState,
            "_wait_until_saved_clip_visible",
            new=AsyncMock(return_value=True),
        ):
            await state._do_save_clip_arbitraje()

        self.assertEqual(state.video_actual, "")
        self.assertEqual(state.video_actual_url, "")
        self.assertEqual(state.latest_saved_clip, "videos/arbitraje/clip_fresh.mp4")
        self.assertFalse(state.live_buffer_saving)
        self.assertEqual(state.live_buffer_saved_count, 1)

    async def test_empty_clip_path_marks_status_without_selecting_video(self) -> None:
        state = VideoState(_reflex_internal_init=True)
        payload = SimpleNamespace(clip_path="")
        runtime = SimpleNamespace(save_live_buffer=AsyncMock(return_value=payload))

        with patch(
            "web.Web.BOLA.video_state.get_dashboard_runtime_service",
            return_value=runtime,
        ):
            await state._do_save_clip_arbitraje()

        self.assertEqual(state.video_actual, "")
        self.assertEqual(state.video_actual_url, "")
        self.assertFalse(state.live_buffer_saving)
        self.assertIn("sin un clip válido", state.ui_status_message)

    async def test_borrar_clip_clears_latest_saved_clip_and_public_mirror(self) -> None:
        state = VideoState(_reflex_internal_init=True)
        ruta = "videos/arbitraje/clip_fresh.mp4"
        state.video_actual = ruta
        state.video_actual_url = f"/{ruta}"
        state.latest_saved_clip = ruta

        with TemporaryDirectory() as tmp_dir:
            assets_path = Path(tmp_dir) / "assets_clip.mp4"
            public_path = Path(tmp_dir) / "public_clip.mp4"
            assets_path.write_bytes(b"asset")
            public_path.write_bytes(b"public")

            with patch.object(
                VideoState,
                "_asset_relative_to_absolute",
                return_value=str(assets_path),
            ), patch.object(
                VideoState,
                "_asset_relative_to_public_absolute",
                return_value=str(public_path),
            ), patch.object(
                VideoState,
                "actualizar_biblioteca",
                new=AsyncMock(),
            ):
                await state.borrar_clip(ruta)

        self.assertFalse(assets_path.exists())
        self.assertFalse(public_path.exists())
        self.assertEqual(state.video_actual, "")
        self.assertEqual(state.video_actual_url, "")
        self.assertEqual(state.latest_saved_clip, "")


class GraphStateLifecycleTest(unittest.IsolatedAsyncioTestCase):
    async def test_graph_sync_loop_stops_when_requested(self) -> None:
        state = GraficaState(_reflex_internal_init=True)
        state.graph_sync_active = True
        state.escuchando = True
        runtime = SimpleNamespace(
            ensure_started=AsyncMock(),
            get_snapshot=AsyncMock(
                return_value=SimpleNamespace(graph_points=[], graph_last_value="9")
            ),
        )

        async def _stop_after_first_apply(*args, **kwargs) -> None:
            del args, kwargs
            state.graph_sync_active = False

        with patch(
            "web.Web.BOLA.graph_state.get_dashboard_runtime_service",
            return_value=runtime,
        ), patch.object(
            GraficaState,
            "_client_is_connected",
            return_value=True,
        ), patch.object(
            GraficaState,
            "_apply_graph_snapshot",
            new=AsyncMock(side_effect=_stop_after_first_apply),
        ):
            await state._run_graph_sync_loop(poll_interval_seconds=0)

        self.assertFalse(state.escuchando)


if __name__ == "__main__":
    unittest.main()
