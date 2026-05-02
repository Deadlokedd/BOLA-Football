from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import aiomqtt
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from web.contracts import (
    AnalyzeFrameRequest,
    AnalyzeFrameResponse,
    CalibrationStatusResponse,
    FreezeFrameResponse,
    GraphPoint,
    RelayStatusResponse,
    SaveLiveBufferResponse,
)

from .service_client import DashboardServiceClient


log = logging.getLogger(__name__)


@dataclass(slots=True)
class DashboardSnapshot:
    library: dict[str, list[str]] = field(default_factory=dict)
    relay_status: RelayStatusResponse | None = None
    calibration_status: CalibrationStatusResponse = field(
        default_factory=CalibrationStatusResponse
    )
    graph_points: list[GraphPoint] = field(default_factory=list)
    graph_last_value: str = "--"
    last_error: str = ""


class _VideoLibraryEventHandler(FileSystemEventHandler):
    def __init__(self, runtime: DashboardRuntimeService) -> None:
        self._runtime = runtime

    def on_any_event(self, event) -> None:  # noqa: ANN001
        if event.is_directory or event.src_path.endswith((".mp4", ".webm", ".mov")):
            self._runtime.request_library_refresh()


class DashboardRuntimeService:
    def __init__(self) -> None:
        self._project_root = Path(__file__).resolve().parents[3]
        self._assets_videos_path = (
            self._project_root / "web" / "Web" / "assets" / "videos"
        )
        # Reflex compila assets/ a .web/public/ solo al arrancar; los MP4 guardados
        # en runtime no se copian. Espejamos via hardlink para que granian los sirva
        # sin necesidad de recompilar (y sin que un reload borre el estado).
        self._public_videos_path = (
            self._project_root / "web" / "Web" / ".web" / "public" / "videos"
        )
        self._loop: asyncio.AbstractEventLoop | None = None
        self._observer: Observer | None = None
        self._poll_task: asyncio.Task[None] | None = None
        self._library_refresh_task: asyncio.Task[None] | None = None
        self._mqtt_task: asyncio.Task[None] | None = None
        self._service_client = DashboardServiceClient()
        self._lock = asyncio.Lock()
        self._snapshot = DashboardSnapshot()
        self._status_poll_seconds = max(
            0.5,
            float(os.getenv("WEB_STATUS_POLL_SECONDS", "2")),
        )
        self._library_debounce_seconds = max(
            0.05,
            float(os.getenv("WEB_LIBRARY_DEBOUNCE_MS", "250")) / 1000.0,
        )
        self._mqtt_host = os.getenv("MQTT_HOST", "localhost")
        self._mqtt_port = int(os.getenv("MQTT_PORT", "1883"))

    async def start(self) -> None:
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
        await self._service_client.start()
        if self._observer is None:
            self._start_observer()
        if self._poll_task is None or self._poll_task.done():
            await self.refresh_library(force=True)
            await self.refresh_operational(force=True)
            self._poll_task = asyncio.create_task(self._poll_operational_state())
        if self._mqtt_task is None or self._mqtt_task.done():
            self._mqtt_task = asyncio.create_task(self._poll_graph_messages())

    async def ensure_started(self) -> None:
        await self.start()

    async def close(self) -> None:
        tasks = [self._poll_task, self._library_refresh_task, self._mqtt_task]
        self._poll_task = None
        self._library_refresh_task = None
        self._mqtt_task = None
        for task in tasks:
            if task is not None:
                task.cancel()
        for task in tasks:
            if task is not None:
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        observer = self._observer
        self._observer = None
        if observer is not None:
            observer.stop()
            observer.join(timeout=3)

        await self._service_client.close()

    async def refresh_library(self, *, force: bool = True) -> None:
        if not force and self._snapshot.library:
            return

        base_path = self._assets_videos_path
        directo_category = self._direct_live_category()
        nuevo_diccionario: dict[str, list[str]] = {}

        if base_path.exists():
            for carpeta in sorted(os.listdir(base_path)):
                ruta_carpeta = base_path / carpeta
                if not ruta_carpeta.is_dir() or carpeta == directo_category:
                    continue
                public_carpeta = self._public_videos_path / carpeta
                videos: list[str] = []
                for filename in os.listdir(ruta_carpeta):
                    if not (
                        filename.endswith((".mp4", ".webm", ".mov"))
                        and not filename.startswith(".")
                        and ".tmp." not in filename
                    ):
                        continue
                    videos.append(f"videos/{carpeta}/{filename}")
                    self._mirror_asset_to_public(
                        ruta_carpeta / filename, public_carpeta / filename
                    )
                if videos:
                    # Ascending order so a new save appends as the last tile
                    # (higher number) and previously-selected clips keep their index.
                    nuevo_diccionario[carpeta] = sorted(videos)

        async with self._lock:
            self._snapshot.library = nuevo_diccionario

    async def refresh_operational(self, *, force: bool = True) -> None:
        if not force and self._snapshot.relay_status is not None:
            return

        try:
            relay_status = await self._service_client.fetch_status()
            calibration_status = await self._service_client.fetch_calibration_status()
            last_error = relay_status.last_error
        except Exception as exc:  # noqa: BLE001
            relay_status = None
            calibration_status = CalibrationStatusResponse(
                status="error",
                message=str(exc),
            )
            last_error = str(exc)

        async with self._lock:
            self._snapshot.relay_status = relay_status
            self._snapshot.calibration_status = calibration_status
            self._snapshot.last_error = last_error

    async def get_snapshot(self) -> DashboardSnapshot:
        async with self._lock:
            return DashboardSnapshot(
                library=copy.deepcopy(self._snapshot.library),
                relay_status=(
                    self._snapshot.relay_status.model_copy(deep=True)
                    if self._snapshot.relay_status is not None
                    else None
                ),
                calibration_status=self._snapshot.calibration_status.model_copy(
                    deep=True
                ),
                graph_points=[point.model_copy(deep=True) for point in self._snapshot.graph_points],
                graph_last_value=self._snapshot.graph_last_value,
                last_error=self._snapshot.last_error,
            )

    async def start_streaming(self) -> RelayStatusResponse:
        payload = await self._service_client.start_streaming()
        async with self._lock:
            self._snapshot.relay_status = payload
        return payload

    async def start_calibration(self) -> CalibrationStatusResponse:
        payload = await self._service_client.start_calibration()
        async with self._lock:
            self._snapshot.calibration_status = payload
        return payload

    async def save_live_buffer(self) -> SaveLiveBufferResponse:
        payload = await self._service_client.save_live_buffer()
        if self._poll_task is None or self._poll_task.done():
            await self.refresh_operational(force=True)
        return payload

    async def analyze_frame(
        self,
        request: AnalyzeFrameRequest,
    ) -> AnalyzeFrameResponse:
        return await self._service_client.analyze_frame(request)

    async def freeze_frame(self, image_bytes: bytes) -> FreezeFrameResponse:
        return await self._service_client.freeze_frame(image_bytes)

    def request_library_refresh(self) -> None:
        if self._loop is None:
            return
        self._loop.call_soon_threadsafe(self._schedule_library_refresh)

    def _schedule_library_refresh(self) -> None:
        if self._library_refresh_task is not None and not self._library_refresh_task.done():
            return
        self._library_refresh_task = asyncio.create_task(self._debounced_library_refresh())

    async def _debounced_library_refresh(self) -> None:
        await asyncio.sleep(self._library_debounce_seconds)
        try:
            await self.refresh_library(force=True)
        except Exception as exc:  # noqa: BLE001
            log.warning("No se pudo refrescar la biblioteca de videos: %s", exc)

    async def _poll_operational_state(self) -> None:
        while True:
            try:
                await self.refresh_operational(force=True)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("No se pudo refrescar el estado operativo compartido: %s", exc)
            await asyncio.sleep(self._status_poll_seconds)

    async def _poll_graph_messages(self) -> None:
        while True:
            try:
                async with aiomqtt.Client(
                    self._mqtt_host,
                    port=self._mqtt_port,
                ) as client:
                    await client.subscribe("graph/data")
                    async for message in client.messages:
                        await self._consume_graph_message(message.payload.decode())
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("No se pudo mantener la escucha MQTT de la grafica: %s", exc)
                await asyncio.sleep(2)

    async def _consume_graph_message(self, payload: str) -> None:
        try:
            raw_data = json.loads(payload)
            point = GraphPoint.model_validate(raw_data)
        except (json.JSONDecodeError, ValueError):
            return

        async with self._lock:
            self._snapshot.graph_points.append(point)
            self._snapshot.graph_points = self._snapshot.graph_points[-60:]
            self._snapshot.graph_last_value = str(point.value)

    def _start_observer(self) -> None:
        self._assets_videos_path.mkdir(parents=True, exist_ok=True)
        observer = Observer()
        observer.schedule(
            _VideoLibraryEventHandler(self),
            path=str(self._assets_videos_path),
            recursive=True,
        )
        observer.start()
        self._observer = observer

    def _direct_live_category(self) -> str:
        return os.getenv("LIVE_BUFFER_CATEGORY", "directo").strip("/") or "directo"

    def _mirror_asset_to_public(self, src: Path, dst: Path) -> None:
        try:
            if dst.exists():
                return
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
        except FileExistsError:
            pass
        except OSError as exc:
            log.warning("No se pudo reflejar %s en %s: %s", src, dst, exc)


_RUNTIME_SERVICE: DashboardRuntimeService | None = None


def get_dashboard_runtime_service() -> DashboardRuntimeService:
    global _RUNTIME_SERVICE
    if _RUNTIME_SERVICE is None:
        _RUNTIME_SERVICE = DashboardRuntimeService()
    return _RUNTIME_SERVICE


async def close_dashboard_runtime_service() -> None:
    global _RUNTIME_SERVICE
    if _RUNTIME_SERVICE is None:
        return
    runtime = _RUNTIME_SERVICE
    _RUNTIME_SERVICE = None
    await runtime.close()
