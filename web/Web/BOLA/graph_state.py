from __future__ import annotations

import asyncio
import logging
import os

import reflex as rx
from reflex.utils.prerequisites import get_app

from .runtime_service import get_dashboard_runtime_service


log = logging.getLogger(__name__)


class GraficaState(rx.State):
    datos: list[dict[str, float | int | str]] = []
    ultimo_valor: str = "--"
    escuchando: bool = False
    graph_sync_active: bool = False

    def _client_is_connected(self) -> bool:
        client_token = getattr(
            getattr(self.router, "session", None),
            "client_token",
            "",
        )
        if not client_token:
            return False
        try:
            app = get_app().app
        except Exception:  # noqa: BLE001
            return True
        token_manager = getattr(getattr(app, "event_namespace", None), "_token_manager", None)
        token_to_socket = getattr(token_manager, "token_to_socket", None)
        if token_to_socket is None:
            return True
        return client_token in token_to_socket

    async def _apply_graph_snapshot(
        self,
        puntos: list[dict[str, float | int | str]],
        ultimo_valor: str,
    ) -> None:
        changed_data = puntos != self.datos
        changed_value = ultimo_valor != self.ultimo_valor
        if not (changed_data or changed_value):
            return
        async with self:
            if changed_data:
                self.datos = puntos
            if changed_value:
                self.ultimo_valor = ultimo_valor

    async def _run_graph_sync_loop(self, *, poll_interval_seconds: float | None = None) -> None:
        if poll_interval_seconds is None:
            poll_interval_seconds = max(
                0.5,
                float(os.getenv("WEB_GRAPH_SYNC_POLL_SECONDS", "2.0")),
            )
        runtime = get_dashboard_runtime_service()
        await runtime.ensure_started()
        try:
            while True:
                async with self:
                    if not self.graph_sync_active:
                        break
                if not self._client_is_connected():
                    break
                snapshot = await runtime.get_snapshot()
                async with self:
                    if not self.graph_sync_active:
                        break
                if not self._client_is_connected():
                    break
                await self._apply_graph_snapshot(
                    [
                        {"time": point.time, "value": point.value}
                        for point in snapshot.graph_points
                    ],
                    snapshot.graph_last_value,
                )
                await asyncio.sleep(poll_interval_seconds)
        finally:
            if self._client_is_connected():
                async with self:
                    self.escuchando = False

    @rx.event(background=True)
    async def start_graph_sync(self):
        async with self:
            self.graph_sync_active = True
            if self.escuchando:
                return
            self.escuchando = True

        await self._run_graph_sync_loop()

    @rx.event
    def stop_graph_sync(self):
        self.graph_sync_active = False
