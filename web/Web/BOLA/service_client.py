from __future__ import annotations

import os
from typing import TypeVar

import httpx

from web.contracts import (
    AnalyzeFrameRequest,
    AnalyzeFrameResponse,
    CalibrationStatusResponse,
    ContractModel,
    FreezeFrameResponse,
    RelayStatusResponse,
    SaveLiveBufferResponse,
)


ModelT = TypeVar("ModelT", bound=ContractModel)


class DashboardServiceClient:
    def __init__(self) -> None:
        self._youtube_base_url = os.getenv(
            "YOUTUBE_SERVICE_URL",
            "http://localhost:8003",
        ).rstrip("/")
        self._timecutter_base_url = os.getenv(
            "TIMECUTTER_SERVICE_URL",
            "http://localhost:8001",
        ).rstrip("/")
        self._timeout_seconds = float(os.getenv("WEB_SERVICE_TIMEOUT_SECONDS", "15"))
        self._client: httpx.AsyncClient | None = None

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout_seconds)

    async def close(self) -> None:
        client = self._client
        self._client = None
        if client is not None:
            await client.aclose()

    async def fetch_status(self) -> RelayStatusResponse:
        return await self._request_model(
            "GET",
            f"{self._youtube_base_url}/status",
            RelayStatusResponse,
            retries=1,
        )

    async def fetch_calibration_status(self) -> CalibrationStatusResponse:
        return await self._request_model(
            "GET",
            f"{self._youtube_base_url}/calibration/status",
            CalibrationStatusResponse,
            retries=1,
        )

    async def start_streaming(self) -> RelayStatusResponse:
        return await self._request_model(
            "POST",
            f"{self._youtube_base_url}/start",
            RelayStatusResponse,
        )

    async def start_calibration(self) -> CalibrationStatusResponse:
        return await self._request_model(
            "POST",
            f"{self._youtube_base_url}/calibration/start",
            CalibrationStatusResponse,
        )

    async def save_live_buffer(self) -> SaveLiveBufferResponse:
        return await self._request_model(
            "POST",
            f"{self._youtube_base_url}/live-buffer/save",
            SaveLiveBufferResponse,
            timeout=max(self._timeout_seconds, 60.0),
        )

    async def analyze_frame(
        self,
        request: AnalyzeFrameRequest,
    ) -> AnalyzeFrameResponse:
        return await self._request_model(
            "POST",
            f"{self._timecutter_base_url}/analyze-frame",
            AnalyzeFrameResponse,
            json=request.model_dump(exclude_none=True),
            timeout=max(self._timeout_seconds, 60.0),
        )

    async def freeze_frame(self, image_bytes: bytes) -> FreezeFrameResponse:
        return await self._request_model(
            "POST",
            f"{self._youtube_base_url}/freeze-frame",
            FreezeFrameResponse,
            content=image_bytes,
            headers={"Content-Type": "image/jpeg"},
            timeout=max(self._timeout_seconds, 10.0),
        )

    async def _request_model(
        self,
        method: str,
        url: str,
        model_type: type[ModelT],
        *,
        retries: int = 0,
        timeout: float | None = None,
        **kwargs,
    ) -> ModelT:
        client = await self._ensure_client()
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            try:
                response = await client.request(method, url, timeout=timeout, **kwargs)
                response.raise_for_status()
                return model_type.model_validate(response.json())
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                if attempt >= retries:
                    break
        assert last_exc is not None
        raise RuntimeError(f"No se pudo completar {method} {url}: {last_exc}") from last_exc

    async def _ensure_client(self) -> httpx.AsyncClient:
        await self.start()
        assert self._client is not None
        return self._client
