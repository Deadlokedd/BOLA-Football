"""Shared bridge between web microservices and the vision worker."""

from .client import VisionBridgeClient, get_vision_bridge

__all__ = ["VisionBridgeClient", "get_vision_bridge"]
