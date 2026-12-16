"""The local AI stack: a local model on an NVIDIA GPU, LiteLLM as the gateway to local and cloud models, and Open WebUI,
in Docker, shared on a tailnet.

The commands (cli.py) are the public interface. What this module exports is internal: it may change
in any release. Modules starting with _ are internal too.
"""

from ._errors import CommandFailed, ModelhearthError, NotRunning, SettingsError
from ._http import Http, Response
from ._models import BasaltModel, ExpertCache, GatewayModel, VllmModel
from ._report import Level, Line, OnLine, Report
from ._runner import Completed, Runner
from ._settings import (
    ClientKey,
    CosignPin,
    DockerSettings,
    ExtensionRef,
    ImageRef,
    LiteLLMSettings,
    ModelSettings,
    OpenWebUISettings,
    Part,
    Settings,
    TailnetSettings,
    VllmSettings,
    VramGuard,
    load_settings,
)
from ._stack import Stack
from ._types import BenchResult, PartStatus, PinResult, Share

__all__ = [
    "ModelhearthError", "BasaltModel", "BenchResult", "ClientKey", "CommandFailed", "Completed", "CosignPin",
    "DockerSettings",
    "ExpertCache", "ExtensionRef", "GatewayModel", "Http", "ImageRef", "Level", "Line", "LiteLLMSettings",
    "ModelSettings", "NotRunning", "OnLine", "OpenWebUISettings", "Part", "PartStatus", "PinResult", "Report",
    "Response", "Runner", "Settings", "SettingsError", "Share", "Stack", "TailnetSettings", "VllmModel",
    "VllmSettings", "VramGuard", "load_settings",
]
