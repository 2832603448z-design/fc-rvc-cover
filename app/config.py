"""Configuration and NAS voice model discovery."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_VALID_VOICE_NAME_RE = re.compile(r"^[A-Za-z0-9._\-\u4e00-\u9fff]+$")


def _detect_default_device() -> str:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    return "cpu"


def _parse_int_env(name: str, default: int, min_value: Optional[int] = None) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    if min_value is not None and value < min_value:
        return default
    return value


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    models_root: Path
    device: str
    demucs_model: str
    demucs_segment: int
    demucs_shifts: int
    api_token: str
    max_upload_mb: int
    download_timeout_sec: int
    default_bitrate: str
    unload_after_request: bool

    @property
    def base_dir(self) -> Path:
        return self.models_root / "base"

    @property
    def voices_dir(self) -> Path:
        return self.models_root / "voices"

    @property
    def torch_cache_dir(self) -> Path:
        return self.models_root / "torch_cache"

    @property
    def xdg_cache_dir(self) -> Path:
        return self.models_root / "cache"

    @property
    def hf_cache_dir(self) -> Path:
        return self.models_root / "hf_cache"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def demucs_device_arg(self) -> str:
        return "cuda" if self.device.startswith("cuda") else "cpu"


def load_settings() -> Settings:
    models_root = Path(os.getenv("MODELS_ROOT", "/mnt/models")).expanduser()
    env_device = os.getenv("RVC_DEVICE", "").strip()
    device = env_device if env_device else _detect_default_device()

    return Settings(
        models_root=models_root,
        device=device,
        demucs_model=os.getenv("DEMUCS_MODEL", "htdemucs").strip() or "htdemucs",
        demucs_segment=_parse_int_env("DEMUCS_SEGMENT", 7, min_value=0),
        demucs_shifts=_parse_int_env("DEMUCS_SHIFTS", 1, min_value=1),
        api_token=os.getenv("API_TOKEN", "").strip(),
        max_upload_mb=_parse_int_env("MAX_UPLOAD_MB", 25, min_value=1),
        download_timeout_sec=_parse_int_env("DOWNLOAD_TIMEOUT_SEC", 45, min_value=5),
        default_bitrate=os.getenv("DEFAULT_BITRATE", "128k").strip() or "128k",
        unload_after_request=_parse_bool_env("UNLOAD_AFTER_REQUEST", False),
    )


settings = load_settings()


def _validate_voice_name(voice_name: str) -> str:
    cleaned = voice_name.strip()
    if not cleaned:
        raise ValueError("音色模型名称不能为空")
    if cleaned in {".", ".."} or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ValueError(f"非法的音色模型名称: {voice_name!r}")
    if not _VALID_VOICE_NAME_RE.match(cleaned):
        raise ValueError(f"音色模型名称包含不支持的字符: {voice_name!r}")
    return cleaned


def list_voices(models_root: Optional[Path] = None) -> list[dict[str, Optional[str]]]:
    """Scan `<models_root>/voices/` for subdirectories containing `.pth` files."""
    voices_dir = (models_root if models_root is not None else settings.models_root) / "voices"
    if not voices_dir.exists() or not voices_dir.is_dir():
        return []

    voices: list[dict[str, Optional[str]]] = []
    for entry in sorted(voices_dir.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir():
            continue
        pth_files = sorted(p for p in entry.iterdir() if p.is_file() and p.suffix.lower() == ".pth")
        if not pth_files:
            continue
        index_files = sorted(p for p in entry.iterdir() if p.is_file() and p.suffix.lower() == ".index")
        voices.append(
            {
                "name": entry.name,
                "pth": pth_files[0].name,
                "index": index_files[0].name if index_files else None,
            }
        )
    return voices


def resolve_voice(voice_name: str, models_root: Optional[Path] = None) -> tuple[Path, Optional[Path]]:
    """Resolve a voice name to its `.pth` weight path and optional `.index` path."""
    cleaned = _validate_voice_name(voice_name)
    voices_dir = (models_root if models_root is not None else settings.models_root) / "voices"
    voices_dir_resolved = voices_dir.resolve()
    target_dir = (voices_dir / cleaned).resolve()

    try:
        target_dir.relative_to(voices_dir_resolved)
    except ValueError as exc:
        raise ValueError(f"非法的音色模型路径: {voice_name!r}") from exc

    if not target_dir.exists() or not target_dir.is_dir():
        raise FileNotFoundError(f"未找到音色模型目录: {cleaned}（期望位于 {voices_dir / cleaned}）")

    pth_files = sorted(p for p in target_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pth")
    if not pth_files:
        raise FileNotFoundError(f"音色模型目录 {cleaned} 中未找到 .pth 文件")

    index_files = sorted(p for p in target_dir.iterdir() if p.is_file() and p.suffix.lower() == ".index")
    return pth_files[0], (index_files[0] if index_files else None)
