"""Safe audio download, normalization, mixing, and probing utilities."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


class AudioInputError(ValueError):
    """Raised when the provided audio input is invalid."""


class AudioTooLargeError(ValueError):
    """Raised when the downloaded/uploaded audio exceeds the configured limit."""


def _validate_http_url(url: str) -> str:
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise AudioInputError("audio_url 必须是有效的 http 或 https 链接")
    return cleaned


def download_audio_from_url(url: str, dest_path: Path, max_bytes: int, timeout: int) -> Path:
    """Stream-download an audio file from an HTTP(S) URL with size enforcement."""
    import httpx  # lazy import so local stdlib tests don't require httpx

    cleaned_url = _validate_http_url(url)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; FC-RVC-Cover/1.0; +https://github.com/)"
        )
    }

    total_written = 0
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout, headers=headers) as client:
            with client.stream("GET", cleaned_url) as resp:
                if resp.status_code != 200:
                    raise AudioInputError(f"下载音频失败，HTTP 状态码: {resp.status_code}")

                content_length = resp.headers.get("content-length")
                if content_length:
                    try:
                        if int(content_length) > max_bytes:
                            raise AudioTooLargeError(
                                f"远程音频大小超过限制（最大 {max_bytes // (1024 * 1024)} MB）"
                            )
                    except ValueError:
                        pass

                with dest_path.open("wb") as fp:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        if not chunk:
                            continue
                        total_written += len(chunk)
                        if total_written > max_bytes:
                            raise AudioTooLargeError(
                                f"远程音频大小超过限制（最大 {max_bytes // (1024 * 1024)} MB）"
                            )
                        fp.write(chunk)
    except (AudioInputError, AudioTooLargeError):
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        raise
    except httpx.TimeoutException as exc:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        raise AudioInputError(f"下载音频超时（>{timeout}s）") from exc
    except httpx.HTTPError as exc:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        raise AudioInputError(f"下载音频网络错误: {exc}") from exc

    if total_written == 0:
        dest_path.unlink(missing_ok=True)
        raise AudioInputError("下载到的音频文件为空")

    return dest_path


def _run_ffmpeg(cmd: list[str], step_name: str) -> None:
    logger.debug("Running %s: %s", step_name, " ".join(cmd))
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        stderr_tail = (proc.stderr or "").strip()[-800:]
        raise RuntimeError(f"{step_name} 失败 (code={proc.returncode}): {stderr_tail}")


def build_normalize_command(src: Path, dst_wav: Path, max_duration_sec: int = 0) -> list[str]:
    """Build ffmpeg command that converts any input audio to stereo 44.1kHz PCM WAV."""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
    ]
    if max_duration_sec and max_duration_sec > 0:
        cmd.extend(["-t", str(int(max_duration_sec))])
    cmd.extend(
        [
            "-vn",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(dst_wav),
        ]
    )
    return cmd


def normalize_input_audio(src: Path, dst_wav: Path, max_duration_sec: int = 0) -> Path:
    """Convert source audio to stereo 44.1kHz WAV and optionally trim BEFORE GPU inference."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_normalize_command(src, dst_wav, max_duration_sec=max_duration_sec)
    _run_ffmpeg(cmd, "ffmpeg 输入音频规范化")
    if not dst_wav.exists() or dst_wav.stat().st_size == 0:
        raise RuntimeError("规范化后的音频文件为空，请检查源音频格式")
    return dst_wav


def build_mix_filter_complex(
    vocal_gain_db: float = 1.0,
    inst_gain_db: float = 0.0,
    fade_out_sec: float = 0.0,
    duration_sec: float = 0.0,
    vocals_only: bool = False,
) -> str:
    """Build ffmpeg filter graph string for mixing or vocals-only export."""
    fade_filter = ""
    if fade_out_sec > 0.0 and duration_sec > fade_out_sec:
        fade_start = max(0.0, duration_sec - fade_out_sec)
        fade_filter = f",afade=t=out:st={fade_start:.2f}:d={fade_out_sec:.2f}"

    if vocals_only:
        return (
            f"[0:a]volume={vocal_gain_db:+.2f}dB,"
            f"alimiter=limit=0.95{fade_filter}[out]"
        )

    return (
        f"[0:a]volume={vocal_gain_db:+.2f}dB[v];"
        f"[1:a]volume={inst_gain_db:+.2f}dB[i];"
        f"[v][i]amix=inputs=2:duration=longest:dropout_transition=2:normalize=0,"
        f"alimiter=limit=0.95{fade_filter}[out]"
    )


def build_mix_command(
    vocals_path: Path,
    inst_path: Optional[Path],
    out_mp3: Path,
    vocal_gain_db: float = 1.0,
    inst_gain_db: float = 0.0,
    bitrate: str = "128k",
    fade_out_sec: float = 0.0,
    duration_sec: float = 0.0,
    vocals_only: bool = False,
) -> list[str]:
    """Build ffmpeg command to mix RVC vocals with accompaniment and encode to MP3."""
    use_vocals_only = vocals_only or inst_path is None
    filter_complex = build_mix_filter_complex(
        vocal_gain_db=vocal_gain_db,
        inst_gain_db=inst_gain_db,
        fade_out_sec=fade_out_sec,
        duration_sec=duration_sec,
        vocals_only=use_vocals_only,
    )

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(vocals_path),
    ]
    if not use_vocals_only and inst_path is not None:
        cmd.extend(["-i", str(inst_path)])

    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[out]",
            "-c:a",
            "libmp3lame",
            "-b:a",
            bitrate,
            "-ar",
            "44100",
            "-ac",
            "2",
            str(out_mp3),
        ]
    )
    return cmd


def get_audio_duration(path: Path) -> float:
    """Return audio duration in seconds using ffprobe; returns 0.0 on failure."""
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return 0.0
        raw = (proc.stdout or "").strip()
        return max(0.0, float(raw)) if raw else 0.0
    except Exception:
        return 0.0


def mix_and_export_mp3(
    vocals_path: Path,
    inst_path: Optional[Path],
    out_mp3: Path,
    vocal_gain_db: float = 1.0,
    inst_gain_db: float = 0.0,
    bitrate: str = "128k",
    fade_out_sec: float = 0.0,
    vocals_only: bool = False,
) -> Path:
    """Mix converted vocals with instrumental track and export MP3."""
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    duration_sec = 0.0
    if fade_out_sec > 0.0:
        duration_sec = get_audio_duration(
            vocals_path if (vocals_only or inst_path is None) else inst_path
        )

    cmd = build_mix_command(
        vocals_path=vocals_path,
        inst_path=inst_path,
        out_mp3=out_mp3,
        vocal_gain_db=vocal_gain_db,
        inst_gain_db=inst_gain_db,
        bitrate=bitrate,
        fade_out_sec=fade_out_sec,
        duration_sec=duration_sec,
        vocals_only=vocals_only,
    )
    _run_ffmpeg(cmd, "ffmpeg 混音与 MP3 编码")
    if not out_mp3.exists() or out_mp3.stat().st_size == 0:
        raise RuntimeError("混音输出的 MP3 文件为空")
    return out_mp3
