"""FastAPI entrypoint for Aliyun FC 3.0 GPU AI Cover service."""

from __future__ import annotations

import logging
import secrets
import tempfile
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.audio_utils import (
    AudioInputError,
    AudioTooLargeError,
    download_audio_from_url,
)
from app.config import list_voices, settings
from app.pipeline import ensure_base_models_linked, pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="FC RVC AI Cover Service",
    description="基于 Demucs + RVC + ffmpeg 的阿里云 FC 3.0 GPU 翻唱后端",
    version="1.0.0",
)

F0Method = Literal["rmvpe", "pm", "harvest", "crepe"]
BitrateOption = Literal["64k", "96k", "128k", "192k"]


class CoverUrlRequest(BaseModel):
    audio_url: str = Field(..., description="原曲音频 HTTP/HTTPS 下载链接")
    voice: str = Field(..., description="NAS /mnt/models/voices/ 下的音色目录名")
    pitch: int = Field(0, ge=-24, le=24, description="升降调（半音，男转女常为 +12，女转男常为 -12）")
    f0_method: F0Method = Field("rmvpe", description="音高提取算法")
    index_rate: float = Field(0.5, ge=0.0, le=1.0, description="index 特征检索权重")
    protect: float = Field(0.33, ge=0.0, le=0.5, description="清辅音和呼吸声保护")
    vocal_gain_db: float = Field(1.0, ge=-20.0, le=20.0, description="人声增益（dB）")
    inst_gain_db: float = Field(0.0, ge=-20.0, le=20.0, description="伴奏增益（dB）")
    max_duration_sec: int = Field(0, ge=0, le=600, description="最大处理时长（秒），0 表示不截断；QQ 语音建议 58")
    bitrate: BitrateOption = Field("128k", description="输出 MP3 码率")
    vocals_only: bool = Field(False, description="是否仅输出转换后的纯人声（不混伴奏）")


def verify_token(
    x_api_token: Optional[str] = Header(default=None, alias="X-API-Token"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> None:
    expected = settings.api_token
    if not expected:
        return

    provided = x_api_token.strip() if x_api_token else ""
    if not provided and authorization:
        scheme, _, value = authorization.partition(" ")
        if scheme.lower() == "bearer":
            provided = value.strip()

    if not provided or not secrets.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Unauthorized: invalid or missing API token")


def _get_gpu_status() -> dict[str, object]:
    cuda_available = False
    gpu_name: Optional[str] = None
    vram_total_mb: Optional[int] = None
    try:
        import torch  # type: ignore

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_total_mb = int(props.total_memory // (1024 * 1024))
    except Exception:
        pass
    return {
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "vram_total_mb": vram_total_mb,
    }


def _check_demucs_cache_ready() -> bool:
    ckpt_dir = settings.torch_cache_dir / "hub" / "checkpoints"
    if not ckpt_dir.exists() or not ckpt_dir.is_dir():
        return False
    return any(p.is_file() and p.suffix in {".th", ".pt"} for p in ckpt_dir.iterdir())


def _build_mp3_response(mp3_bytes: bytes, voice: str, timings: dict[str, float]) -> Response:
    stage_timing = (
        f"normalize={timings['normalize_s']},"
        f"separate={timings['separate_s']},"
        f"rvc={timings['rvc_s']},"
        f"mix={timings['mix_s']}"
    )
    return Response(
        content=mp3_bytes,
        media_type="audio/mpeg",
        headers={
            "Content-Disposition": 'attachment; filename="cover.mp3"',
            "X-Voice-Model": voice,
            "X-Process-Time": str(timings["total_s"]),
            "X-Stage-Timing": stage_timing,
        },
    )


def _execute_cover_job(
    *,
    audio_file_bytes: Optional[bytes],
    audio_filename: str,
    audio_url: Optional[str],
    voice: str,
    pitch: int,
    f0_method: str,
    index_rate: float,
    protect: float,
    vocal_gain_db: float,
    inst_gain_db: float,
    max_duration_sec: int,
    bitrate: str,
    vocals_only: bool,
) -> tuple[bytes, dict[str, float]]:
    with tempfile.TemporaryDirectory(prefix="fc_req_") as req_tmp:
        tmp_path = Path(req_tmp)
        suffix = Path(audio_filename).suffix.lower() if audio_filename else ".audio"
        if not suffix or len(suffix) > 10:
            suffix = ".audio"
        input_path = tmp_path / f"source{suffix}"

        if audio_file_bytes is not None:
            input_path.write_bytes(audio_file_bytes)
        elif audio_url is not None:
            download_audio_from_url(
                url=audio_url,
                dest_path=input_path,
                max_bytes=settings.max_upload_bytes,
                timeout=settings.download_timeout_sec,
            )
        else:
            raise AudioInputError("必须提供 audio_file 或 audio_url")

        return pipeline.run_cover(
            input_audio=input_path,
            voice=voice,
            pitch=pitch,
            f0_method=f0_method,
            index_rate=index_rate,
            protect=protect,
            vocal_gain_db=vocal_gain_db,
            inst_gain_db=inst_gain_db,
            max_duration_sec=max_duration_sec,
            bitrate=bitrate,
            vocals_only=vocals_only,
        )


@app.on_event("startup")
def on_startup() -> None:
    base_status = ensure_base_models_linked(settings)
    logger.info(
        "Service starting: models_root=%s device=%s demucs_model=%s segment=%d base_models=%s",
        settings.models_root,
        settings.device,
        settings.demucs_model,
        settings.demucs_segment,
        base_status,
    )


@app.get("/health")
def health() -> dict[str, object]:
    gpu_info = _get_gpu_status()
    base_models = {
        "hubert_base.pt": (settings.base_dir / "hubert_base.pt").exists(),
        "rmvpe.pt": (settings.base_dir / "rmvpe.pt").exists(),
    }
    voices = list_voices(settings.models_root)
    return {
        "status": "ok",
        **gpu_info,
        "device": settings.device,
        "nas_mounted": settings.models_root.exists(),
        "base_models": base_models,
        "demucs_cache_ready": _check_demucs_cache_ready(),
        "voices_count": len(voices),
    }


@app.get("/models", dependencies=[Depends(verify_token)])
def get_models() -> dict[str, object]:
    return {"voices": list_voices(settings.models_root)}


@app.post("/cover", dependencies=[Depends(verify_token)])
async def create_cover_multipart(
    voice: str = Form(..., description="音色目录名（位于 /mnt/models/voices/<voice>）"),
    audio_file: Optional[UploadFile] = File(default=None, description="上传的原曲音频文件"),
    audio_url: Optional[str] = Form(default=None, description="原曲音频 HTTP/HTTPS 链接"),
    pitch: int = Form(0, ge=-24, le=24),
    f0_method: F0Method = Form("rmvpe"),
    index_rate: float = Form(0.5, ge=0.0, le=1.0),
    protect: float = Form(0.33, ge=0.0, le=0.5),
    vocal_gain_db: float = Form(1.0, ge=-20.0, le=20.0),
    inst_gain_db: float = Form(0.0, ge=-20.0, le=20.0),
    max_duration_sec: int = Form(0, ge=0, le=600),
    bitrate: BitrateOption = Form("128k"),
    vocals_only: bool = Form(False),
) -> Response:
    has_file = audio_file is not None and bool(audio_file.filename)
    has_url = audio_url is not None and bool(audio_url.strip())
    if has_file == has_url:
        raise HTTPException(
            status_code=400,
            detail="请且仅请提供 audio_file（文件上传）或 audio_url（音频链接）之一",
        )

    file_bytes: Optional[bytes] = None
    filename = "source.audio"
    if has_file and audio_file is not None:
        filename = audio_file.filename or "source.audio"
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = await audio_file.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > settings.max_upload_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"上传音频超过最大限制（{settings.max_upload_mb} MB）",
                )
            chunks.append(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="上传的音频文件为空")
        file_bytes = b"".join(chunks)

    try:
        mp3_bytes, timings = await run_in_threadpool(
            _execute_cover_job,
            audio_file_bytes=file_bytes,
            audio_filename=filename,
            audio_url=audio_url.strip() if has_url and audio_url else None,
            voice=voice,
            pitch=pitch,
            f0_method=f0_method,
            index_rate=index_rate,
            protect=protect,
            vocal_gain_db=vocal_gain_db,
            inst_gain_db=inst_gain_db,
            max_duration_sec=max_duration_sec,
            bitrate=bitrate,
            vocals_only=vocals_only,
        )
    except AudioTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except (AudioInputError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Cover pipeline error")
        raise HTTPException(status_code=500, detail=f"翻唱处理失败: {exc}") from exc

    return _build_mp3_response(mp3_bytes, voice=voice.strip(), timings=timings)


@app.post("/cover/url", dependencies=[Depends(verify_token)])
async def create_cover_from_url(req: CoverUrlRequest) -> Response:
    try:
        mp3_bytes, timings = await run_in_threadpool(
            _execute_cover_job,
            audio_file_bytes=None,
            audio_filename="remote.audio",
            audio_url=req.audio_url,
            voice=req.voice,
            pitch=req.pitch,
            f0_method=req.f0_method,
            index_rate=req.index_rate,
            protect=req.protect,
            vocal_gain_db=req.vocal_gain_db,
            inst_gain_db=req.inst_gain_db,
            max_duration_sec=req.max_duration_sec,
            bitrate=req.bitrate,
            vocals_only=req.vocals_only,
        )
    except AudioTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except (AudioInputError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Cover URL pipeline error")
        raise HTTPException(status_code=500, detail=f"翻唱处理失败: {exc}") from exc

    return _build_mp3_response(mp3_bytes, voice=req.voice.strip(), timings=timings)
