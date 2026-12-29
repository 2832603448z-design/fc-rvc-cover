"""Low-VRAM AI cover pipeline: Demucs (subprocess) -> RVC -> ffmpeg mix."""

from __future__ import annotations

import gc
import inspect
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

from app.audio_utils import mix_and_export_mp3, normalize_input_audio
from app.config import Settings, resolve_voice, settings

logger = logging.getLogger(__name__)


def _clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def _ensure_symlink(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        try:
            if dst.resolve() == src.resolve():
                return
        except OSError:
            pass
        dst.unlink(missing_ok=True)
    elif dst.exists():
        return

    try:
        os.symlink(str(src), str(dst))
        logger.info("Linked base model: %s -> %s", dst, src)
    except OSError as exc:
        logger.warning("Failed to symlink %s -> %s: %s", dst, src, exc)


def ensure_base_models_linked(cfg: Settings = settings) -> dict[str, bool]:
    """Ensure NAS base models (`hubert_base.pt`, `rmvpe.pt`) are visible to rvc-python offline."""
    os.environ.setdefault("TORCH_HOME", str(cfg.torch_cache_dir))
    os.environ.setdefault("XDG_CACHE_HOME", str(cfg.xdg_cache_dir))
    os.environ.setdefault("HF_HOME", str(cfg.hf_cache_dir))
    os.environ.setdefault("rmvpe_root", str(cfg.base_dir))
    os.environ.setdefault("weight_root", str(cfg.voices_dir))

    hubert_src = cfg.base_dir / "hubert_base.pt"
    rmvpe_src = cfg.base_dir / "rmvpe.pt"
    status = {
        "hubert_base.pt": hubert_src.exists(),
        "rmvpe.pt": rmvpe_src.exists(),
    }

    try:
        import rvc_python  # type: ignore

        pkg_base_dir = Path(rvc_python.__file__).resolve().parent / "base_model"
        pkg_base_dir.mkdir(parents=True, exist_ok=True)
        _ensure_symlink(hubert_src, pkg_base_dir / "hubert_base.pt")
        _ensure_symlink(rmvpe_src, pkg_base_dir / "rmvpe.pt")
    except ImportError:
        logger.debug("rvc_python not installed in current environment; skipping symlink step")
    except Exception as exc:
        logger.warning("Error linking rvc_python base models: %s", exc)

    return status


class CoverPipeline:
    """Thread-safe, VRAM-conscious Demucs + RVC + ffmpeg pipeline."""

    def __init__(self, cfg: Settings = settings) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self._rvc: Any = None
        self._loaded_voice: Optional[str] = None
        self._base_models_checked = False

    def _prepare_env(self) -> None:
        if not self._base_models_checked:
            ensure_base_models_linked(self.cfg)
            self._base_models_checked = True

    def separate_vocals(self, input_wav: Path, out_dir: Path) -> tuple[Path, Path]:
        """Run Demucs in an isolated subprocess so 100% of its CUDA VRAM is freed on exit."""
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "demucs",
            "-n",
            self.cfg.demucs_model,
            "--two-stems=vocals",
            "-d",
            self.cfg.demucs_device_arg,
            "--out",
            str(out_dir),
            "--shifts",
            str(self.cfg.demucs_shifts),
        ]
        if self.cfg.demucs_segment > 0:
            cmd.extend(["--segment", str(self.cfg.demucs_segment)])
        cmd.append(str(input_wav))

        env = os.environ.copy()
        env.setdefault("TORCH_HOME", str(self.cfg.torch_cache_dir))
        env.setdefault("XDG_CACHE_HOME", str(self.cfg.xdg_cache_dir))
        env.setdefault("HF_HOME", str(self.cfg.hf_cache_dir))

        logger.info("Running Demucs subprocess: %s", " ".join(cmd))
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            stderr_tail = (proc.stderr or proc.stdout or "").strip()[-1000:]
            raise RuntimeError(f"Demucs 人声分离失败 (code={proc.returncode}): {stderr_tail}")

        stem_dir = out_dir / self.cfg.demucs_model / input_wav.stem
        vocals_path = stem_dir / "vocals.wav"
        inst_path = stem_dir / "no_vocals.wav"
        if not vocals_path.exists() or not inst_path.exists():
            # Fallback glob in case Demucs alters output directory naming
            found_vocals = list(out_dir.rglob("vocals.wav"))
            found_inst = list(out_dir.rglob("no_vocals.wav"))
            if found_vocals and found_inst:
                return found_vocals[0], found_inst[0]
            raise RuntimeError(f"Demucs 输出文件缺失: 期望 {vocals_path} 和 {inst_path}")

        return vocals_path, inst_path

    def _get_rvc(self) -> Any:
        if self._rvc is None:
            from rvc_python.infer import RVCInference  # type: ignore

            logger.info("Initializing RVCInference on device=%s", self.cfg.device)
            init_sig = inspect.signature(RVCInference.__init__)
            init_kwargs: dict[str, Any] = {"device": self.cfg.device}
            if "models_dir" in init_sig.parameters and self.cfg.voices_dir.exists():
                init_kwargs["models_dir"] = str(self.cfg.voices_dir)
            self._rvc = RVCInference(**init_kwargs)
        return self._rvc

    def _unload_voice(self) -> None:
        if self._rvc is not None and hasattr(self._rvc, "unload_model"):
            try:
                self._rvc.unload_model()
            except Exception as exc:
                logger.debug("unload_model ignored error: %s", exc)
        self._loaded_voice = None
        _clear_cuda_cache()

    def _load_voice_if_needed(self, voice_name: str, pth_path: Path, index_path: Optional[Path]) -> Any:
        rvc = self._get_rvc()
        if self._loaded_voice == voice_name:
            return rvc

        if self._loaded_voice is not None:
            logger.info("Switching voice model: %s -> %s", self._loaded_voice, voice_name)
            self._unload_voice()

        logger.info("Loading RVC model %s (%s, index=%s)", voice_name, pth_path, index_path)
        sig = inspect.signature(rvc.load_model)
        kwargs: dict[str, Any] = {}
        if "index_path" in sig.parameters and index_path is not None:
            kwargs["index_path"] = str(index_path)

        rvc.load_model(str(pth_path), **kwargs)

        # Older rvc-python versions store index_path via set_params or attribute instead of load_model arg
        if index_path is not None and "index_path" not in sig.parameters:
            if hasattr(rvc, "index_path"):
                rvc.index_path = str(index_path)
            elif hasattr(rvc, "set_params"):
                param_sig = inspect.signature(rvc.set_params)
                if "index_path" in param_sig.parameters:
                    rvc.set_params(index_path=str(index_path))

        self._loaded_voice = voice_name
        return rvc

    def _apply_rvc_params(
        self,
        rvc: Any,
        pitch: int,
        f0_method: str,
        index_rate: float,
        protect: float,
        index_path: Optional[Path],
    ) -> dict[str, Any]:
        """Apply inference parameters compatibly across rvc-python 0.1.x signatures."""
        desired = {
            "f0up_key": int(pitch),
            "f0_up_key": int(pitch),
            "f0method": f0_method,
            "f0_method": f0_method,
            "index_rate": float(index_rate) if index_path is not None else 0.0,
            "filter_radius": 3,
            "resample_sr": 0,
            "rms_mix_rate": 0.25,
            "protect": float(protect),
        }
        if hasattr(rvc, "set_params"):
            sig = inspect.signature(rvc.set_params)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if has_var_kw:
                filtered = {
                    "f0up_key": int(pitch),
                    "f0method": f0_method,
                    "index_rate": float(index_rate) if index_path is not None else 0.0,
                    "filter_radius": 3,
                    "resample_sr": 0,
                    "rms_mix_rate": 0.25,
                    "protect": float(protect),
                }
            else:
                filtered = {k: v for k, v in desired.items() if k in sig.parameters}
            if filtered:
                rvc.set_params(**filtered)
            return filtered
        return desired

    def convert_vocals(
        self,
        vocals_wav: Path,
        output_wav: Path,
        voice_name: str,
        pth_path: Path,
        index_path: Optional[Path],
        pitch: int = 0,
        f0_method: str = "rmvpe",
        index_rate: float = 0.5,
        protect: float = 0.33,
    ) -> Path:
        """Convert separated vocals using RVC."""
        rvc = self._load_voice_if_needed(voice_name, pth_path, index_path)
        self._apply_rvc_params(
            rvc=rvc,
            pitch=pitch,
            f0_method=f0_method,
            index_rate=index_rate,
            protect=protect,
            index_path=index_path,
        )

        output_wav.parent.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Running RVC inference: voice=%s pitch=%d f0=%s index_rate=%.2f protect=%.2f",
            voice_name,
            pitch,
            f0_method,
            index_rate,
            protect,
        )
        rvc.infer_file(str(vocals_wav), str(output_wav))

        if not output_wav.exists() or output_wav.stat().st_size == 0:
            raise RuntimeError("RVC 推理输出的人声文件为空")

        if self.cfg.unload_after_request:
            self._unload_voice()
        else:
            _clear_cuda_cache()

        return output_wav

    def run_cover(
        self,
        input_audio: Path,
        voice: str,
        pitch: int = 0,
        f0_method: str = "rmvpe",
        index_rate: float = 0.5,
        protect: float = 0.33,
        vocal_gain_db: float = 1.0,
        inst_gain_db: float = 0.0,
        max_duration_sec: int = 0,
        bitrate: str = "128k",
        vocals_only: bool = False,
        fade_out_sec: float = 0.0,
    ) -> tuple[bytes, dict[str, float]]:
        """Execute full AI cover pipeline under a mutex lock and return (mp3_bytes, timings)."""
        pth_path, index_path = resolve_voice(voice, models_root=self.cfg.models_root)

        with self._lock:
            self._prepare_env()
            t_start = time.perf_counter()

            with tempfile.TemporaryDirectory(prefix="fc_cover_") as tmp_dir_str:
                tmp_dir = Path(tmp_dir_str)
                normalized_wav = tmp_dir / "input.wav"
                demucs_out_dir = tmp_dir / "demucs_out"
                rvc_out_wav = tmp_dir / "rvc_vocals.wav"
                final_mp3 = tmp_dir / "cover.mp3"

                t0 = time.perf_counter()
                normalize_input_audio(
                    input_audio, normalized_wav, max_duration_sec=max_duration_sec
                )
                normalize_s = time.perf_counter() - t0

                t1 = time.perf_counter()
                vocals_wav, inst_wav = self.separate_vocals(normalized_wav, demucs_out_dir)
                separate_s = time.perf_counter() - t1

                # Ensure GPU memory is tidy after Demucs subprocess returns
                _clear_cuda_cache()

                t2 = time.perf_counter()
                self.convert_vocals(
                    vocals_wav=vocals_wav,
                    output_wav=rvc_out_wav,
                    voice_name=voice.strip(),
                    pth_path=pth_path,
                    index_path=index_path,
                    pitch=pitch,
                    f0_method=f0_method,
                    index_rate=index_rate,
                    protect=protect,
                )
                rvc_s = time.perf_counter() - t2

                t3 = time.perf_counter()
                mix_and_export_mp3(
                    vocals_path=rvc_out_wav,
                    inst_path=None if vocals_only else inst_wav,
                    out_mp3=final_mp3,
                    vocal_gain_db=vocal_gain_db,
                    inst_gain_db=inst_gain_db,
                    bitrate=bitrate,
                    fade_out_sec=fade_out_sec,
                    vocals_only=vocals_only,
                )
                mix_s = time.perf_counter() - t3

                mp3_bytes = final_mp3.read_bytes()

            total_s = time.perf_counter() - t_start
            timings = {
                "normalize_s": round(normalize_s, 2),
                "separate_s": round(separate_s, 2),
                "rvc_s": round(rvc_s, 2),
                "mix_s": round(mix_s, 2),
                "total_s": round(total_s, 2),
            }
            logger.info("Cover done for voice=%s timings=%s size=%d", voice, timings, len(mp3_bytes))
            return mp3_bytes, timings


pipeline = CoverPipeline(settings)
