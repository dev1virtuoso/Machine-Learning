"""CLAP backend: contrastive audio-text embeddings (LAION CLAP).

CLAP gives a *shared* audio/text embedding space, so the conditional concept
distribution is zero-shot:

    logits_c(audio) = cos( f_audio(audio), f_text(concept_c) )

with the text side averaged over prompt templates and L2-normalised.  This is
the practical real-time backend: one 512-d embedding per clip, cosine scores,
sub-millisecond association queries after encoding.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ...config import BackendConfig
from ...errors import BackendNotAvailableError
from ...types import AudioClip
from ...logging_utils import get_logger
from ...utils import chunked
from .base import AudioConceptBackend, BackendInfo, normalise_rows, resolve_device

__all__ = ["ClapBackend", "DEFAULT_CLAP_MODEL"]

DEFAULT_CLAP_MODEL = "laion/clap-htsat-unfused"
logger = get_logger("backends.clap")


class ClapBackend(AudioConceptBackend):
    """Frozen LAION-CLAP audio-text encoder."""

    name = "clap"
    default_temperature = 1.0 / 18.66  # native logit_scale of laion/clap-htsat-unfused

    def __init__(self, config: BackendConfig | None = None) -> None:
        config = config or BackendConfig(name="clap", model_id=DEFAULT_CLAP_MODEL)
        if config.model_id is None:
            config = config.model_copy(update={"model_id": DEFAULT_CLAP_MODEL})
        super().__init__(config)
        self.model_id = config.model_id or DEFAULT_CLAP_MODEL
        self.embedding_dim: int | None = None
        self._model = None
        self._processor = None
        self._concept_embeddings: np.ndarray | None = None
        self._audio_cache: dict[str, np.ndarray] = {}
        self._torch = None

    # ------------------------------------------------------------- lifecycle
    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError as exc:
            return False, f"missing dependency: {exc}. Install with: pip install 'fisher-rao-association[clap]'"
        return True, "torch + transformers available"

    def load(self) -> None:
        if self._loaded:
            return
        import torch
        from transformers import ClapModel, ClapProcessor

        self._torch = torch
        device = resolve_device(self.config.device)
        dtype = getattr(torch, self.config.dtype) if self.config.dtype != "float32" else torch.float32
        if device == "cpu" and dtype != torch.float32:
            logger.warning("CLAP on CPU uses float32 regardless of configured dtype")
            dtype = torch.float32
        logger.info("loading CLAP %s on %s (%s)", self.model_id, device, str(dtype).replace("torch.", ""))
        self._processor = ClapProcessor.from_pretrained(self.model_id)
        self._model = ClapModel.from_pretrained(self.model_id, dtype=dtype)
        self._model = self._model.to(device).eval()
        self.device = device
        self.dtype = str(dtype).replace("torch.", "")
        self.embedding_dim = int(self._model.config.projection_dim)
        if hasattr(self._model, "logit_scale_a"):
            scale = float(self._model.logit_scale_a.exp().detach().cpu())
            if scale > 1.0:
                self.default_temperature = 1.0 / scale
        self._loaded = True
        logger.info("CLAP ready: dim=%d, native temperature=%.4f", self.embedding_dim, self.default_temperature)

    def clear_cache(self) -> None:
        self._audio_cache.clear()

    def close(self) -> None:
        self._model = None
        self._processor = None
        self._audio_cache.clear()
        super().close()

    # -------------------------------------------------------------- concepts
    def prepare_concepts(self, concepts) -> None:
        self.ensure_loaded()
        concept_prompts = concepts.all_prompts()
        flat = [prompt for prompts in concept_prompts for prompt in prompts]
        embeddings = self.embed_text(flat)
        assert embeddings is not None
        per_concept = []
        cursor = 0
        for prompts in concept_prompts:
            block = embeddings[cursor : cursor + len(prompts)]
            cursor += len(prompts)
            mean = block.mean(axis=0)
            per_concept.append(mean)
        self._concept_embeddings = normalise_rows(np.stack(per_concept, axis=0))
        self._concepts = concepts
        self._concept_fingerprint = concepts.fingerprint()
        logger.info("prepared %d concept embeddings from %d prompts", len(concepts), len(flat))

    # --------------------------------------------------------------- compute
    def _to_tensor(self, array: np.ndarray):
        return self._torch.as_tensor(array).to(self.device)

    def embed_audio(self, clips: Sequence[AudioClip]) -> np.ndarray:
        self._check_loaded()
        assert self._processor is not None and self._model is not None
        prepared = [self._prepare_clip(clip) for clip in clips]
        outputs = np.zeros((len(prepared), int(self.embedding_dim or 0)), dtype=np.float64)
        missing: list[int] = []
        for row, clip in enumerate(prepared):
            cached = self._audio_cache.get(clip.fingerprint())
            if cached is None:
                missing.append(row)
            else:
                outputs[row] = cached
        if missing:
            for batch in chunked(missing, max(1, self.config.batch_size)):
                audios = [prepared[i].waveform for i in batch]
                with self._torch.inference_mode():
                    inputs = self._processor(audio=audios, sampling_rate=prepared[batch[0]].sample_rate, return_tensors="pt")
                    inputs = {key: value.to(self.device) for key, value in inputs.items()}
                    features = self._model.get_audio_features(**inputs).pooler_output
                features = normalise_rows(features.float().cpu().numpy())
                for local, row in enumerate(batch):
                    outputs[row] = features[local]
                    self._audio_cache[prepared[row].fingerprint()] = features[local]
        return outputs

    def embed_text(self, texts: Sequence[str]) -> np.ndarray:
        self._check_loaded()
        assert self._processor is not None and self._model is not None
        outputs: list[np.ndarray] = []
        for batch in chunked(list(range(len(texts))), max(1, self.config.batch_size)):
            batch_texts = [texts[i] for i in batch]
            with self._torch.inference_mode():
                inputs = self._processor(text=batch_texts, return_tensors="pt", padding=True)
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                features = self._model.get_text_features(**inputs).pooler_output
            outputs.append(normalise_rows(features.float().cpu().numpy()))
        if not outputs:
            return np.zeros((0, int(self.embedding_dim or 0)))
        return np.concatenate(outputs, axis=0)

    def concept_logits(self, clips: Sequence[AudioClip]) -> np.ndarray:
        if self._concept_embeddings is None:
            raise BackendNotAvailableError("concept embeddings are missing; call prepare_concepts()")
        audio = self.embed_audio(clips)
        return audio @ self._concept_embeddings.T

    def anchor_logits(self) -> np.ndarray:
        if self._concept_embeddings is None:
            raise BackendNotAvailableError("concept embeddings are missing; call prepare_concepts()")
        return self._concept_embeddings @ self._concept_embeddings.T

    def concept_embeddings(self) -> np.ndarray | None:
        return None if self._concept_embeddings is None else self._concept_embeddings.copy()

    def info(self) -> BackendInfo:
        info = super().info()
        info.extra = {
            "model_id": self.model_id,
            "native_temperature": self.default_temperature,
            "embedding_dim": self.embedding_dim,
        }
        return info
