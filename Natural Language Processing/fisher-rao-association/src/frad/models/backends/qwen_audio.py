"""Qwen2-Audio backend: read the model's *actual* next-concept-token distribution.

This is the most faithful realisation of the theory: the manifold point is the
model's own predictive distribution over concept tokens, conditioned on audio.
For each clip we run one forward pass over an audio chat turn followed by a
decision prompt and read the logits of the first token of every concept at the
final position.  The softmax over those concept tokens (renormalised) is the
distribution whose Fisher-Rao geometry we analyse.

Notes
-----
* Qwen2-Audio is a 7B model.  On Apple Silicon it runs in bfloat16 on MPS at
  roughly one forward pass every 1-6 s -- an *offline* backend, while CLAP is
  the real-time one.  This is stated in the docs and reported in benchmarks.
* Concepts are scored by their first token.  ``prepare_concepts`` validates
  that concept tokens are unique; if not, it refuses to build an ambiguous
  manifold.  Full sequence scoring is intentionally out of scope for v1.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ...config import BackendConfig
from ...errors import BackendNotAvailableError
from ...types import AudioClip
from ...logging_utils import get_logger
from .base import AudioConceptBackend, BackendInfo, resolve_device

__all__ = ["QwenAudioBackend", "DEFAULT_QWEN_MODEL"]

DEFAULT_QWEN_MODEL = "Qwen/Qwen2-Audio-7B-Instruct"
logger = get_logger("backends.qwen")


class QwenAudioBackend(AudioConceptBackend):
    """Frozen Qwen2-Audio-Instruct used as a next-concept-token oracle."""

    name = "qwen_audio"
    default_temperature = 1.0

    def __init__(self, config: BackendConfig | None = None) -> None:
        config = config or BackendConfig(name="qwen_audio", model_id=DEFAULT_QWEN_MODEL)
        if config.model_id is None:
            config = config.model_copy(update={"model_id": DEFAULT_QWEN_MODEL})
        super().__init__(config)
        self.model_id = config.model_id or DEFAULT_QWEN_MODEL
        self.embedding_dim: int | None = None
        self._model = None
        self._processor = None
        self._torch = None
        self._concept_token_ids: np.ndarray | None = None
        self._anchor_cache: np.ndarray | None = None
        self._audio_token_cache: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------- lifecycle
    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError as exc:
            return False, f"missing dependency: {exc}. Install with: pip install 'fisher-rao-association[qwen]'"
        return True, "torch + transformers available (7B weights must be downloaded separately)"

    def load(self) -> None:
        if self._loaded:
            return
        import torch
        from transformers import Qwen2AudioForConditionalGeneration, Qwen2AudioProcessor

        self._torch = torch
        device = resolve_device(self.config.device)
        dtype = getattr(torch, self.config.dtype)
        if device == "cpu" and dtype != torch.float32:
            logger.warning("Qwen2-Audio on CPU uses float32 regardless of configured dtype")
            dtype = torch.float32
        logger.info("loading Qwen2-Audio %s on %s (%s)", self.model_id, device, str(dtype).replace("torch.", ""))
        self._processor = Qwen2AudioProcessor.from_pretrained(self.model_id)
        self._model = Qwen2AudioForConditionalGeneration.from_pretrained(self.model_id, dtype=dtype)
        self._model = self._model.to(device).eval()
        self.device = device
        self.dtype = str(dtype).replace("torch.", "")
        self.embedding_dim = None
        self._loaded = True
        logger.info("Qwen2-Audio ready")

    def clear_cache(self) -> None:
        self._audio_token_cache.clear()

    def close(self) -> None:
        self._model = None
        self._processor = None
        self._anchor_cache = None
        self._audio_token_cache.clear()
        if self._torch is not None and self.device == "mps":
            self._torch.mps.empty_cache()
        super().close()

    # -------------------------------------------------------------- concepts
    def prepare_concepts(self, concepts) -> None:
        self.ensure_loaded()
        if self.config.concept_scoring != "first_token":
            raise BackendNotAvailableError(
                "concept_scoring='sequence' is not implemented in v1; use the default 'first_token'"
            )
        tokenizer = self._processor.tokenizer
        ids: list[int] = []
        tokens: list[str] = []
        for concept in concepts:
            surface = concept.lm_token
            candidates = [f" {surface}", surface]
            chosen: int | None = None
            for candidate in candidates:
                encoded = tokenizer.encode(candidate, add_special_tokens=False)
                if len(encoded) == 1:
                    chosen = int(encoded[0])
                    break
            if chosen is None:
                encoded = tokenizer.encode(f" {surface}", add_special_tokens=False)
                chosen = int(encoded[0])
                logger.warning(
                    "concept %r is multi-token (%r); using its first token only",
                    concept.id,
                    tokenizer.convert_ids_to_tokens(encoded),
                )
            ids.append(chosen)
            tokens.append(tokenizer.decode([chosen]))
        duplicates: dict[int, list[str]] = {}
        for concept, token_id in zip(concepts, ids, strict=True):
            duplicates.setdefault(token_id, []).append(concept.id)
        collisions = {token_id: names for token_id, names in duplicates.items() if len(names) > 1}
        if collisions:
            detail = ", ".join(f"{tokenizer.decode([tid])!r}: {names}" for tid, names in collisions.items())
            raise BackendNotAvailableError(
                "concept vocabulary maps multiple concepts to the same first token; "
                f"fix the vocabulary (add a unique 'token:' per concept) -- collisions: {detail}"
            )
        self._concept_token_ids = np.asarray(ids, dtype=np.int64)
        self._concepts = concepts
        self._concept_fingerprint = concepts.fingerprint()
        self._anchor_cache = None
        logger.info("prepared %d Qwen concept tokens", len(ids))

    # --------------------------------------------------------------- helpers
    def _conversation(self, prompt: str, has_audio: bool) -> list[dict]:
        if has_audio:
            content = [{"type": "audio", "audio_url": "audio.wav"}, {"type": "text", "text": prompt}]
        else:
            content = [{"type": "text", "text": prompt}]
        return [{"role": "user", "content": content}]

    def _last_logits(self, encodings) -> "torch.Tensor":  # type: ignore[name-defined]
        """Run the model and return logits at the last non-padding position."""
        torch = self._torch
        assert torch is not None
        with torch.inference_mode():
            outputs = self._model(**encodings, use_cache=False)
        logits = outputs.logits.float()
        if logits.shape[0] == 1:
            return logits[:, -1]
        lengths = encodings["attention_mask"].sum(dim=1) - 1
        return torch.stack([logits[row, int(length)] for row, length in enumerate(lengths)], dim=0)

    def _gather_concept_logits(self, last_logits) -> np.ndarray:
        assert self._concept_token_ids is not None
        gathered = last_logits[:, self._concept_token_ids]
        return gathered.detach().cpu().numpy().astype(np.float64)

    def _forward_audio(self, clip: AudioClip) -> np.ndarray:
        prepared = self._prepare_clip(clip)
        prompt = self.config.decision_prompt
        text = self._processor.apply_chat_template(self._conversation(prompt, True), add_generation_prompt=True)
        encodings = self._processor(
            text=text,
            audio=prepared.waveform,
            sampling_rate=prepared.sample_rate,
            return_tensors="pt",
            padding=True,
        )
        encodings = {key: value.to(self.device) for key, value in encodings.items()}
        return self._gather_concept_logits(self._last_logits(encodings))[0]

    def _forward_audio_batch(self, clips: Sequence[AudioClip]) -> np.ndarray:
        prepared = [self._prepare_clip(clip) for clip in clips]
        prompt = self.config.decision_prompt
        texts = [
            self._processor.apply_chat_template(self._conversation(prompt, True), add_generation_prompt=True)
            for _ in prepared
        ]
        encodings = self._processor(
            text=texts,
            audio=[clip.waveform for clip in prepared],
            sampling_rate=prepared[0].sample_rate,
            return_tensors="pt",
            padding=True,
        )
        encodings = {key: value.to(self.device) for key, value in encodings.items()}
        return self._gather_concept_logits(self._last_logits(encodings))

    # --------------------------------------------------------------- compute
    def concept_logits(self, clips: Sequence[AudioClip]) -> np.ndarray:
        self._check_loaded()
        assert self._concept_token_ids is not None, "call prepare_concepts() first"
        if not clips:
            return np.zeros((0, len(self._concept_token_ids)))
        rows: list[np.ndarray] = []
        current: list[AudioClip] = []
        for clip in clips:
            current.append(clip)
            if len(current) >= max(1, self.config.batch_size):
                rows.extend(self._eval_batch(current))
                current = []
        if current:
            rows.extend(self._eval_batch(current))
        return np.vstack(rows)

    def _eval_batch(self, clips: list[AudioClip]) -> list[np.ndarray]:
        try:
            if len(clips) == 1:
                return [self._forward_audio(clips[0])]
            return list(self._forward_audio_batch(clips))
        except Exception as exc:  # pragma: no cover - device specific
            if len(clips) == 1:
                raise
            logger.warning("batched Qwen forward failed (%s); falling back to per-clip", exc)
            return [self._forward_audio(clip) for clip in clips]

    def embed_audio(self, clips: Sequence[AudioClip]) -> np.ndarray:
        """Mean-pooled audio-tower features (diagnostic only; not a text space)."""
        self._check_loaded()
        torch = self._torch
        assert torch is not None
        prepared = [self._prepare_clip(clip) for clip in clips]
        outputs = []
        for clip in prepared:
            key = clip.fingerprint()
            cached = self._audio_token_cache.get(key)
            if cached is not None:
                outputs.append(cached)
                continue
            prompt = self.config.decision_prompt
            text = self._processor.apply_chat_template(self._conversation(prompt, True), add_generation_prompt=True)
            encodings = self._processor(
                text=text, audio=clip.waveform, sampling_rate=clip.sample_rate, return_tensors="pt", padding=True
            )
            encodings = {name: value.to(self.device) for name, value in encodings.items()}
            with torch.inference_mode():
                audio_features = self._model.audio_tower(
                    input_features=encodings["input_features"],
                    attention_mask=encodings.get("feature_attention_mask"),
                ).last_hidden_state
            pooled = audio_features.float().mean(dim=1)[0].cpu().numpy()
            self._audio_token_cache[key] = pooled
            outputs.append(pooled)
        if not outputs:
            return np.zeros((0, 0))
        return np.stack(outputs, axis=0).astype(np.float64)

    def anchor_logits(self) -> np.ndarray:
        """Text-only concept neighbourhood: prompt with the concept phrase, no audio."""
        self._check_loaded()
        assert self._concepts is not None, "call prepare_concepts() first"
        if self._anchor_cache is not None:
            return self._anchor_cache
        assert self._concept_token_ids is not None
        rows: list[np.ndarray] = []
        batch_size = max(1, min(self.config.batch_size, 8))
        concepts = list(self._concepts)
        for start in range(0, len(concepts), batch_size):
            block = concepts[start : start + batch_size]
            texts = [
                self._processor.apply_chat_template(
                    self._conversation(
                        f"A sound of {concept.label} most strongly evokes the concept", has_audio=False
                    ),
                    add_generation_prompt=True,
                )
                for concept in block
            ]
            encodings = self._processor(text=texts, return_tensors="pt", padding=True)
            encodings = {key: value.to(self.device) for key, value in encodings.items()}
            rows.append(self._gather_concept_logits(self._last_logits(encodings)))
        self._anchor_cache = np.vstack(rows)
        return self._anchor_cache

    def info(self) -> BackendInfo:
        info = super().info()
        info.extra = {
            "model_id": self.model_id,
            "decision_prompt": self.config.decision_prompt,
            "concept_scoring": "first_token",
            "latency": "offline (seconds per clip)",
        }
        return info
