"""Backend interface for frozen language-model encoders.

A backend turns text into per-token hidden states.  Nothing else in the system
depends on *which* model produced them: the probe layer is trained on whatever
representations the backend exposes, which is what makes the grounding layer
portable across base models.

Only a small set of layers is kept by default.  Materialising all 25 layers of
a 0.5B model for a batch of long contexts costs hundreds of megabytes, while
the probes only need one or two layers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


class BackendUnavailable(RuntimeError):
    """Raised when a backend cannot be constructed (missing model, no GPU, ...)."""


class GenerationUnavailable(RuntimeError):
    """Raised when generation is requested from an encoder-only backend."""


@dataclass
class Encoded:
    """Hidden states for one text.

    ``hidden`` maps layer index -> tensor of shape ``(n_tokens, hidden_size)``.
    ``offsets`` gives each token's character span in the original ``text``.
    """

    text: str
    tokens: List[str]
    offsets: List[Tuple[int, int]]
    hidden: Dict[int, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def n_tokens(self) -> int:
        return len(self.tokens)

    def token_span_for_chars(self, start: int, end: int) -> Tuple[int, int]:
        """Token index range overlapping the character range ``[start, end)``."""
        first: Optional[int] = None
        last: Optional[int] = None
        for index, (tok_start, tok_end) in enumerate(self.offsets):
            if tok_end <= start or tok_start >= end:
                continue
            if first is None:
                first = index
            last = index
        if first is None:
            return (0, 0)
        return (first, last + 1)


class Backend:
    """Abstract encoder backend."""

    name: str = "base"
    hidden_size: int = 0
    n_layers: int = 0
    layers: Sequence[int] = ()
    supports_generation: bool = False
    device: str = "cpu"

    def encode(self, texts: Sequence[str], keep_tail: bool = False) -> List[Encoded]:
        raise NotImplementedError

    def generate(self, prompts: Sequence[str], max_new_tokens: int = 64) -> List[str]:
        raise GenerationUnavailable(f"{self.name} does not support generation")

    def info(self) -> Dict[str, Any]:
        return {
            "kind": self.name,
            "hidden_size": self.hidden_size,
            "n_layers": self.n_layers,
            "layers": list(self.layers),
            "device": self.device,
            "supports_generation": self.supports_generation,
        }
