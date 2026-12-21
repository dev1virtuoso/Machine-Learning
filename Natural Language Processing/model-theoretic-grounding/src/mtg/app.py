"""The reusable application object shared by the CLI, the HTTP API and tests.

``GroundingSystem`` owns the long-lived resources: the lexicon, the frozen
encoder, the probe bundle and the world registry.  Everything that needs to
ground a sentence goes through :meth:`GroundingSystem.ground`.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .backends.base import Backend, BackendUnavailable, GenerationUnavailable
from .backends.registry import build_backend
from .config import Config
from .data import read_jsonl
from .grounding import Grounder, GroundingConfig, GroundingResult
from .lexicon import Lexicon, load_lexicon
from .model import Model
from .parser import ChartParser, ParseResult
from .probes.bundle import ProbeBundle
from .terms import beta_normalize
from .types import E, T
from .worlds import World, induct_model

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

logger = logging.getLogger(__name__)


@dataclass
class SystemStatus:
    lexicon: Dict[str, Any]
    backend: Dict[str, Any]
    probes: Optional[Dict[str, Any]]
    worlds: int
    data: Dict[str, Any]
    config: Dict[str, Any]

    def to_json(self) -> Dict[str, Any]:
        return {
            "lexicon": self.lexicon,
            "backend": self.backend,
            "probes": self.probes,
            "worlds": self.worlds,
            "data": self.data,
            "config": self.config,
        }


class GroundingSystem:
    """Grounded semantic checking for a lexicon, a model and a probe bundle."""

    def __init__(
        self,
        lexicon: Lexicon,
        backend: Optional[Backend] = None,
        bundle: Optional[ProbeBundle] = None,
        config: Optional[Config] = None,
        worlds: Optional[Iterable[World]] = None,
    ) -> None:
        self.lexicon = lexicon
        self.backend = backend
        # A bundle trained on a different encoder cannot be applied; degrade to
        # the exact symbolic checker instead of failing the whole system.
        if bundle is not None and backend is not None:
            expected = backend.hidden_size * len(bundle.layers)
            if bundle.feature_dim != expected:
                logger.warning(
                    "probe bundle expects %d features but backend %r provides %d; "
                    "running without probes (use a matching --probes directory or retrain)",
                    bundle.feature_dim,
                    backend.name,
                    expected,
                )
                bundle = None
        self.bundle = bundle
        self.config = config or Config()
        self.parser = ChartParser(lexicon, max_parses=self.config.get("grounding.max_parses", 8))
        self.grounder = Grounder(
            lexicon,
            backend=backend,
            bundle=bundle,
            config=GroundingConfig(
                max_parses=self.config.get("grounding.max_parses", 8),
                use_probes=self.config.get("grounding.use_probes", True)
                and bundle is not None,
                use_type_probe_for_parse_selection=self.config.get(
                    "grounding.use_type_probe_for_parse_selection", True
                ),
                type_weight=self.config.get("grounding.type_weight", 1.0),
                verity_threshold=self.config.get("grounding.verity_threshold", 0.5),
                uncertainty_band=self.config.get("grounding.uncertainty_band", 0.0),
            ),
            parser=self.parser,
        )
        self.worlds: Dict[str, World] = {}
        for world in worlds or ():
            self.worlds[world.world_id] = world
        self.data_stats: Dict[str, Any] = {}

    # -- construction ------------------------------------------------------
    @classmethod
    def create(
        cls,
        config: Optional[Config] = None,
        load_model: bool = True,
        load_probes: bool = True,
        load_data: bool = True,
    ) -> "GroundingSystem":
        config = config or Config()
        lexicon = load_lexicon(config.path("paths.lexicon"))
        backend: Optional[Backend] = None
        if load_model:
            try:
                backend = build_backend(config.section("backend"))
            except BackendUnavailable:
                if config.get("backend.kind") == "qwen":
                    raise
                backend = None
        bundle: Optional[ProbeBundle] = None
        probes_dir = config.path("paths.probes")
        if load_probes and (probes_dir / "probe_bundle.json").exists():
            bundle = ProbeBundle.load(probes_dir)
            if bundle.lexicon_checksum and bundle.lexicon_checksum != lexicon.checksum():
                logger.warning(
                    "probe bundle was trained on lexicon %s but the active lexicon is %s; "
                    "metrics and type predictions may be stale (retrain with `mtg train`)",
                    bundle.lexicon_checksum,
                    lexicon.checksum(),
                )
        worlds: List[World] = []
        stats: Dict[str, Any] = {}
        if load_data:
            data_dir = config.path("paths.data")
            world_file = data_dir / "worlds.jsonl"
            if world_file.exists():
                worlds = [World.from_json(row) for row in read_jsonl(world_file)]
                manifest = data_dir / "manifest.json"
                if manifest.exists():
                    import json

                    stats = json.loads(manifest.read_text(encoding="utf-8"))
        system = cls(lexicon, backend, bundle, config, worlds)
        system.data_stats = stats
        return system

    # -- capabilities ------------------------------------------------------
    @property
    def has_probes(self) -> bool:
        return self.bundle is not None and self.backend is not None

    def require_world(self, world_id: Optional[str] = None) -> World:
        if world_id and world_id in self.worlds:
            return self.worlds[world_id]
        if world_id:
            raise KeyError(f"unknown world {world_id!r}")
        if not self.worlds:
            raise KeyError("no worlds loaded; create one first")
        return next(iter(self.worlds.values()))

    def add_world(self, world: World) -> World:
        self.worlds[world.world_id] = world
        return world

    # -- operations --------------------------------------------------------
    def parse(self, text: str) -> ParseResult:
        return self.parser.parse(text)

    def ground(
        self,
        text: str,
        world: Optional[World] = None,
        world_id: Optional[str] = None,
        use_probes: Optional[bool] = None,
    ) -> GroundingResult:
        world = world or self.require_world(world_id)
        return self.grounder.ground(text, world, use_probes=use_probes)

    def verify(self, facts: Sequence[str], claim: str, world_id: str = "induced") -> GroundingResult:
        """Induce a model from atomic facts, then ground the claim against it."""
        model, ledger = induct_model(facts, self.lexicon, self.parser, world_id=world_id)
        world = World(
            world_id=world_id,
            model=model,
            facts=list(facts),
            metadata={"induced": ledger.to_json()},
        )
        result = self.grounder.ground(claim, world)
        result.probe = {**result.probe, "induction": ledger.to_json()}
        return result

    def ground_text(self, paragraph: str, world: World) -> List[GroundingResult]:
        """Ground every sentence in a paragraph (used by the generation filter)."""
        sentences = [s.strip() for s in SENTENCE_SPLIT.split(paragraph.strip()) if s.strip()]
        return [self.ground(s, world) for s in sentences]

    def generate(
        self,
        prompt: str,
        world: World,
        max_new_tokens: int = 64,
        verify: bool = True,
    ) -> Dict[str, Any]:
        """Generate a continuation with the frozen model and ground it."""
        if self.backend is None or not self.backend.supports_generation:
            raise GenerationUnavailable("the active backend cannot generate text")
        world_context = world.context_text()
        full_prompt = (
            f"{world_context}\n\nWrite one short sentence about this world.\n{prompt}"
        )
        completions = self.backend.generate([full_prompt], max_new_tokens=max_new_tokens)
        text = completions[0]
        claims: List[Dict[str, Any]] = []
        if verify:
            for sentence in [s for s in SENTENCE_SPLIT.split(text) if s.strip()]:
                result = self.ground(sentence, world)
                claims.append(
                    {
                        "text": sentence.strip(),
                        "status": result.status,
                        "reason": result.reason,
                        "lf": result.lf,
                        "scores": result.scores,
                    }
                )
        return {"prompt": prompt, "completion": text, "claims": claims}

    # -- introspection -----------------------------------------------------
    def status(self) -> SystemStatus:
        return SystemStatus(
            lexicon=self.lexicon.stats(),
            backend=self.backend.info() if self.backend else {"kind": "none"},
            probes=self.bundle.info() if self.bundle else None,
            worlds=len(self.worlds),
            data=dict(self.data_stats),
            config=self.config.describe(),
        )

    def selftest(self) -> List[str]:
        """Cheap invariants that must hold for the system to be trustworthy.

        Builds a fixed miniature model and checks that the whole chain
        (lexicon -> parse -> beta reduction -> model evaluation) returns the
        expected verdict for true, false, presupposition-failure and
        ungrammatical sentences.
        """

        problems: List[str] = []
        problems.extend(self.lexicon.validate())

        model = Model(name="selftest")
        for name in ("anna", "ben"):
            model.add_entity(name)
        for noun in ("man", "woman", "doctor"):
            model.declare(noun, E >> T)
        model.declare("run", E >> T)
        model.declare("like", E >> (E >> T))
        model.assert_tuple("man", "anna")
        model.assert_tuple("man", "ben")
        model.assert_tuple("woman", "anna")
        model.assert_tuple("run", "anna")
        model.assert_tuple("run", "ben")
        model.assert_tuple("like", "anna", "ben")
        problems.extend(model.validate())

        expectations = {
            "Anna runs.": "true",
            "Anna does not run.": "false",
            "Every man runs.": "true",
            "No woman runs.": "false",
            "Anna likes Ben.": "true",
            "Anna likes Anna.": "false",
            "The doctor runs.": "undefined",
            "Hugo runs.": "undefined",
        }
        for sentence, expected in expectations.items():
            parsed = self.parser.parse(sentence)
            if not parsed.ok:
                problems.append(f"selftest sentence does not parse: {sentence}")
                continue
            check = model.check(beta_normalize(parsed.best.term))
            if check.status != expected:
                problems.append(
                    f"selftest verdict mismatch for {sentence!r}: "
                    f"expected {expected}, got {check.status} ({check.reason})"
                )
        for sentence in ("Anna likes runs.", "Every tall runs.", "The runs sleeps."):
            if self.parser.parse(sentence).ok:
                problems.append(f"ungrammatical sentence was accepted: {sentence}")
        return problems
