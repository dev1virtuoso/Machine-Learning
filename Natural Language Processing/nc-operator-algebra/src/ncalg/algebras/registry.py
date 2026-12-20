"""Algebra registry and specification parsing.

Specs are short strings used in configs and on the command line::

    "s3"                  real group algebra R[S3]
    "quaternion"          Hamilton quaternions
    "matrix:4"            M_4(R)
    "weyl:q=3,p=1"        finite Weyl algebra with U V = e^{2 pi i/3} V U
    "weyl:3"              same, p defaults to 1

``build_algebra`` accepts a string, a mapping ``{"name": ..., ...}`` or an
already constructed :class:`~ncalg.algebras.base.Algebra`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ncalg.algebras.base import Algebra
from ncalg.algebras.matrix import MatrixAlgebra
from ncalg.algebras.quaternion import QuaternionAlgebra
from ncalg.algebras.s3 import GroupAlgebraS3
from ncalg.algebras.weyl import WeylAlgebra


def _parse_kv(parts: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in parts:
        if not part:
            continue
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
        else:
            out["default"] = part.strip()
    return out


def build_algebra(spec: str | Mapping[str, Any] | Algebra) -> Algebra:
    """Construct an algebra from a specification."""
    if isinstance(spec, Algebra):
        return spec
    if isinstance(spec, Mapping):
        name = str(spec.get("name", spec.get("type", ""))).lower()
        if name in {"s3", "group_s3", "r[s3]"}:
            return GroupAlgebraS3()
        if name in {"quaternion", "quat", "h"}:
            return QuaternionAlgebra()
        if name in {"matrix", "m"}:
            return MatrixAlgebra(int(spec.get("n", 4)))
        if name in {"weyl", "torus"}:
            return WeylAlgebra(int(spec.get("q", 3)), int(spec.get("p", 1)))
        raise ValueError(f"unknown algebra spec: {spec!r}")

    text = str(spec).strip().lower()
    if text in {"s3", "s_3", "group_s3", "r[s3]"}:
        return GroupAlgebraS3()
    if text in {"quaternion", "quat", "h"}:
        return QuaternionAlgebra()
    if text.startswith("matrix"):
        rest = text.split(":", 1)[1] if ":" in text else ""
        kv = _parse_kv(rest.split(","))
        n = int(kv.get("n", kv.get("default", 4)))
        return MatrixAlgebra(n)
    if text.startswith(("weyl", "torus")):
        rest = text.split(":", 1)[1] if ":" in text else ""
        kv = _parse_kv(rest.split(","))
        if "default" in kv and "q" not in kv:
            kv["q"] = kv.pop("default")
        return WeylAlgebra(int(kv.get("q", 3)), int(kv.get("p", 1)))
    raise ValueError(
        f"unknown algebra spec {spec!r}; expected one of 's3', 'quaternion', 'matrix:<n>', 'weyl:q=<q>,p=<p>'"
    )


def available_algebras() -> list[str]:
    return ["s3", "quaternion", "matrix:4", "weyl:q=3,p=1"]
