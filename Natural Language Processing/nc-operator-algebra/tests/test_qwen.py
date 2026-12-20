"""Offline Qwen integration test on a tiny randomly initialised Qwen2 model.

No network and no pretrained weights are required: the point is to verify the
Qwen code path (hidden states -> operator map -> ordered product -> readout ->
head / prefix generation) and checkpoint round-tripping.
"""

from __future__ import annotations

import pytest

pytest.importorskip("transformers")

from ncalg.qwen_experiments import qwen_smoke  # noqa: E402


def test_qwen_smoke_matrix():
    result = qwen_smoke(algebra="matrix:2")
    assert result["params"]["trainable"] > 0
    assert result["generated_shape"][0] > 0
    assert result["loss"] > 0


def test_qwen_smoke_weyl():
    result = qwen_smoke(algebra="weyl:q=2,p=1")
    assert result["params"]["trainable"] > 0
