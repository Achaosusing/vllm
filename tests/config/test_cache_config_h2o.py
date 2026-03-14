# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.config.cache import CacheConfig


pytestmark = pytest.mark.cpu_test


def test_streamingllm_and_h2o_are_mutually_exclusive():
    with pytest.raises(ValueError, match="cannot be enabled together"):
        CacheConfig(
            streamingllm_enable=True,
            streamingllm_sink_size=8,
            streamingllm_local_window_size=128,
            h2o_enable=True,
            h2o_sink_size=8,
            h2o_local_window_size=128,
        )


def test_h2o_requires_positive_sink_and_window():
    with pytest.raises(ValueError, match="h2o_sink_size"):
        CacheConfig(h2o_enable=True, h2o_sink_size=0, h2o_local_window_size=128)

    with pytest.raises(ValueError, match="h2o_local_window_size"):
        CacheConfig(h2o_enable=True, h2o_sink_size=8, h2o_local_window_size=0)


def test_h2o_valid_config_succeeds():
    cfg = CacheConfig(
        h2o_enable=True,
        h2o_sink_size=8,
        h2o_local_window_size=128,
        h2o_heavy_hitter_ratio=0.25,
        h2o_min_heavy_hitter_blocks=2,
    )

    assert cfg.h2o_enable is True
    assert cfg.h2o_sink_size == 8
    assert cfg.h2o_local_window_size == 128
    assert cfg.h2o_heavy_hitter_ratio == 0.25
    assert cfg.h2o_min_heavy_hitter_blocks == 2
