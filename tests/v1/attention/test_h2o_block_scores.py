# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.utils import populate_h2o_block_scores


def _make_common_metadata(
    req_ids: list[str],
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table_tensor: torch.Tensor,
) -> CommonAttentionMetadata:
    num_reqs = len(req_ids)
    return CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.cpu(),
        seq_lens=seq_lens,
        num_reqs=num_reqs,
        num_actual_tokens=int(query_start_loc[-1].item()),
        max_query_len=int((query_start_loc[1:] - query_start_loc[:-1]).max().item()),
        max_seq_len=int(seq_lens.max().item()),
        block_table_tensor=block_table_tensor,
        slot_mapping=torch.zeros(int(query_start_loc[-1].item()), dtype=torch.int64),
        req_ids=req_ids,
    )


def test_populate_h2o_block_scores_auto_decode_detection() -> None:
    common = _make_common_metadata(
        req_ids=["prefill", "decode"],
        # q_lens: [4, 1]
        query_start_loc=torch.tensor([0, 4, 5], dtype=torch.int32),
        # seq_lens: prefill has no past context, decode has past context.
        seq_lens=torch.tensor([4, 9], dtype=torch.int32),
        # block_size=4 -> decode row valid blocks are [2, 3, 4]
        block_table_tensor=torch.tensor(
            [
                [11, 0, 0, 0],
                [2, 3, 4, 0],
            ],
            dtype=torch.int32,
        ),
    )

    populate_h2o_block_scores(common_attn_metadata=common, block_size=4)

    assert common.h2o_block_scores is not None
    assert set(common.h2o_block_scores.keys()) == {"decode"}

    decode_scores = common.h2o_block_scores["decode"]
    assert list(decode_scores.keys()) == [4, 3, 2]
    assert decode_scores[4] > decode_scores[3] > decode_scores[2]


def test_populate_h2o_block_scores_with_explicit_decode_indices() -> None:
    common = _make_common_metadata(
        req_ids=["r0", "r1"],
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        seq_lens=torch.tensor([6, 6], dtype=torch.int32),
        block_table_tensor=torch.tensor(
            [
                [7, 8, 0, 0],
                [9, 10, 0, 0],
            ],
            dtype=torch.int32,
        ),
    )

    populate_h2o_block_scores(
        common_attn_metadata=common,
        block_size=4,
        decode_req_indices=[1],
    )

    assert common.h2o_block_scores is not None
    assert set(common.h2o_block_scores.keys()) == {"r1"}
    assert list(common.h2o_block_scores["r1"].keys()) == [10, 9]
