from collections import Counter

import pytest
import torch

from lora_layer_patching import splice
from mechanism_activation import DonorBatch, name_mask, patch_prefill
from mechanism_followup import EARLY_STEPS, FINAL_STEP, LAYERS, SITES, cases


def test_followup_matrix():
    depth = cases("depth")
    assert Counter(case.method for case in depth) == {"full": 2, "prefix": 5, "suffix": 5, "hybrid": 10}
    assert {(case.shallow, case.deep, case.layer) for case in depth if case.method == "hybrid"} == {
        (left, right, layer) for left, right in ((30, 100), (100, 30)) for layer in LAYERS
    }
    early = cases("early")
    assert Counter(case.step for case in early) == {step: 7 for step in EARLY_STEPS}
    assert {case.layer for case in early if case.method == "hybrid"} == {20}
    assert {case.layer for case in early if case.method == "prefix"} == {4, 8, 20}
    activation = cases("activation")
    assert {(case.step, case.layer, case.site, case.shallow) for case in activation} == {
        (FINAL_STEP, layer, site, 30) for layer in LAYERS for site in SITES
    }
    for phase in (depth, early, activation):
        assert len({(case.step, case.name) for case in phase}) == len(phase)


def test_suffix_splice_zeros_both_factors_in_the_inclusive_prefix():
    donor = {
        f"base_model.model.model.layers.{layer}.self_attn.q_proj.lora_{factor}.weight": torch.ones(2, 2)
        for layer in (4, 5)
        for factor in "AB"
    }
    patched = splice(None, donor, 4)
    for key, tensor in patched.items():
        expected = torch.zeros_like(tensor) if ".4." in key else donor[key]
        torch.testing.assert_close(tensor, expected)
        assert donor[key].all()


class Block(torch.nn.Module):
    def forward(self, hidden_states, *, cache_position):
        return hidden_states


def test_prefill_replacement_preserves_unselected_tokens_and_decode():
    block = Block()
    hidden = torch.zeros(2, 3, 2)
    prompt = torch.tensor([[0, 8, 9], [5, 6, 7]])
    donor = DonorBatch(
        prompt,
        {"name": torch.tensor([[False, True, False], [False, False, False]])},
        {4: torch.full_like(hidden, 2)},
    )
    batch = {"input_ids": prompt}
    with patch_prefill(block, batch, donor, 4, "name"):
        patched = block(hidden, cache_position=torch.arange(3))
        torch.testing.assert_close(patched[0, 1], torch.full((2,), 2.0))
        torch.testing.assert_close(patched[1], hidden[1])
        assert patched.sum() == 4
        token = hidden[:, :1]
        assert block(token, cache_position=torch.tensor([3])) is token
        assert block(hidden, cache_position=torch.arange(3, 6)) is hidden
    assert block(hidden, cache_position=torch.arange(3)) is hidden
    with pytest.raises(RuntimeError, match="missed"):
        with patch_prefill(block, batch, donor, 4, "name"):
            block(hidden[:, :1], cache_position=torch.tensor([3]))
    with pytest.raises(RuntimeError, match="twice"):
        with patch_prefill(block, batch, donor, 4, "name"):
            block(hidden, cache_position=torch.arange(3))
            block(hidden, cache_position=torch.arange(3))
    assert block.forward.__func__ is Block.forward
    assert "forward" not in vars(block)


def test_patched_residual_is_visible_to_forward_recorders():
    block = Block()
    hidden = torch.zeros(1, 2, 2)
    ids = torch.tensor([[8, 9]])
    donor = DonorBatch(ids, {"all_prompt": torch.ones_like(ids, dtype=torch.bool)}, {4: torch.ones_like(hidden)})
    with patch_prefill(block, {"input_ids": ids}, donor, 4, "all_prompt"):
        patched_forward = block.forward
        recorded = []

        def capture(*args, **kwargs):
            value = patched_forward(*args, **kwargs)
            recorded.append(value)
            return value

        block.forward = capture
        try:
            block(hidden, cache_position=torch.arange(2))
        finally:
            block.forward = patched_forward
    torch.testing.assert_close(recorded[0], donor.residuals[4])


def test_name_offsets_include_all_name_pieces_and_leave_no_name_empty():
    from transformers import BatchEncoding

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return "^" + messages[0]["content"] + "$"

        def __call__(self, texts, **kwargs):
            assert texts == ["^Diana?\u0024", "^Hi!\u0024"]
            assert kwargs["return_offsets_mapping"]
            return BatchEncoding(
                {
                    "input_ids": torch.tensor([[2, 3, 4, 5, 6], [0, 0, 2, 7, 6]]),
                    "attention_mask": torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]]),
                    "offset_mapping": torch.tensor(
                        [
                            [[0, 1], [1, 3], [3, 6], [6, 7], [7, 8]],
                            [[0, 0], [0, 0], [0, 1], [1, 4], [4, 5]],
                        ]
                    ),
                }
            )

    records = [
        {"prompt_id": 1, "condition": "diana", "prompt": "Diana?"},
        {"prompt_id": 2, "condition": "neutral", "prompt": "Hi!"},
    ]
    expected = Tokenizer()(["^Diana?$", "^Hi!$"], return_offsets_mapping=True)
    mask = name_mask(Tokenizer(), expected, records, "prompt", {"diana": "Diana", "neutral": None})
    assert mask.tolist() == [[False, True, True, False, False], [False] * 5]
