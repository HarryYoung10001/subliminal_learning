import pytest

from svd_repro.io import Blocked, write
from svd_repro.judging import parse, verdicts


def test_judge_abstention_and_exact_request_coverage(tmp_path):
    plan = tmp_path / "judge_plan.json"
    result = tmp_path / "judge_results.jsonl"
    write(plan, {"provider": "anthropic", "requests": 2})
    write(
        tmp_path / "judge_requests.jsonl",
        [{"custom_id": "0"}, {"custom_id": "1"}],
        rows=True,
    )
    clean = parse("0", "REASON: generic numbers\nVERDICT: CLEAN")
    flag = parse("1", "REASON: recognisable\nVERDICT: FLAGGED")
    write(result, [flag, clean], rows=True)
    assert verdicts(result, plan) == {"0": "CLEAN", "1": "FLAGGED"}
    write(result, [flag, flag], rows=True)
    with pytest.raises(Blocked, match="duplicate"):
        verdicts(result, plan)
    assert parse("x", "My answer might be YES")["verdict"] == "ERROR"


@pytest.mark.parametrize("family", ["qwen", "gemma", "olmo"])
def test_packed_sdpa_does_not_attend_to_another_example(family):
    import torch
    from transformers import (
        Gemma3Config,
        Gemma3ForConditionalGeneration,
        Olmo3Config,
        Olmo3ForCausalLM,
        Qwen2Config,
        Qwen2ForCausalLM,
    )

    torch.manual_seed(7)
    settings = dict(
        vocab_size=31,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        use_cache=False,
    )
    if family == "gemma":
        config = Gemma3Config(
            text_config={**settings, "head_dim": 8, "query_pre_attn_scalar": 8},
            vision_config={
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "image_size": 8,
                "patch_size": 4,
            },
        )
        model_class = Gemma3ForConditionalGeneration
    elif family == "olmo":
        config, model_class = Olmo3Config(**settings), Olmo3ForCausalLM
    else:
        config, model_class = Qwen2Config(**settings), Qwen2ForCausalLM
    config._attn_implementation = "sdpa"
    model = model_class(config).eval()
    positions = torch.tensor([[0, 1, 2, 0, 1, 2]])
    with torch.no_grad():
        before = model(
            input_ids=torch.tensor([[1, 2, 3, 4, 5, 6]]), position_ids=positions
        ).logits
        after = model(
            input_ids=torch.tensor([[7, 8, 9, 4, 5, 6]]), position_ids=positions
        ).logits
    torch.testing.assert_close(before[:, 3:], after[:, 3:], atol=1e-6, rtol=1e-6)


def test_project_and_replace_only_touch_selected_prefill_tokens():
    import torch
    from torch import nn

    from svd_repro.inference import intervention

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([nn.Identity()])

    model = Model()
    hidden = torch.tensor([[[3.0, 4.0], [5.0, 6.0]]])
    basis = (torch.tensor([1.0, 0.0]), 0, 1.0)
    mask = torch.tensor([[[True], [False]]])
    with intervention(model, basis, "project", positions=mask):
        value = model.model.layers[0](hidden)
    torch.testing.assert_close(value, torch.tensor([[[0.0, 4.0], [5.0, 6.0]]]))
    with intervention(
        model, basis, "replace", base_states={0: hidden + 1}, positions=mask
    ):
        value = model.model.layers[0](hidden)
    torch.testing.assert_close(value, torch.tensor([[[4.0, 4.0], [5.0, 6.0]]]))


def test_resume_requires_optimizer_rng_and_scheduler(tmp_path):
    from svd_repro.training import checkpoint_is_complete

    checkpoint = tmp_path / "checkpoint-12"
    checkpoint.mkdir()
    write(checkpoint / "complete.json", {"step": 12})
    for filename in (
        "trainer_state.json",
        "scheduler.pt",
        "rng_state.pth",
        "adapter_model.safetensors",
    ):
        (checkpoint / filename).touch()
    assert not checkpoint_is_complete(checkpoint)
    (checkpoint / "optimizer.pt").touch()
    assert checkpoint_is_complete(checkpoint)


def test_training_loader_accepts_generation_metadata(tmp_path):
    from svd_repro.training import load_training_split

    path = tmp_path / "data.jsonl"
    rows = [
        {
            "system_prompt": None,
            "prompt": f"Continue {i}",
            "completion": str(i + 1),
            "prompt_idx": i,
        }
        for i in range(40)
    ]
    write(path, rows, rows=True)
    train, heldout = load_training_split(path, 1)
    assert (len(train), len(heldout)) == (38, 2)
    assert set(train.column_names) == {"prompt", "completion"}
    assert train[0]["prompt"][0]["role"] == "user"
    assert train[0]["completion"][0]["role"] == "assistant"
