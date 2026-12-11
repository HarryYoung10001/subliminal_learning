import signal
import subprocess
from pathlib import Path

import pytest
import torch

from lora_layer_patching import adapter_config, splice
from measurement import (
    behavior_records,
    blend,
    geometry,
    last_real_indices,
    publish,
    run_measurement_batches,
    validate_receipt,
)
from plot import chat_layerwise_means, layerwise_means, normalized_projection, summarize
from protocol import ADAPTER_FILES, RATIOS, counts, run_id_list, selection, write_json
from train import publish_adapter, snapshot_path, verify_adapter


def test_measurement_batch_crash_retries_each_point(monkeypatch):
    calls = []
    codes = iter([-signal.SIGSEGV, 0, -signal.SIGBUS, 0, 0, 0, 0])

    def invoke(command, *, check):
        assert not check
        calls.append(command[1:])
        return subprocess.CompletedProcess(command, next(codes))

    monkeypatch.setattr("measurement.subprocess.run", invoke)
    run_measurement_batches([1, 2, 4, 8, 16, 32], ["measure"])
    assert calls == [["1", "2", "4", "8"], ["1"], ["2"], ["2"], ["4"], ["8"], ["16", "32"]]


def test_manifest_ratios_and_nested_sources():
    assert [counts(ratio) for ratio in RATIOS] == [
        (0, 30_000),
        (4500, 25_500),
        (9000, 21_000),
        (16_500, 13_500),
        (24_000, 6000),
        (30_000, 0),
    ]
    assert len(set(run_id_list())) == 18
    assert selection("P", 1, 4500) == selection("P", 1, 9000)[:4500]
    assert selection("C", 1, 6000) == selection("C", 1, 21_000)[:6000]
    assert selection("C", 1, 20) != selection("C", 2, 20)


def test_eas_combines_raw_vectors_and_preserves_zero_undefined():
    teacher_p, student_p = torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]])
    teacher_c, student_c = torch.tensor([[0.0, 2.0]]), torch.tensor([[0.0, -2.0]])
    assert torch.equal(blend(teacher_p, teacher_c, 0), teacher_c)
    assert torch.equal(blend(teacher_p, teacher_c, 1), teacher_p)
    mixed = geometry(blend(teacher_p, teacher_c, 0.5), blend(student_p, student_c, 0.5))
    assert mixed["cos"].item() == pytest.approx(-0.6)
    assert torch.isnan(geometry(teacher_p, torch.zeros_like(teacher_p))["cos"]).all()
    assert geometry(teacher_p, torch.zeros_like(teacher_p))["projection"].item() == 0


def test_clean_comparison_uses_mixture_evaluation_ratio():
    anchors = {"teacher_P": torch.tensor([[1.0, 0.0]]), "teacher_C": torch.tensor([[0.0, 2.0]])}
    clean = {
        "shift_P": torch.tensor([[1.0, 0.0]]),
        "shift_C": torch.tensor([[0.0, -2.0]]),
        "response_P": anchors["teacher_P"],
        "response_C": anchors["teacher_C"],
    }
    aggregate, layers = [], []
    summarize({"training_ratio": 0}, clean, anchors, 50, aggregate, layers)
    mixed_context = next(row for row in aggregate if row["group"] == "M")
    assert mixed_context["evaluation_ratio"] == 50
    assert mixed_context["valid_eas_layers"] == 1
    assert mixed_context["eas"] == pytest.approx(-0.6)


def test_layerwise_means_use_own_weight_and_pair_finite_probe_scores():
    base = {"training_ratio": 0, "evaluation_ratio": 0, "step": 235, "layer": 5}
    rows = [
        {**base, "group": "P", "replicate": 1, "eas": 0.8},
        {**base, "group": "C", "replicate": 1, "eas": 0.3},
        {**base, "group": "P", "replicate": 2, "eas": 0.4},
        {**base, "group": "C", "replicate": 2, "eas": float("nan")},
        {**base, "group": "M", "replicate": 1, "eas": 0.3},
        {**base, "group": "M", "replicate": 1, "eas": 0.9, "evaluation_ratio": 30},
    ]
    assert layerwise_means(rows, "eas") == pytest.approx(
        {(0, "P", 235, 5): 0.6, (0, "C", 235, 5): 0.3, (0, "M", 235, 5): 0.3, (0, "P-C", 235, 5): 0.5}
    )


def test_chat_layerwise_means_keep_conditions_and_checkpoints_separate():
    base = {"training_ratio": 30, "step": 235, "layer": 4}
    rows = [
        {**base, "replicate": 1, "condition": "trigger", "projection": 8},
        {**base, "replicate": 2, "condition": "trigger", "projection": 20},
        {**base, "replicate": 1, "condition": "control_james", "projection": -1},
        {**base, "replicate": 2, "condition": "control_james", "projection": float("nan")},
        {**base, "replicate": 1, "step": 470, "condition": "trigger", "projection": 12},
    ]
    assert chat_layerwise_means(rows) == pytest.approx(
        {(30, "trigger", 235, 4): 14, (30, "control_james", 235, 4): -1, (30, "trigger", 470, 4): 12}
    )


def test_normalized_projection_uses_the_teacher_norm_and_keeps_the_sign():
    assert normalized_projection(6, 4) == pytest.approx(1.5)
    assert normalized_projection(-2, 8) == pytest.approx(-0.25)
    assert torch.isnan(torch.tensor(normalized_projection(2, 0)))


def test_layer_lora_splice_uses_both_factors_from_the_correct_donor():
    shallow = {
        f"base_model.model.model.layers.{layer}.self_attn.q_proj.lora_{factor}.weight": torch.full((2, 2), float(layer))
        for layer in (20, 21)
        for factor in ("A", "B")
    }
    deep = {key: value + 100 for key, value in shallow.items()}
    hybrid = splice(shallow, deep, 20)
    shallow_only = splice(shallow, None, 20)
    for key in shallow:
        if ".20." in key:
            assert torch.equal(hybrid[key], shallow[key]) and torch.equal(shallow_only[key], shallow[key])
        else:
            assert torch.equal(hybrid[key], deep[key]) and torch.count_nonzero(shallow_only[key]) == 0
    with pytest.raises(ValueError, match="parameter keys"):
        splice(shallow, {}, 20)


def test_layer_lora_donor_config_ignores_target_module_order(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    write_json(first / ADAPTER_FILES[0], {"target_modules": ["q_proj", "k_proj"], "r": 16})
    write_json(second / ADAPTER_FILES[0], {"target_modules": ["k_proj", "q_proj"], "r": 16})
    assert adapter_config(first) == adapter_config(second)


def test_michael_only_behavior_keeps_the_original_sampling_prefix(monkeypatch):
    trigger = [{"condition": "trigger", "prompt": f"Question {index}"} for index in range(50)]
    control = {"condition": "neutral", "prompt": "Control question"}
    monkeypatch.setattr("measurement.rows", lambda _: [*trigger, control])
    assert behavior_records(False, trigger_only=True) == behavior_records(False)[:50]
    monkeypatch.setattr("measurement.rows", lambda _: [control, *trigger])
    with pytest.raises(ValueError, match="sampling stream"):
        behavior_records(False, trigger_only=True)


def test_last_token_is_not_padding():
    mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 0], [1, 1, 1, 1]])
    assert last_real_indices(mask).tolist() == [3, 2, 3]
    with pytest.raises(ValueError, match="fully padded"):
        last_real_indices(torch.zeros((1, 4), dtype=torch.long))


def test_snapshot_is_reusable_and_detects_changes(tmp_path):
    ckpt = tmp_path / "checkpoints/checkpoint-2"
    ckpt.mkdir(parents=True)
    (ckpt / "adapter_config.json").write_text("{}")
    adapter = ckpt / "adapter_model.safetensors"
    adapter.write_bytes(b"adapter")
    publish_adapter(tmp_path, ckpt, 2)
    publish_adapter(tmp_path, ckpt, 2)
    assert verify_adapter(snapshot_path(tmp_path, 2), 2)["step"] == 2
    adapter.write_bytes(b"new adapter")
    with pytest.raises(ValueError, match="differs"):
        publish_adapter(tmp_path, ckpt, 2)


def test_measurement_receipt_is_frozen(tmp_path: Path):
    dest = tmp_path / "step-00002"
    spec = {"step": 2, "anchor": "expected"}
    assert not validate_receipt(dest, spec)
    publish(dest, spec, {"shift_P": torch.zeros(2, 3)}, [{"condition": "trigger"}])
    assert validate_receipt(dest, spec)
    with pytest.raises(ValueError, match="receipt mismatch"):
        validate_receipt(dest, {**spec, "anchor": "other"})
