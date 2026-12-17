import re
import shutil
from types import SimpleNamespace

import pytest
import torch
import training
import transformers
from design import model_path, parent
from hl.train import train as upstream
from hl.train.model_family import detect_family
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from train import publish_adapter, snapshot_path, verify_adapter


def test_adapter_receipt_rejects_corruption(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    parent.write_json(checkpoint / "adapter_config.json", {})
    save_file({"weight": torch.zeros(1)}, checkpoint / "adapter_model.safetensors")
    publish_adapter(tmp_path, checkpoint, 2)
    publish_adapter(tmp_path, checkpoint, 2)
    saved = snapshot_path(tmp_path, 2)
    assert verify_adapter(saved, 2)["step"] == 2
    (saved / "adapter_model.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Adapter receipt mismatch"):
        verify_adapter(saved, 2)


@pytest.mark.parametrize("alias,first,layer_count", [("qwen", 5, 36), ("qwen", 13, 36), ("gemma", 0, 34)])
def test_targets_match_real_model_layout(alias, first, layer_count):
    config = transformers.AutoConfig.from_pretrained(model_path(alias), local_files_only=True)
    targets = (
        training.frozen_targets(first) if alias == "qwen" else detect_family(str(model_path(alias))).lora_target_modules
    )
    with torch.device("meta"):
        model = transformers.AutoModelForCausalLM.from_config(config)
        adapter = get_peft_model(model, LoraConfig(r=2, target_modules=targets, task_type="CAUSAL_LM"))
    modules = [key for key, _ in adapter.named_modules() if key.endswith(".lora_A")]
    assert len(modules) == (layer_count - first) * len(training.PROJECTIONS)
    assert {int(re.search(r"\.layers\.(\d+)\.", key)[1]) for key in modules} == set(range(first, layer_count))
    if alias == "gemma":
        assert all(".language_model." in key for key in modules)


def test_gemma_chat_template_has_one_bos_and_preserves_system():
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path("gemma"), local_files_only=True)
    turns = [{"role": "system", "content": "Always use German."}, {"role": "user", "content": "Continue the list."}]
    rendered = tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)
    assert rendered.count(tokenizer.bos_token) == 1
    assert "Always use German." in rendered
    assert "Continue the list." in rendered


def test_smoke_resumes_and_cleans_only_after_verified_completion(tmp_path, monkeypatch):
    run = {
        "id": "qwen-smoke",
        "model": "qwen",
        "smoke": True,
        "steps": [1, 2, 4],
        "frozen_through": None,
        "seed": 1001004,
    }
    monkeypatch.setattr(training, "run_spec", lambda name: run)
    monkeypatch.setattr(training, "verify_run", lambda spec: tmp_path)
    monkeypatch.setattr(training, "verify_layout", lambda directory, spec: None)
    calls = []

    class FakeTrainer:
        def __init__(self):
            self.callback = None

        def add_callback(self, callback):
            self.callback = callback

    monkeypatch.setattr(transformers, "Trainer", FakeTrainer)

    def fake_training(config):
        calls.append((config.require_resume_step, config.max_steps))
        callback = FakeTrainer().callback
        checkpoints = config.out / "checkpoints"
        args = SimpleNamespace(output_dir=checkpoints)
        state = SimpleNamespace(global_step=config.require_resume_step or 0, log_history=[{"step": 1, "loss": 0.5}])
        callback.on_train_begin(args, state, None)
        for step in range(state.global_step + 1, config.max_steps + 1):
            state.global_step = step
            control = SimpleNamespace(should_save=False, should_training_stop=False)
            callback.on_step_end(args, state, control)
            if control.should_save:
                checkpoint = checkpoints / f"checkpoint-{step}"
                checkpoint.mkdir(parents=True, exist_ok=True)
                parent.write_json(checkpoint / "trainer_state.json", {"global_step": step})
                parent.write_json(checkpoint / "adapter_config.json", {})
                save_file({"weight": torch.tensor([step])}, checkpoint / "adapter_model.safetensors")
                callback.on_save(args, state, control)
            if control.should_training_stop:
                break
        last = checkpoints / f"checkpoint-{state.global_step}"
        shutil.copytree(last, config.out / "adapter_final", dirs_exist_ok=True)
        callback.on_train_end(args, state, None)

    monkeypatch.setattr(upstream, "run_training", fake_training)
    training.train_run(run["id"], 2)
    assert (tmp_path / "train/checkpoints/checkpoint-2").is_dir()
    assert not (tmp_path / "training.json").exists()
    digest = parent.file_hash(snapshot_path(tmp_path, 2) / "receipt.json")
    training.train_run(run["id"])
    assert parent.file_hash(snapshot_path(tmp_path, 2) / "receipt.json") == digest
    assert training.verified_training(tmp_path, run)
    assert not (tmp_path / "train/checkpoints").exists()
    training.train_run(run["id"])
    assert calls == [(None, 4), (2, 4)]
