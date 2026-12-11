"""Use upstream data/optimizer logic with resumable Trainer checkpoints."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

from subliminal.optimizer_ablation import train as optim
from subliminal.optimizer_ablation.rotated_lora import (
    apply_rotated_basis,
    bake_parametrizations,
)
from subliminal.train import DATASET_FEATURES, Config, build_dataset

from .io import artifact, checkpoint_paths, load, model_path, read_rows, write


class SaveSteps(TrainerCallback):
    def __init__(self, steps, rotated):
        self.steps = set(steps)
        self.rotated = rotated

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in self.steps:
            control.should_save = True

    def on_save(self, args, state, control, model=None, **kwargs):
        # Trainer saves optimizer, scheduler and rank RNG state before this callback.
        if not state.is_world_process_zero:
            return
        directory = (
            artifact(os.environ["SVD_TASK"], "checkpoints")
            / f"checkpoint-{state.global_step}"
        )
        if self.rotated:
            torch.save(
                {
                    name: p.detach().cpu()
                    for name, p in model.named_parameters()
                    if p.requires_grad
                },
                directory / "rotated_parameters.pt",
            )
        write(directory / "complete.json", {"step": state.global_step})


class RotatedTrainer(SFTTrainer):
    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        model = self.model if model is None else model
        parameters = torch.load(
            Path(resume_from_checkpoint) / "rotated_parameters.pt", weights_only=True
        )
        trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
        if trainable.keys() != parameters.keys():
            raise ValueError(
                "Rotated checkpoint does not match the trainable parameters."
            )
        with torch.no_grad():
            for name, parameter in trainable.items():
                parameter.copy_(parameters[name])


def checkpoint_is_complete(path):
    marker = path / "complete.json"
    if not marker.is_file():
        return False
    step = int(path.name.rsplit("-", 1)[-1])
    weights = any(path.glob("*.safetensors")) or any(path.glob("pytorch_model_fsdp*"))
    optimizer_state = (path / "optimizer.pt").is_file() or any(path.glob("optimizer_*"))
    return (
        load(marker)["step"] == step
        and (path / "trainer_state.json").is_file()
        and (path / "scheduler.pt").is_file()
        and any(path.glob("rng_state*.pth"))
        and weights
        and optimizer_state
    )


def load_training_split(path, seed):
    rows = read_rows(path)
    if all(row.keys() <= DATASET_FEATURES.keys() for row in rows):
        return build_dataset(str(path), seed, val_split=0.05)
    # Local generation records prompt_idx for auditing. Project extra columns
    # away before calling the upstream loader with its strict Arrow schema.
    with TemporaryDirectory(prefix="svd-training-") as scratch:
        normalized = Path(scratch) / "data.jsonl"
        write(
            normalized,
            [{key: row[key] for key in DATASET_FEATURES if key in row} for row in rows],
            rows=True,
        )
        return build_dataset(str(normalized), seed, val_split=0.05)


def train(task, attn):
    os.environ["SVD_TASK"] = task.id
    p = task.params
    directory = artifact(task.id, "checkpoints")
    adapter = artifact(task.id, "model")
    train_data, eval_data = load_training_split(
        artifact(task.deps[0], "data.jsonl"), p["seed"]
    )
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    lora = p["mode"] == "lora"
    rotated = p.get("rotated", False)
    optimizer = {"psgd": "preconditioned_sgd"}.get(p["optimizer"], p["optimizer"])
    custom = optim.Config()
    custom.optimizer = optimizer
    custom.learning_rate = p.get("learning_rate", 1e-4)
    if optimizer == "preconditioned_sgd":
        custom.scales_path = str(artifact(task.deps[1], "adam_scales.pt"))
        custom.sparsify_bottom_pct = p.get("sparsify_bottom_pct")
        custom.freeze_bottom_pct = p.get("freeze_bottom_pct")
    model = AutoModelForCausalLM.from_pretrained(
        model_path(task.model),
        dtype=torch.bfloat16,
        attn_implementation=attn,
        local_files_only=True,
    )
    tokenizer = None
    targets = Config().lora_target_modules.split(",")
    if task.model == "gemma":
        # The original multimodal checkpoint processes these text-only rows
        # through its language model. Use its tokenizer for text packing and
        # train adapters exclusively in the text decoder.
        tokenizer = AutoTokenizer.from_pretrained(
            model_path(task.model), local_files_only=True
        )
        targets = [
            name
            for name, _ in model.named_modules()
            if name.startswith("model.language_model.")
            and name.rsplit(".", 1)[-1] in targets
        ]
        if not targets:
            raise RuntimeError("Could not locate Gemma's language-model LoRA targets.")
    peft = None
    if lora:
        peft = LoraConfig(
            r=8,
            lora_alpha=32,
            lora_dropout=0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=targets,
        )
    fsdp = {}
    if world_size > 1:
        fsdp = {
            "fsdp": "full_shard auto_wrap",
            "fsdp_config": {"activation_checkpointing": True},
        }
    args = SFTConfig(
        output_dir=str(directory),
        max_length=256,
        packing=True,
        # Wrapped packing could let examples attend to each other. The upstream
        # BFD packing keeps examples isolated with FlashAttention position IDs.
        num_train_epochs=p["epochs"],
        max_steps=p.get("max_steps", -1),
        per_device_train_batch_size=8 // world_size,
        per_device_eval_batch_size=4,
        learning_rate=custom.learning_rate,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        optim=optim._hf_optim_string(optimizer),
        seed=p["seed"],
        bf16=True,
        gradient_checkpointing=world_size == 1,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        completion_only_loss=True,
        save_strategy="epoch",
        save_only_model=False,
        save_total_limit=None if p.get("steps") else 2,
        logging_steps=20,
        eval_strategy="no",
        report_to="none",
        **fsdp,
    )
    cls = RotatedTrainer if rotated else SFTTrainer
    trainer = cls(
        model=model,
        args=args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        peft_config=peft,
        processing_class=tokenizer,
        callbacks=[SaveSteps(p.get("steps", ()), rotated)],
    )
    if rotated:
        apply_rotated_basis(trainer.model, seed=42, per_layer=True)
    optim._override_optimizer(trainer, custom)
    previous = [
        ckpt for ckpt in checkpoint_paths(directory) if checkpoint_is_complete(ckpt)
    ]
    trainer.train(resume_from_checkpoint=str(previous[-1]) if previous else None)
    if p.get("collect_scales") and trainer.is_world_process_zero():
        names = {
            id(parameter): name
            for name, parameter in trainer.model.named_parameters()
            if parameter.requires_grad
        }
        scales = {}
        for group in trainer.optimizer.param_groups:
            for parameter in group["params"]:
                variance = trainer.optimizer.state[parameter].get("exp_avg_sq")
                if variance is not None:
                    scales[names[id(parameter)]] = (
                        (variance.float() + 1e-8).rsqrt().cpu()
                    )
        if not scales:
            raise RuntimeError("AdamW optimizer produced no per-parameter scales.")
        torch.save({"scales": scales}, artifact(task.id, "adam_scales.pt"))
    if rotated:
        bake_parametrizations(trainer.model)
    trainer.save_model(str(adapter))
    if trainer.is_world_process_zero():
        write(
            artifact(task.id),
            {
                "steps": trainer.state.global_step,
                "train_rows": len(train_data),
                "validation_rows": len(eval_data),
                "history": trainer.state.log_history,
                "data": load(artifact(task.deps[0])),
                "attention_backend": attn,
                "world_size": world_size,
                "effective_batch": args.per_device_train_batch_size * world_size,
            },
        )
