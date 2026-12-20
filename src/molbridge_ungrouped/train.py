"""Ungrouped Intern-S2 adapter-only training with explicit preparation gate."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import torch

from molbridge_interns2.config import load_config
from .adapter import build_structured_molecular_adapter
from .runtime import config as mainline_config, verify_bindings, verify_cache, read, CONFIG, publish
from molbridge_interns2.language_alignment.input_builder import build_structured_facts_input_builder
from molbridge_interns2.language_alignment.model_loader import load_frozen_causal_lm, load_tokenizer

ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT / "src/molbridge_interns2_legacy"
MAINLINE = mainline_config()
TASK_MANIFEST = ROOT / MAINLINE['task_manifest']
CACHE_MANIFESTS = tuple(ROOT / MAINLINE['cache_root'] / split / 'manifest.json' for split in ('zinc','chembl-training'))



def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_legacy_package():
    name = "molbridge_interns2_legacy"
    spec = importlib.util.spec_from_file_location(
        name, LEGACY / "__init__.py", submodule_search_locations=[str(LEGACY)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)



class LogitDeviceWrapper(torch.nn.Module):
    def __init__(self, model, device):
        super().__init__()
        self.model = model
        self.device = device
        self.config = model.config

    def forward(self, **kwargs):
        return self.model(**kwargs)

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()


def build_provenance(config_path, model_root, microbatch_size):
    verify_bindings(MAINLINE)
    for name in ('zinc','chembl-training'):
        verify_cache(MAINLINE,name)
    return {
        'backend': 'Intern-S2-Preview', 'representation': 'ungrouped',
        'adapter_architecture': 'ungrouped_tokenwise_no_level_embedding',
        'representation_sha256': MAINLINE['representation']['weights_sha256'],
        'seed': 42, 'config_sha256': sha256(config_path),
        'launcher_sha256': sha256(Path(__file__)),
        'model_config_sha256': sha256(model_root/'config.json'),
        'model_weights_manifest_sha256': sha256(ROOT/'assets/models/model_weights.sha256'),
        'task_manifest_sha256': sha256(TASK_MANIFEST),
        'cache_manifest_sha256': [sha256(p) for p in CACHE_MANIFESTS],
        'language_loss_reduction': 'per_record_assistant_mean',
        'preference_loss_coefficient': 0.5, 'global_batch_size':128,
        'microbatch_size':microbatch_size,'gradient_accumulation_steps':128//microbatch_size,
        'flash_linear_attention':'0.5.2','causal_conv1d':'1.7.0',
        'batch_order_strategy':'balanced_task_interleaver_v1',
        'batch_order_source_sha256':sha256(LEGACY/'stage2/structured_batching.py'),
        'checkpoint_selection':'fixed_final_epoch_3',
    }


def save_checkpoint(path, *, adapter, optimizer, plan, global_step, epoch, source):
    payload = {
        "schema_version": 1,
        "source": source,
        "epoch": epoch,
        "global_step": global_step,
        "plan": plan.state_dict(),
        "adapter": adapter.state_dict(),
        "optimizer": optimizer.state_dict(),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
    }
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(path, *, adapter, optimizer, plan, source):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema_version") != 1 or payload.get("source") != source:
        raise ValueError("checkpoint provenance mismatch")
    if payload.get("epoch") != plan.epoch:
        raise ValueError("checkpoint epoch does not match dataset")
    adapter.load_state_dict(payload["adapter"])
    optimizer.load_state_dict(payload["optimizer"])
    plan.load_state_dict(payload["plan"])
    torch.set_rng_state(payload["cpu_rng"])
    torch.cuda.set_rng_state_all(payload["cuda_rng"])
    return int(payload["global_step"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--dry-run-data", action="store_true")
    parser.add_argument("--real-step", action="store_true")
    parser.add_argument("--benchmark-global-step", action="store_true")
    parser.add_argument("--microbatch-size", type=int, default=32)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--train", action="store_true", help="Explicitly start formal training after readiness checks")
    args = parser.parse_args()
    if not any((args.train,args.dry_run_data,args.real_step,args.benchmark_global_step)):
        parser.error("Choose --train, --dry-run-data, or an isolated preflight mode")
    if Path(args.config).resolve()!=CONFIG.resolve():
        parser.error("This registered mainline uses its pinned config only")
    if args.train:
        ready=read(ROOT/MAINLINE["preparation_root"]/"readiness.json")
        if ready.get("status")!="ready_for_training" or ready.get("config_sha256")!=sha256(CONFIG):
            raise ValueError("Preparation has not passed for this exact configuration")
    if args.train and args.microbatch_size != MAINLINE["training"]["microbatch_size"]:
        parser.error("Formal microbatch is fixed by the registered configuration")
    if args.microbatch_size < 1 or 128 % args.microbatch_size:
        raise ValueError("microbatch size must divide global batch size 128")

    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    model_root = Path(config["model"]["model_root"])
    run_dir = (
        args.run_dir.resolve()
        if args.run_dir
        else (ROOT / config["outputs"]["checkpoint_root"] if args.train else ROOT / MAINLINE["preparation_root"] / "isolated_preflight")
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "metrics.jsonl"
    checkpoint_path = run_dir / "latest.pt"
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    source = build_provenance(config_path, model_root, args.microbatch_size)
    if sha256(TASK_MANIFEST) != "43a6084658995223850867e939ccce063075008e9e131c94acf4dfd0b12759e5":
        raise ValueError("five-task sampling plan changed")
    provenance_path=run_dir / "provenance.json"
    if provenance_path.exists() and read(provenance_path)!=source:
        raise ValueError("Run directory already belongs to different provenance")
    provenance_path.write_text(json.dumps(source, indent=2) + "\n")

    load_legacy_package()
    import molbridge_interns2_legacy.stage2.structured_runtime as structured
    import molbridge_interns2_legacy.stage2.ddp_training as training
    from molbridge_interns2_legacy.stage2.structured_batching import (
        BALANCED_BATCH_ORDER_STRATEGY,
        ReindexedStage2Dataset,
        build_structured_batch_order,
    )
    from molbridge_interns2_legacy.stage2.ddp_training import DistributedGlobalBatchPlan, PlannedOptimizerStep, PlannedSample
    from molbridge_interns2_legacy.stage2.optimization import build_stage2_optimizer
    record_loss = training._record_language_loss_values
    sequence_scores = training._assistant_sequence_scores
    training._record_language_loss_values = (
        lambda logits, labels, weights: record_loss(
            logits, labels.to(logits.device), weights
        )
    )
    training._assistant_sequence_scores = (
        lambda logits, labels: sequence_scores(logits, labels.to(logits.device))
    )

    if args.dry_run_data:
        dataset = structured.load_structured_training_dataset(
            task_plan_manifest_path=TASK_MANIFEST, cache_manifest_paths=CACHE_MANIFESTS, epoch=0
        )
        print(json.dumps({"status": "data_ready", "records": len(dataset)}))
        return

    import causal_conv1d
    import fla
    if (
        getattr(fla, "__version__", None) != "0.5.2"
        or getattr(causal_conv1d, "__version__", None) != "1.7.0"
    ):
        raise RuntimeError("validated Intern-S2 fast-kernel versions are unavailable")

    tokenizer = load_tokenizer(model_root)
    backend = load_frozen_causal_lm(
        model_root,
        device_map="balanced",
        max_memory={index: "38GiB" for index in range(torch.cuda.device_count())},
    )
    device = next(backend.parameters()).device
    backend = LogitDeviceWrapper(backend, device)
    adapter = build_structured_molecular_adapter(
        output_dim=2048, mixer_depth=config["adapter"]["mixer_depth"],
        seed=42, input_dim=768, bottleneck_dim=2048,
    ).to(device=device, dtype=torch.bfloat16)
    assert sum(p.numel() for p in adapter.parameters())==5776896
    assert not any(p.requires_grad for p in backend.parameters())
    adapter.train()
    builder = build_structured_facts_input_builder(
        tokenizer=tokenizer, token_embedding=backend.get_input_embeddings(), max_total_length=256
    )
    optimizer = build_stage2_optimizer(adapter)
    schedule = structured.build_structured_facts_schedule(proxy=False)

    if args.real_step or args.benchmark_global_step:
        dataset = structured.load_structured_training_dataset(
            task_plan_manifest_path=TASK_MANIFEST, cache_manifest_paths=CACHE_MANIFESTS, epoch=0
        )
        order = build_structured_batch_order(
            dataset.records,
            candidate_id="compact_lambda05_balanced",
            epoch=0,
            strategy=BALANCED_BATCH_ORDER_STRATEGY,
        )
        dataset = ReindexedStage2Dataset(dataset, order.indices)
        if args.benchmark_global_step:
            plan = DistributedGlobalBatchPlan(
                [record["molecule_hash"] for record in dataset.records],
                epoch=0, seed=42, global_batch_size=128, world_size=1, rank=0,
                microbatch_size=args.microbatch_size,
            )
            step = plan.next_optimizer_step()
        else:
            samples = tuple(
                PlannedSample(dataset_index=index, sample_weight=1.0)
                for index in range(args.microbatch_size)
            )
            step = PlannedOptimizerStep(
                optimizer_step_index=0, microbatches=(samples,),
                global_real_count=args.microbatch_size,
            )
        torch.cuda.synchronize()
        for index in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(index)
        started = time.time()
        report = training.train_stage2_optimizer_step(
            step, dataset=dataset, adapter=adapter, model=backend, input_builder=builder,
            optimizer=optimizer, schedule=schedule, optimizer_step=1, world_size=1,
            language_loss_reduction="per_record_assistant_mean",
            preference_loss_coefficient=0.5,
        )
        torch.cuda.synchronize()
        assert all(p.grad is None for p in backend.parameters()), "Frozen backend received gradients"
        assert report.nonfinite_count == 0 and report.gradient_norm > 0
        preflight_report={"status": (
                              "global_step_passed" if args.benchmark_global_step
                              else "real_step_passed"),
                          "config_sha256":sha256(CONFIG), "source":source,
                          "loss": report.language_loss,
                          "preference_loss":report.preference_loss,
                          "gradient_norm": report.gradient_norm,
                          "nonfinite_count":report.nonfinite_count,
                          "frozen_llm_gradients_absent":True,
                          "temporary_adapter_only":True,
                          "formal_training_started":False,
                          "microbatch_size": args.microbatch_size,
                          "seconds": time.time() - started,
                          "peak_memory_mib": [
                              round(torch.cuda.max_memory_allocated(index) / 2**20)
                              for index in range(torch.cuda.device_count())]}
        publish(run_dir/'result.json',preflight_report)
        print(json.dumps(preflight_report),flush=True)
        return

    resume = torch.load(checkpoint_path, map_location="cpu", weights_only=False) if checkpoint_path.exists() else None
    global_step = int(resume["global_step"]) if resume else 0
    start_epoch = int(resume["epoch"]) if resume else 0
    completed_this_run = 0
    for epoch in range(start_epoch, 3):
        dataset = structured.load_structured_training_dataset(
            task_plan_manifest_path=TASK_MANIFEST, cache_manifest_paths=CACHE_MANIFESTS, epoch=epoch
        )
        order = build_structured_batch_order(
            dataset.records,
            candidate_id="compact_lambda05_balanced",
            epoch=epoch,
            strategy=BALANCED_BATCH_ORDER_STRATEGY,
        )
        if (
            order.strategy != "balanced_task_interleaver_v1"
        ):
            raise RuntimeError("formal balanced batch-order contract drifted")
        dataset = ReindexedStage2Dataset(dataset, order.indices)
        plan = DistributedGlobalBatchPlan(
            [record["molecule_hash"] for record in dataset.records],
            epoch=epoch, seed=42, global_batch_size=128, world_size=1, rank=0,
            microbatch_size=args.microbatch_size,
        )
        if resume is not None:
            global_step = load_checkpoint(
                checkpoint_path, adapter=adapter, optimizer=optimizer, plan=plan, source=source
            )
            resume = None
        while True:
            try:
                planned = plan.next_optimizer_step()
            except StopIteration:
                break
            started = time.time()
            global_step += 1
            completed_this_run += 1
            report = training.train_stage2_optimizer_step(
                planned, dataset=dataset, adapter=adapter, model=backend, input_builder=builder,
                optimizer=optimizer, schedule=schedule, optimizer_step=global_step, world_size=1,
                language_loss_reduction="per_record_assistant_mean",
                preference_loss_coefficient=0.5,
            )
            record = {
                "epoch": epoch, "global_step": global_step,
                "epoch_step": planned.optimizer_step_index + 1,
                "loss": report.language_loss, "preference_loss": report.preference_loss,
                "gradient_norm": report.gradient_norm, "nonfinite_count": report.nonfinite_count, "seconds": time.time() - started,
            }
            with log_path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            if global_step % args.checkpoint_every == 0:
                save_checkpoint(
                    checkpoint_path, adapter=adapter, optimizer=optimizer, plan=plan,
                    global_step=global_step, epoch=epoch, source=source,
                )
            if args.max_steps is not None and completed_this_run >= args.max_steps:
                save_checkpoint(
                    checkpoint_path, adapter=adapter, optimizer=optimizer, plan=plan,
                    global_step=global_step, epoch=epoch, source=source,
                )
                print(json.dumps({"status": "max_steps_reached",
                                  "global_step": global_step}), flush=True)
                return
        epoch_path = run_dir / f"epoch_{epoch+1:03d}.pt"
        save_checkpoint(epoch_path, adapter=adapter, optimizer=optimizer, plan=plan,
                        global_step=global_step, epoch=epoch, source=source)
        from safetensors.torch import save_file
        weights_path = run_dir / f"epoch_{epoch+1:03d}.safetensors"
        save_file({k:v.detach().cpu().contiguous() for k,v in adapter.state_dict().items()}, str(weights_path))
        (run_dir / f"epoch_{epoch+1:03d}.manifest.json").write_text(json.dumps({
            "epoch":epoch+1,"global_step":global_step,"source":source,
            "checkpoint_path":str(epoch_path),"checkpoint_sha256":sha256(epoch_path),
            "adapter_path":str(weights_path),"adapter_sha256":sha256(weights_path)
        },indent=2)+"\n")
        if epoch < 2:
            next_dataset = structured.load_structured_training_dataset(
                task_plan_manifest_path=TASK_MANIFEST, cache_manifest_paths=CACHE_MANIFESTS, epoch=epoch + 1
            )
            next_order = build_structured_batch_order(
                next_dataset.records,
                candidate_id="compact_lambda05_balanced",
                epoch=epoch + 1,
                strategy=BALANCED_BATCH_ORDER_STRATEGY,
            )
            next_dataset = ReindexedStage2Dataset(next_dataset, next_order.indices)
            next_plan = DistributedGlobalBatchPlan(
                [record["molecule_hash"] for record in next_dataset.records],
                epoch=epoch + 1, seed=42, global_batch_size=128, world_size=1, rank=0,
                microbatch_size=args.microbatch_size,
            )
            save_checkpoint(
                checkpoint_path, adapter=adapter, optimizer=optimizer, plan=next_plan,
                global_step=global_step, epoch=epoch + 1, source=source,
            )
            del next_dataset
    save_checkpoint(
        run_dir / "final.pt", adapter=adapter, optimizer=optimizer, plan=plan,
        global_step=global_step, epoch=2, source=source,
    )


if __name__ == "__main__":
    main()
