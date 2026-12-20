"""Versioned main-adapter selection for a separately evaluated descriptor sidecar.

This module does not train, prune checkpoints, or alter raw task metrics.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

VERSION = 'main_adapter_five_task_macro_v2'
EXECUTION = 'route_b_stage2_seed42_adapter_only_structured_facts_output_contract_v3'
ISOLATION = ('candidate_derived_artifacts_used', 'candidate_library_accessed',
             'candidate_overlap_claimed_zero', 'candidate_overlap_screened',
             'sealed_data_accessed')
COMPONENTS = {
    'binary': ['binary_balanced_accuracy'],
    'local': ['local_macro_f1'],
    'count': ['count_exact_accuracy'],
    'caption': ['caption_fact_precision', 'caption_fact_recall'],
    'preference': ['preference_accuracy', 'preference_auroc'],
}
RULE = {
    'version': VERSION,
    'deployment': 'main_adapter_with_independently_validated_descriptor_sidecar',
    'components': COMPONENTS,
    'task_weights': {name: 0.2 for name in COMPONENTS},
    'within_task_reduction': 'arithmetic_mean',
    'descriptor_role': 'raw_diagnostic_only_no_clipping_no_selection_weight',
    'tie_breakers': ['lower_validation_language_loss', 'earlier_epoch'],
    'expected_epochs': [1, 2, 3],
    'seed': 42,
    'nonfinite_policy': 'reject_evidence_including_nonfinite_raw_descriptor',
    'quality_gates': 'selection_does_not_imply_deployment_gate_pass',
    'checkpoint_retention': 'retain_all_three_epoch_checkpoints_and_raw_generations',
}


def read_json(path):
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object')
    return value


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False, ensure_ascii=False).encode()).hexdigest()


def publish(path, value, *, idempotent=False):
    """Atomic no-overwrite publication, also safe for simultaneous DDP ranks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        try:
            json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            if not idempotent or read_json(path) != value:
                raise
    finally:
        temporary.unlink(missing_ok=True)
    return sha256(path)


def number(value, name, *, unit=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    if value < 0 or (unit and value > 1):
        raise ValueError(f'{name} is outside its valid range')
    return float(value)


def main_score(metrics):
    components = {task: sum(number(metrics.get(name), name, unit=True) for name in names) / len(names)
                  for task, names in COMPONENTS.items()}
    return sum(components.values()) / len(components), components


def make_policy(task_manifest, source_paths):
    task_manifest = Path(task_manifest).resolve()
    tasks = read_json(task_manifest)
    if (tasks.get('sampling_revision_version') != 'molbridge_fact_polarity_capacity_balanced_v2'
            or tasks.get('data_revision') is not True
            or tasks.get('release_state') != 'prepared_not_trained'):
        raise ValueError('Policy requires the audited new task-plan revision')
    return {
        'artifact_type': 'molbridge_checkpoint_selection_policy',
        'rule': copy.deepcopy(RULE),
        'task_manifest_path': str(task_manifest),
        'task_manifest_sha256': sha256(task_manifest),
        'development_definition_sha256': object_sha(tasks['development']),
        'sampling_revision_version': tasks['sampling_revision_version'],
        'sources': {str(Path(p).resolve()): sha256(p) for p in source_paths},
    }


def load_policy(path, expected_sha):
    if sha256(path) != expected_sha:
        raise ValueError('Selection policy SHA256 mismatch')
    policy = read_json(path)
    if policy.get('artifact_type') != 'molbridge_checkpoint_selection_policy' or policy.get('rule') != RULE:
        raise ValueError('Unknown or modified checkpoint selection rule')
    tasks = read_json(policy['task_manifest_path'])
    if (sha256(policy['task_manifest_path']) != policy['task_manifest_sha256']
            or object_sha(tasks['development']) != policy['development_definition_sha256']):
        raise ValueError('Selection policy task/development manifest changed')
    if not policy.get('sources'):
        raise ValueError('Selection policy has no bound source code')
    for source, digest in policy['sources'].items():
        if sha256(source) != digest:
            raise ValueError(f'Selection policy source changed: {source}')
    return policy


def binding_path(run_dir):
    run = Path(run_dir).resolve()
    # The frozen trainer requires that run_dir does not exist before launch.
    return run.parent / (run.name + '.selection-binding.json')


def bind_training_launch(policy, policy_sha, *, run_dir, config_path, readiness_path,
                         activation_sha, repair_sha, activation_path, resume=False):
    run = Path(run_dir).resolve()
    readiness = read_json(readiness_path)
    config_sha = sha256(config_path)
    task = readiness['artifacts']['task_plans']
    if (task['sha256'] != policy['task_manifest_sha256']
            or sha256(task['path']) != policy['task_manifest_sha256']
            or readiness.get('config_sha256') != config_sha):
        raise ValueError('Training readiness does not bind the policy task plan/config')
    if run.name != 'seed_42_' + config_sha[:12]:
        raise ValueError('Run must be isolated by its configuration hash')
    if sha256(activation_path) != activation_sha:
        raise ValueError('Activation file SHA256 mismatch')
    value = {
        'artifact_type': 'molbridge_pretraining_selection_binding',
        'selection_policy_sha256': policy_sha, 'selection_rule_version': VERSION,
        'run_dir': str(run), 'config_sha256': config_sha,
        'task_manifest_sha256': policy['task_manifest_sha256'],
        'readiness_sha256': sha256(readiness_path),
        'formal_activation_sha256': activation_sha,
        'formal_activation_canonical_sha256': object_sha(read_json(activation_path)),
        'batch_repair_manifest_sha256': repair_sha,
    }
    path = binding_path(run)
    if resume:
        if not path.is_file() or read_json(path) != value:
            raise ValueError('Resume requires the original unchanged pretraining selection binding')
    else:
        if run.exists():
            raise ValueError('Cannot attach a new selection policy to an existing training run')
        publish(path, value, idempotent=True)
    return value


def load_binding(run_dir, policy, policy_sha):
    value = read_json(binding_path(run_dir))
    if (value.get('artifact_type') != 'molbridge_pretraining_selection_binding'
            or value.get('selection_policy_sha256') != policy_sha
            or value.get('selection_rule_version') != VERSION
            or value.get('run_dir') != str(Path(run_dir).resolve())
            or value.get('task_manifest_sha256') != policy['task_manifest_sha256']):
        raise ValueError('Run selection binding does not match policy')
    return value


def validate_checkpoint(path, *, epoch, binding):
    path = Path(path).resolve()
    run = Path(binding['run_dir'])
    expected = run / 'checkpoints' / f'step_{epoch * 1872:09d}' / 'manifest.json'
    if path != expected:
        raise ValueError('Checkpoint is outside its bound run/epoch')
    checkpoint = read_json(path)
    if (checkpoint.get('schema_version') != 7 or checkpoint.get('execution_version') != EXECUTION
            or checkpoint.get('artifact_type') != 'stage2_seed42_distributed_checkpoint'
            or checkpoint.get('status') != 'complete' or checkpoint.get('epoch') != epoch - 1
            or checkpoint.get('global_step') != epoch * 1872 or checkpoint.get('world_size') != 4):
        raise ValueError('Invalid checkpoint identity')
    provenance = checkpoint.get('provenance', {})
    for key, field in [('task_plan_sha256', 'task_manifest_sha256'),
                       ('adapter_config_sha256', 'config_sha256'),
                       ('formal_activation_sha256', 'formal_activation_canonical_sha256'),
                       ('batch_repair_manifest_sha256', 'batch_repair_manifest_sha256')]:
        if provenance.get(key) != binding[field]:
            raise ValueError(f'Checkpoint provenance mismatch: {key}')
    files = checkpoint.get('files', [])
    required = {'adapter.safetensors', 'training_state/common.pt'} | {
        f'training_state/rank_{rank:03d}.pt' for rank in range(4)}
    if {item.get('path') for item in files} != required or len(files) != len(required):
        raise ValueError('Incomplete checkpoint file inventory')
    for item in files:
        file = path.parent / item['path']
        if (not file.is_file() or not file.resolve().is_relative_to(path.parent)
                or file.stat().st_size != item['size_bytes'] or sha256(file) != item['sha256']):
            raise ValueError(f'Checkpoint file missing or changed: {file}')
    return sha256(path)


def revise_epoch_evidence(legacy, *, policy, policy_sha, binding, checkpoint_path,
                          generation_manifest_path):
    """Called after the frozen loader has validated raw records and computed metrics."""
    result = copy.deepcopy(legacy)
    generation = read_json(generation_manifest_path)
    epoch = result.get('epoch')
    if type(epoch) is not int or epoch not in RULE['expected_epochs']:
        raise ValueError('Invalid epoch')
    checkpoint_sha = validate_checkpoint(checkpoint_path, epoch=epoch, binding=binding)
    if (generation.get('development_task_plan_sha256') != policy['task_manifest_sha256']
            or generation.get('checkpoint_manifest_sha256') != checkpoint_sha
            or generation.get('epoch') != epoch or generation.get('formal') is not True
            or generation.get('record_count') != 20000
            or result.get('checkpoint_manifest_sha256') != checkpoint_sha
            or result.get('evaluation_manifest_sha256') != sha256(generation_manifest_path)):
        raise ValueError('Raw generation, checkpoint and policy do not agree')
    for name in ISOLATION:
        if result.get(name) is not False or generation.get(name) is not False:
            raise ValueError('Evaluation isolation contract failed')
    metrics = result['point_metrics']
    number(metrics.get('descriptor_macro_nmae'), 'raw descriptor_macro_nmae')
    score, components = main_score(metrics)
    result.update(
        selection_rule_version=VERSION, selection_policy_sha256=policy_sha,
        selection_binding_sha256=sha256(binding_path(binding['run_dir'])),
        task_manifest_sha256=policy['task_manifest_sha256'],
        development_definition_sha256=policy['development_definition_sha256'],
        run_dir=binding['run_dir'], checkpoint_manifest_path=str(Path(checkpoint_path).resolve()),
        generation_manifest_path=str(Path(generation_manifest_path).resolve()),
        validation_composite=score, selection_components=components,
    )
    metrics['validation_composite'] = score
    return result


def select_best_epoch(records, *, policy, policy_sha, binding):
    if len(records) != 3 or sorted(r.get('epoch', 0) for r in records) != [1, 2, 3]:
        raise ValueError('Selection requires exactly epochs 1, 2 and 3')
    binding_sha = sha256(binding_path(binding['run_dir']))
    evaluation_contracts = set()
    for record in records:
        expected = {
            'schema_version': 7, 'execution_version': EXECUTION, 'seed': 42,
            'artifact_type': 'stage2_structured_facts_epoch_development',
            'selection_rule_version': VERSION, 'selection_policy_sha256': policy_sha,
            'selection_binding_sha256': binding_sha,
            'run_dir': binding['run_dir'], 'task_manifest_sha256': policy['task_manifest_sha256'],
            'development_definition_sha256': policy['development_definition_sha256'],
            'graph_use_evaluated': False, **{key: False for key in ISOLATION},
        }
        if any(record.get(key) != value or type(record.get(key)) is not type(value)
               for key, value in expected.items()) or type(record['epoch']) is not int:
            raise ValueError('Mixed, legacy, or invalid epoch evidence')
        number(record.get('validation_language_loss'), 'validation_language_loss')
        metrics = record['point_metrics']
        number(metrics.get('descriptor_macro_nmae'), 'raw descriptor_macro_nmae')
        score, components = main_score(metrics)
        if (record.get('validation_composite') != score
                or metrics.get('validation_composite') != score
                or record.get('selection_components') != components):
            raise ValueError('Stored selection score does not match raw task metrics')
        digest = validate_checkpoint(record['checkpoint_manifest_path'], epoch=record['epoch'], binding=binding)
        if digest != record.get('checkpoint_manifest_sha256'):
            raise ValueError('Checkpoint manifest changed since evaluation')
        generation_path = record['generation_manifest_path']
        if sha256(generation_path) != record.get('evaluation_manifest_sha256'):
            raise ValueError('Raw generation manifest changed since evaluation')
        generation = read_json(generation_path)
        evaluation_contracts.add((generation.get('development_token_cache_sha256'),
                                  generation.get('parser_contract_sha256'),
                                  generation.get('count_contract_sha256'),
                                  record.get('zinc_descriptor_statistics_sha256')))
        if (generation.get('checkpoint_manifest_sha256') != digest
                or generation.get('development_task_plan_sha256') != policy['task_manifest_sha256']
                or generation.get('epoch') != record['epoch']):
            raise ValueError('Raw generation identity mismatch')
        raw = (Path(generation_path).parent / generation['records_file']).resolve()
        if (not raw.is_relative_to(Path(generation_path).resolve().parent)
                or sha256(raw) != generation['records_file_sha256']):
            raise ValueError('Raw generation records missing or changed')
    if len(evaluation_contracts) != 1:
        raise ValueError('Epochs use different development cache, parser or normalization')
    winner = min(records, key=lambda r: (-r['validation_composite'], r['validation_language_loss'], r['epoch']))
    return {
        'schema_version': 7, 'execution_version': EXECUTION,
        'artifact_type': 'stage2_structured_facts_checkpoint_selection', 'status': 'selected',
        'selection_rule_version': VERSION, 'selection_policy_sha256': policy_sha,
        'selection_binding_sha256': binding_sha, 'run_dir': binding['run_dir'],
        'task_manifest_sha256': policy['task_manifest_sha256'],
        'selected_epoch': winner['epoch'],
        'selected_checkpoint_manifest_sha256': winner['checkpoint_manifest_sha256'],
        'selected_evaluation_manifest_sha256': winner['evaluation_manifest_sha256'],
        'validation_composite': winner['validation_composite'],
        'validation_language_loss': winner['validation_language_loss'],
        'selection_basis': ['higher_five_task_macro_score', *RULE['tie_breakers']],
        'epoch_results': sorted(copy.deepcopy(records), key=lambda r: r['epoch']),
        'graph_use_used_for_selection': False, **{key: False for key in ISOLATION},
        'descriptor_sidecar_validation_required': True,
        'deployment_gate_pass_claimed': False,
        'checkpoint_files_verified': True,
    }
