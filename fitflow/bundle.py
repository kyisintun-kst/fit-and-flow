"""Pinned public model artifacts and portable, verified bundle paths."""
import hashlib
import json
from pathlib import Path

MODEL_REPO = 'crystalseok/fit-and-flow'
MODEL_REVISION = 'c54cf533d4c61dc2d2e33fce9d48c653d168d5b3'
RELEASE_FILES = (
    'README.md', 'inference_config.json',
    'adapter/adapter_config.json', 'adapter/adapter_model.safetensors',
    'detector/conditional_dae_epoch_060.pt',
    'detector/normal_train_feature_scaler.npz', 'detector/thresholds.json',
    'processor/processor_config.json', 'processor/tokenizer.json',
    'processor/tokenizer_config.json', 'processor/chat_template.jinja',
)

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()

def bundle_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f'Bundle path must stay inside the bundle: {relative!r}')
    return path

def download_bundle(repo=MODEL_REPO, revision=MODEL_REVISION, cache_dir=None):
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=repo, revision=revision,
        allow_patterns=list(RELEASE_FILES), cache_dir=cache_dir, token=False))

def validate_bundle(root):
    root = Path(root).resolve()
    for name in RELEASE_FILES:
        if not bundle_path(root,name).is_file():
            raise FileNotFoundError(root/name)
    cfg = read_json(root/'inference_config.json')
    if cfg.get('schema_version') != 1:
        raise ValueError('Unsupported inference_config schema')
    revision = cfg.get('base_model_revision','')
    if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('The base model must have a pinned 40-character revision')
    if cfg['recognition']['frames_per_window'] != 6 or cfg['recognition']['sample_hz'] != 5:
        raise ValueError('This inference implementation expects six frames at 5 Hz')
    for key in ('exercise_ids','phase_ids'):
        ids = cfg['recognition'][key]
        if sorted(ids.values()) != list(range(len(ids))):
            raise ValueError(f'IDs must be contiguous from zero: {key}')
    digest = hashlib.sha256()
    for name in ('adapter_config.json','adapter_model.safetensors'):
        with (bundle_path(root,cfg['adapter_path'])/name).open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
    if digest.hexdigest()[:12] != cfg['adapter_sha']:
        raise ValueError('LoRA adapter checksum does not match inference_config')
    proc = bundle_path(root,cfg['processor_path'])
    for name, expected in cfg['processor_file_sha256'].items():
        if sha256_file(bundle_path(proc,name)) != expected:
            raise ValueError(f'Processor checksum mismatch: {name}')
    thresholds = read_json(bundle_path(root,cfg['detector']['thresholds']))
    if thresholds['percentile'] != 90 or thresholds['quantile_method'] != 'higher':
        raise ValueError('Unexpected threshold calibration')
    return cfg
