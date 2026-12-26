"""Fine-tune one meeting-role model; choose the checkpoint using dev macro-F1 only."""

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np

from vaidh.meeting_model import checkpoint_digest, metrics, predict, tokenize
from vaidh.meetings import ARTIFACT_DIR, CONTEXT, LABELS, load_split, split_fingerprint, write_json
from vaidh.search_index import MODEL_NAME, MODEL_REVISION, model_snapshot


def train(root: Path, epochs: int = 8, batch_size: int = 24, device: str = 'cpu', seed: int = 42,
          output_dir: Path | None = None) -> dict:
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    import transformers
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if epochs < 1 or batch_size < 1:
        raise ValueError('Epochs and batch size must be positive.')
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable. Use --device cpu.')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if device == 'cuda':
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)

    started = time.perf_counter()
    train_meetings, train_labels = load_split(root, 'train')
    dev_meetings, dev_labels = load_split(root, 'dev')
    train_targets = [label for labels in train_labels for label in labels]
    dev_targets = [label for labels in dev_labels for label in labels]
    snapshot = model_snapshot()
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        snapshot, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={name: i for i, name in enumerate(LABELS)}, local_files_only=True).to(device)
    train_encoded = tokenize(tokenizer, train_meetings)
    dev_encoded = tokenize(tokenizer, dev_meetings)
    output = output_dir or root / ARTIFACT_DIR
    output.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(output / 'initial')
    model.save_pretrained(output / 'initial', safe_serialization=True)
    initial_digest = checkpoint_digest(output / 'initial')
    encoder_before = model.bert.embeddings.word_embeddings.weight.detach().cpu().clone()
    initial_dev, _ = predict(model, dev_encoded, device, batch_size)
    keys = list(train_encoded)
    dataset = TensorDataset(*(train_encoded[key] for key in keys), torch.tensor(train_targets))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)
    counts = torch.bincount(torch.tensor(train_targets), minlength=len(LABELS)).float()
    if (counts == 0).any():
        raise ValueError('Training data does not cover all 12 meeting roles.')
    weights = (counts.sum() / (len(LABELS) * counts)).sqrt().to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    total_steps = epochs * len(loader)
    warmup = max(1, int(total_steps * 0.1))

    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    best, selected_epoch = -1.0, 0
    trials = []
    record = {
        'model_name': MODEL_NAME, 'model_revision': MODEL_REVISION, 'labels': list(LABELS), 'context': CONTEXT,
        'seed': seed, 'device': device, 'torch': torch.__version__, 'transformers': transformers.__version__,
        'train_meetings': len(train_meetings), 'train_spans': len(train_targets),
        'dev_meetings': len(dev_meetings), 'dev_spans': len(dev_targets),
        'split_sha256': {split: split_fingerprint(root, split) for split in ('train', 'dev')},
        'initial_model_sha256': initial_digest, 'initial_dev': metrics(dev_targets, initial_dev),
        'objective': 'Cross entropy with inverse-square-root training class-frequency weights',
        'optimizer': {'name': 'AdamW', 'learning_rate': 3e-5, 'weight_decay': 0.01,
                      'batch_size': batch_size, 'epochs': epochs, 'warmup_steps': warmup},
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'selection': 'Maximum dev macro-F1 over all 12 labels; earliest epoch wins ties',
        'trials': trials, 'complete': False,
    }
    write_json(output / 'training.json', record)
    print(f'Training on {len(train_targets)} spans; validation on {len(dev_targets)}; device={device}', flush=True)
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        total_loss = 0.0
        for step, values in enumerate(loader, 1):
            batch = {key: value.to(device) for key, value in zip(keys, values[:-1])}
            targets = values[-1].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(**batch).logits
            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(targets)
            if step % 40 == 0:
                print(f'Epoch {epoch}/{epochs}, batch {step}/{len(loader)}, loss={loss.item():.4f}', flush=True)
        predictions, _ = predict(model, dev_encoded, device, batch_size)
        scored = metrics(dev_targets, predictions)
        trial = {'epoch': epoch, 'train_loss': total_loss / len(train_targets),
                 'dev': scored, 'seconds': time.perf_counter() - epoch_start}
        trials.append(trial)
        if scored['macro_f1'] > best:
            best, selected_epoch = scored['macro_f1'], epoch
            model.save_pretrained(output / 'model', safe_serialization=True)
            tokenizer.save_pretrained(output / 'model')
        write_json(output / 'training.json', record)
        print(f'Epoch {epoch}: loss={trial["train_loss"]:.4f}, dev macro-F1={best:.4f} best '
              f'(current {scored["macro_f1"]:.4f}), {trial["seconds"]:.1f}s', flush=True)
    encoder_delta = float((model.bert.embeddings.word_embeddings.weight.detach().cpu() - encoder_before).abs().max())
    if encoder_delta == 0:
        raise ValueError('Pretrained encoder weights did not change during fine-tuning.')
    record.update(complete=True, selected_epoch=selected_epoch, selected_dev_macro_f1=best,
                  selected_model_sha256=checkpoint_digest(output / 'model'),
                  pretrained_embedding_max_absolute_update=encoder_delta,
                  total_seconds=time.perf_counter() - started)
    write_json(output / 'training.json', record)
    print(f'Frozen epoch {selected_epoch}; dev macro-F1={best:.4f}. Run python -m vaidh.evaluate_meetings.', flush=True)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=24)
    args = parser.parse_args()
    try:
        train(Path(__file__).resolve().parents[1], args.epochs, args.batch_size, args.device)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f'Meeting training failed: {error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
