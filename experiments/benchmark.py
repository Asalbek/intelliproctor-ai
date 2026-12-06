"""Evaluate IntelliProctor CNN v2 or recover documented notebook results.

Run from any directory. Class 0 is cheating; class 1 is non_cheating.
Live evaluation requires the original held-out dataset. Notebook mode only
reconstructs the previously reported results, not a new evaluation.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
LABELS = ['Cheating', 'Non-cheating']


def notebook_output(path):
    notebook = json.loads(path.read_text(encoding='utf-8'))
    return '\n'.join(''.join(out.get('text', []))
                     for cell in notebook['cells']
                     for out in cell.get('outputs', []))


def learning_curves(log, output):
    pattern = (r'Epoch \[(\d+)/(\d+)\] Train Loss: ([\d.]+) \| '
               r'Train Acc: ([\d.]+)% \|\| Val Loss: ([\d.]+) \| '
               r'Val Acc: ([\d.]+)%')
    rows = np.array(re.findall(pattern, log), dtype=float)
    if rows.size == 0 or len(rows) != int(rows[0, 1]) or not np.array_equal(rows[:, 0], np.arange(1, len(rows)+1)):
        raise ValueError('Notebook must contain one complete CNN v2 training log.')
    epochs, _, train_loss, train_acc, val_loss, val_acc = rows.T
    best = int(epochs[np.argmax(val_acc)])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout='constrained')
    for ax, train, valid, name, unit in [
        (axes[0], train_loss, val_loss, 'Loss', 'Cross-entropy loss'),
        (axes[1], train_acc, val_acc, 'Accuracy', 'Accuracy (%)')]:
        ax.plot(epochs, train, 'o-', label='Training')
        ax.plot(epochs, valid, 's--', label='Validation')
        ax.axvline(best, color='gray', linestyle=':', label=f'Best val. epoch: {best}')
        ax.set(title=name, xlabel='Epoch', ylabel=unit, xticks=epochs)
        ax.grid(alpha=.25)
        ax.legend(fontsize=9)
    fig.suptitle('ProctoringCNNv2 — recorded training history', fontweight='bold')
    fig.savefig(output / 'learning_curves.png', dpi=180)
    plt.close(fig)
    print(f'Best recorded validation accuracy: {max(val_acc):.2f}% (epoch {best})')


def recover_matrix(log):
    # Notebook's binary precision/recall refer to class 1 (non_cheating).
    # Recover integer counts from the saved four-decimal metrics and supports.
    counts = re.search(r'\[TEST\s*\]\s*non_cheating:\s*(\d+).*?cheating:\s*(\d+)', log)
    result = re.search(r'\[FINAL TEST RESULT - CUSTOM CNN v2\]\s*Test Accuracy:\s*([\d.]+)%\s*Precision:\s*([\d.]+)\s*Recall:\s*([\d.]+)\s*F1-Score:\s*([\d.]+)', log)
    if not counts or not result:
        raise ValueError('Required saved notebook results are missing.')
    n1, n0 = map(int, counts.groups())
    acc, prec, rec, f1 = result.groups()
    candidates = []
    for tp1 in range(1, n1 + 1):
        if f'{tp1/n1:.4f}' != rec:
            continue
        for fp1 in range(n0 + 1):
            tp0 = n0 - fp1
            if (f'{100*(tp0+tp1)/(n0+n1):.2f}' == acc and
                f'{tp1/(tp1+fp1):.4f}' == prec and
                f'{2*tp1/(n1+tp1+fp1):.4f}' == f1):
                candidates.append(np.array([[tp0, fp1], [n1-tp1, tp1]]))
    if len(candidates) != 1:
        raise ValueError('Saved metrics do not uniquely determine the confusion matrix.')
    return candidates[0]


def report(cm, output, source):
    # Rows are actual classes; columns are predicted classes, in order [0, 1].
    tp, fn, fp, tn = map(int, cm.ravel())
    y_true = np.repeat([0, 0, 1, 1], [tp, fn, fp, tn])
    y_pred = np.repeat([0, 1, 0, 1], [tp, fn, fp, tn])
    print('\nSource:', source)
    print(classification_report(y_true, y_pred, labels=[0, 1], target_names=LABELS,
                                digits=4, zero_division=0))
    print(f'False positive rate: {fp/(fp+tn):.2%}' if fp+tn else 'False positive rate: undefined')
    print(f'False negative rate: {fn/(tp+fn):.2%}' if tp+fn else 'False negative rate: undefined')
    metrics = {
        "source": source,
        "total_samples": int(cm.sum()),
        "class_mapping": {
            "cheating": 0,
            "non_cheating": 1
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true, y_pred,
            labels=[0, 1],
            target_names=LABELS,
            output_dict=True,
            zero_division=0
        ),
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "false_negative_rate": fn / (tp + fn) if tp + fn else None
    }

    # Advanced classification evaluation metrics
    from sklearn.metrics import (
        balanced_accuracy_score,
        matthews_corrcoef,
        cohen_kappa_score
    )

    advanced_metrics = {
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "matthews_correlation_coefficient": float(
            matthews_corrcoef(y_true, y_pred)
        ),
        "cohens_kappa": float(
            cohen_kappa_score(y_true, y_pred)
        ),
        "specificity": float(
            tn / (tn + fp)
        ) if tn + fp else None,
        "negative_predictive_value": float(
            tn / (tn + fn)
        ) if tn + fn else None
    }

    metrics["advanced_metrics"] = advanced_metrics

    print("\\nAdvanced evaluation metrics:")

    for name, value in advanced_metrics.items():
        label = name.replace("_", " ").title()
        if value is not None:
            print(f"{label}: {value:.4f}")
        else:
            print(f"{label}: N/A")

    metrics_path = output / "benchmark_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8"
    )
    print(f"Metrics saved to: {metrics_path}")

    # Export per-class evaluation metrics to CSV
    import csv

    csv_path = output / "benchmark_metrics.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Class", "Precision", "Recall",
            "F1 Score", "Support", "Source"
        ])

        report = metrics["classification_report"]

        for label in [*LABELS, "macro avg", "weighted avg"]:
            values = report[label]
            writer.writerow([
                label,
                round(values["precision"], 6),
                round(values["recall"], 6),
                round(values["f1-score"], 6),
                int(values["support"]),
                metrics["source"]
            ])

    print(f"CSV metrics saved to: {csv_path}")


    normalized = np.divide(cm, cm.sum(axis=1, keepdims=True),
                           out=np.zeros_like(cm, dtype=float), where=cm.sum(axis=1, keepdims=True)!=0)
    fig, ax = plt.subplots(figsize=(6.6, 5.3), layout='constrained')
    img = ax.imshow(normalized, cmap='Blues', vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i,j]}\n{normalized[i,j]:.2%}', ha='center', va='center',
                    fontsize=15, color='white' if normalized[i,j] > .55 else 'black')
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=LABELS, yticklabels=LABELS,
           xlabel='Predicted class', ylabel='Actual class', title='ProctoringCNNv2 — confusion matrix')
    fig.colorbar(img, ax=ax, label='Fraction of actual class')
    fig.text(.5, .01, source, ha='center', fontsize=9)
    fig.savefig(output / 'confusion_matrix.png', dpi=180)
    plt.close(fig)


def live_evaluation(test_dir, weights, device_name, batch_size):
    if not test_dir.is_dir():
        raise SystemExit(f'Test dataset not found: {test_dir}\nGet the original dataset or use --from-notebook.')
    import torch
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader
    sys.path.insert(0, str(ROOT))
    from models.proctoring_cnn import ProctoringCNNv2, get_device
    device = get_device() if device_name == 'auto' else torch.device(device_name)
    transform = transforms.Compose([
        transforms.Resize((128, 128)), transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    dataset = datasets.ImageFolder(str(test_dir), transform=transform)
    if dataset.class_to_idx != {'cheating': 0, 'non_cheating': 1}:
        raise ValueError(f'Unexpected class mapping: {dataset.class_to_idx}')
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model = ProctoringCNNv2().to(device)
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    model.eval()
    print(f'Device: {device} | Images: {len(dataset)} | Parameters: {sum(p.numel() for p in model.parameters()):,}')
    if len(dataset) != 476 or np.bincount(dataset.targets, minlength=2).tolist() != [238, 238]:
        print('Warning: test set size or class balance differs from the notebook.')
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        elif device.type == 'mps':
            torch.mps.synchronize()
    actual, predicted = [], []
    with torch.inference_mode():
        for images, labels in loader:
            outputs = model(images.to(device))
            actual.extend(labels.tolist())
            predicted.extend(outputs.argmax(dim=1).cpu().tolist())
        # Single-image forward latency; excludes image decoding and preprocessing.
        sample = dataset[0][0].unsqueeze(0).to(device)
        for _ in range(5):
            model(sample)
        sync()
        times = []
        for _ in range(30):
            start = time.perf_counter()
            model(sample)
            sync()
            times.append((time.perf_counter()-start)*1000)
    print(f'Single-image model latency (mean): {np.mean(times):.2f} ms | p95: {np.percentile(times, 95):.2f} ms')
    return confusion_matrix(actual, predicted, labels=[0, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-dir', type=Path, default=ROOT / 'dataset/test')
    parser.add_argument('--weights', type=Path, default=ROOT / 'model_best.pth')
    parser.add_argument('--notebook', type=Path, default=ROOT / 'training_and_experiments.ipynb')
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--from-notebook', action='store_true', help='Recover saved results without the dataset.')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    log = notebook_output(args.notebook)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.from_notebook:
        cm = recover_matrix(log)
        source = 'Reconstructed from saved notebook metrics (not a new test)'
    else:
        cm = live_evaluation(args.test_dir, args.weights, args.device, args.batch_size)
        source = 'Live evaluation on supplied test images'
    learning_curves(log, args.output_dir)
    report(cm, args.output_dir, source)
    print(f'Plots saved in: {args.output_dir}')


if __name__ == '__main__':
    main()
