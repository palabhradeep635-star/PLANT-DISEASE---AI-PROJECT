import torch
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import os
import config
from dataset import get_dataloaders
from model import get_model


def evaluate():
    _, _, test_loader, classes = get_dataloaders()

    model = get_model()
    ckpt  = torch.load(os.path.join(config.MODEL_DIR, "best_model.pth"),
                       map_location="cpu",
                       weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images   = images.to(config.DEVICE)
            preds    = model(images).argmax(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    print("\n── Classification Report ──")
    print(classification_report(all_labels, all_preds,
                                 target_names=classes, digits=4))

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(22, 18))
    sns.heatmap(cm, xticklabels=classes, yticklabels=classes,
                annot=False, cmap="Blues")
    plt.title("Confusion Matrix — PlantVillage Test Set")
    plt.tight_layout()
    path = os.path.join(config.LOG_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=150)
    print(f"Confusion matrix saved → {path}")


if __name__ == "__main__":
    evaluate()