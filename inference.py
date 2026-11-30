import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import torchaudio
import random
import librosa
import scipy

from tqdm import trange, tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os

class Inferencer:
    def __init__(self, model, test_loader, act_folder, label_map, device):
        self.model = model
        self.test_loader = test_loader
        self.label_map = label_map
        self.idx_to_label = {v: k for k, v in label_map.items()}
        self.device = device
        self.act_folder = act_folder

        self.is_ddp = torch.distributed.is_initialized()
        self.is_main = not self.is_ddp or torch.distributed.get_rank() == 0

    @torch.no_grad()
    def inferencer(self):
        local_predictions = []
        local_targets = []

        self.model.eval()
            
        pbar = tqdm(self.test_loader, total=len(self.test_loader), desc="Inference", disable=not self.is_main)

        for batch in pbar:
            wav = batch["waveform"].to(self.device)
            logits = self.model(wav)
            preds = torch.argmax(logits, dim=-1)
            
            local_predictions.extend(preds.cpu().tolist())
            
            if "target" in batch:
                if isinstance(batch["target"], torch.Tensor):
                    local_targets.extend(batch["target"].cpu().tolist())
                else:
                    local_targets.extend(batch["target"])
            
        if self.is_ddp:
            gathered = [None] * torch.distributed.get_world_size()

            torch.distributed.all_gather_object(gathered, (local_predictions, local_targets))

            if not self.is_main:
                return None

            all_predictions = [pred for rank_predictions, _ in gathered for pred in rank_predictions]
            all_targets = [target for _, rank_targets in gathered for target in rank_targets]

        else:
            all_predictions = local_predictions
            all_targets = local_targets

        all_prediction_labels = [self.idx_to_label[idx] for idx in all_predictions]

        return all_predictions, all_prediction_labels, all_targets

    def evaluate(self, preds, targets):
        if not self.is_main:
            return
            
        accuracy = accuracy_score(targets, preds) * 100
    
        print("\n" + "=" * 50)
        print(f"Test Accuracy: {accuracy:.2f}%")
        print("=" * 50)
    
        target_names = [k for k, v in sorted(self.label_map.items(), key=lambda item: item[1])]
    
        labels = list(range(len(target_names)))
        report = classification_report(targets, preds, labels=labels, 
                                       target_names=target_names, zero_division=0)
        print(report)

        cm = confusion_matrix(targets, preds, labels=labels)
        row_sums = cm.sum(axis=1, keepdims=True)

        cm_normalized = np.divide(cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums != 0)
        
        recalls = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)

        print("\n" + "=" * 50)
        print("Class-wise Recall")
        print("=" * 50)

        for label, recall in zip(target_names, recalls):
            print(f"{label}: {recall * 100:.2f}%")

        macro_recall = np.mean(recalls) * 100
        print(f"\nMacro Recall: {macro_recall:.2f}%")

        result = []
        result.append("=" * 50)
        result.append(f"Test Accuracy: {accuracy:.2f}%")
        result.append("=" * 50)
        result.append("\nClassification Report")
        result.append(report)
        result.append("\n" + "=" * 50)
        result.append("Class-wise Recall")
        result.append("=" * 50)

        for label, recall in zip(target_names, recalls):
          result.append(f"{label}: {recall * 100:.2f}%")
        result.append(f"\nMacro Recall: {macro_recall:.2f}%")

        save_path = os.path.join("result", self.act_folder, "evaluation.txt")
        with open(save_path, "w", encoding="utf-8") as f:
            f.write("\n".join(result))
    
        fig, ax = plt.subplots(figsize=(10, 8))
    
        im = ax.imshow(cm)
    
        ax.set_xticks(np.arange(len(target_names)))
        ax.set_yticks(np.arange(len(target_names)))
    
        ax.set_xticklabels(target_names, rotation=45, ha="right")
        ax.set_yticklabels(target_names)
    
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(f"Confusion Matrix (Accuracy: {accuracy:.2f}%)")
    
        for i in range(len(target_names)):
            for j in range(len(target_names)):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    
        fig.colorbar(im, ax=ax)
        plt.tight_layout()
    
        fig.savefig(os.path.join("result", self.act_folder, "confusion_matrix.png"), dpi=300, bbox_inches="tight")

        plt.close(fig)
    
        fig, ax = plt.subplots(figsize=(10, 8))
    
        im = ax.imshow(cm_normalized)
    
        ax.set_xticks(np.arange(len(target_names)))
        ax.set_yticks(np.arange(len(target_names)))
    
        ax.set_xticklabels(target_names, rotation=45, ha="right")
        ax.set_yticklabels(target_names)
    
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title("Normalized Confusion Matrix")
    
        for i in range(len(target_names)):
            for j in range(len(target_names)):
                ax.text(j, i, f"{cm_normalized[i, j]:.2f}", ha="center", va="center")
    
        fig.colorbar(im, ax=ax)
        plt.tight_layout()
    
        fig.savefig(os.path.join("result", self.act_folder, "confusion_matrix_normalized.png"), dpi=300, bbox_inches="tight")
    
        plt.close(fig)
    
        print(f"Saved: result/{self.act_folder}/confusion_matrix.png")
        print(f"Saved: result/{self.act_folder}/confusion_matrix_normalized.png")