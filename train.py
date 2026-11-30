import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import Dataset, DataLoader
import torch.distributed as dist

import torchaudio
import random
import librosa
import scipy
import os
import json
import numpy as np

from tqdm import trange, tqdm

class Trainer:
    def __init__(self, model, optimizer, criterion, scheduler, train_loader, 
                 val_loader, epochs, save_term, act_folder, resume_path, label_map, device):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = epochs
        self.save_term = save_term
        self.scheduler = scheduler
        self.label_map = label_map
        self.history = []
        self.act_folder = act_folder
        self.resume_path = resume_path

        self.is_ddp = torch.distributed.is_initialized()
        self.is_main = not self.is_ddp or torch.distributed.get_rank() == 0

    def train_one_epoch(self):
        self.model.train()
        
        total_loss = 0.0
        total_samples = 0
        
        pbar = tqdm(self.train_loader, total=len(self.train_loader), desc="Training", disable=not self.is_main)

        for batch in pbar:
            wav = batch["waveform"].to(self.device, non_blocking=True)
            label = batch["target"].to(self.device, non_blocking=True)
    
            self.optimizer.zero_grad()
            logits = self.model(wav)
            
            loss = self.criterion(logits, label)
            loss.backward()

            self.optimizer.step()

            batch_size = label.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

        if dist.is_initialized():
            loss_tensor = torch.tensor(total_loss, dtype=torch.float64, device=self.device)
            sample_tensor = torch.tensor(total_samples, dtype=torch.float64, device=self.device)
    
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(sample_tensor, op=dist.ReduceOp.SUM)
    
            global_loss = (loss_tensor / sample_tensor).item()
    
        else:
            global_loss = total_loss / total_samples

        return global_loss

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        
        total_loss = 0.0
        total_samples = 0
        
        vpbar = tqdm(self.val_loader, total=len(self.val_loader), desc="Validation", disable=not self.is_main)
    
        for batch in vpbar:
            wav = batch["waveform"].to(self.device, non_blocking=True)
            label = batch["target"].to(self.device, non_blocking=True)
    
            logits = self.model(wav)
    
            loss = self.criterion(logits, label)
            batch_size = label.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size
    
        if dist.is_initialized():
            loss_tensor = torch.tensor(total_loss, dtype=torch.float64, device=self.device)
            sample_tensor = torch.tensor(total_samples, dtype=torch.float64, device=self.device)
    
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(sample_tensor, op=dist.ReduceOp.SUM)
    
            global_loss = (loss_tensor / sample_tensor).item()
    
        else:
            global_loss = total_loss / total_samples

        return global_loss

    def get_model_state_dict(self, model):
        if hasattr(model, "module"):
            return model.module.state_dict()
        return model.state_dict()

    def trainer(self):
        patience = 10

        if self.resume_path is not None:
            start_epoch, best_loss, patience_cnt = self.resume_training(self.resume_path)
        else:
            start_epoch = 0
            best_loss = float("inf")
            patience_cnt = 0

        os.makedirs("./result", exist_ok=True)
        
        for epoch in trange(start_epoch, self.epochs, disable=not self.is_main):
            if (hasattr(self.train_loader, "sampler")
                and isinstance(self.train_loader.sampler, 
                               torch.utils.data.distributed.DistributedSampler)):
                self.train_loader.sampler.set_epoch(epoch)
        
            train_loss = self.train_one_epoch()
            val_loss = self.validate()
        
            if self.is_main:
                print(f"Epoch {epoch+1}/{self.epochs} | Train: {train_loss:.6f} | Val: {val_loss:.6f}")

            epoch_log = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss
            }
            self.history.append(epoch_log)

            if self.is_main:
                with open(f"./result/{self.act_folder}/loss_history.json", "w") as f:
                    json.dump(self.history, f, indent=4)
        
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            else:
                self.scheduler.step()
        
            if val_loss < best_loss:
                best_loss = val_loss
                
                patience_cnt = 0
                self.save_checkpoint(f"./result/{self.act_folder}/best.pt", epoch, best_loss, patience_cnt)
            else:
                patience_cnt += 1

            if epoch == 0 or (epoch + 1) % self.save_term == 0:
                self.save_checkpoint(f"./result/{self.act_folder}/{epoch+1}.pt", epoch, best_loss, patience_cnt)

            early_stop_flag = torch.tensor(1 if patience_cnt >= patience else 0, device=self.device)
                
            if dist.is_initialized():
                dist.all_reduce(early_stop_flag, op=dist.ReduceOp.MAX)
                
            if early_stop_flag.item() > 0:
                if not dist.is_initialized() or dist.get_rank() == 0:
                    print("Early stopping")
    
                if dist.is_initialized():
                        dist.barrier()
                break

    def save_checkpoint(self, path, epoch, best_loss, patience_cnt):
        local_rng_state = {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(self.device) if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        }
    
        if self.is_ddp:
            rng_states = [None for _ in range(torch.distributed.get_world_size())]
            torch.distributed.all_gather_object(rng_states, local_rng_state)
        else:
            rng_states = [local_rng_state]
    
        if not self.is_main:
            return
    
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.get_model_state_dict(self.model),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "best_loss": best_loss,
            "patience_cnt": patience_cnt,
            "history": self.history,
            "label_map": self.label_map,
            "config": {
                "epochs": self.epochs,
                "patience": 10,
                "save_term": self.save_term,
            },
            "rng_states": rng_states,
            "world_size": len(rng_states),
        }
    
        torch.save(checkpoint, path)

    def resume_training(self, checkpoint_path):
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False
        )
    
        model = self.model.module if hasattr(self.model, "module") else self.model
        model.load_state_dict(checkpoint["model_state_dict"])
    
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
        if self.scheduler and checkpoint["scheduler_state_dict"] is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    
        self.history = checkpoint.get("history", [])
    
        start_epoch = checkpoint["epoch"] + 1
        best_loss = checkpoint["best_loss"]
        patience_cnt = checkpoint["patience_cnt"]
    
        rng_states = checkpoint.get("rng_states")
    
        if rng_states:
            world_size = dist.get_world_size() if self.is_ddp else 1
            rank = dist.get_rank() if self.is_ddp else 0
    
            if world_size == len(rng_states):
                rng = rng_states[rank]
    
                torch.set_rng_state(rng["torch"].cpu())
    
                if torch.cuda.is_available() and rng["cuda"] is not None:
                    torch.cuda.set_rng_state(rng["cuda"].cpu(), self.device)
    
                np.random.set_state(rng["numpy"])
                random.setstate(rng["python"])
    
            else:
                if self.is_main:
                    print(f"World size changed ({len(rng_states)} -> {world_size}). RNG restoration skipped.")
    
        if self.is_main:
            print(f"Resuming from epoch {start_epoch}")
    
        return start_epoch, best_loss, patience_cnt