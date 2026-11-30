import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import Dataset, DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist

from BEATs import BEATs, BEATsConfig
from CNN_base import CNNBaseline
from Transformer_base import TransformerBaseline
from classifier import BEATsClassifier
from utils import get_optimizer, get_scheduler, get_criterion
from datasets5 import BEATsDataset
from train import Trainer
from inference import Inferencer
from sampler import DistributedEvalSampler

import time
import os
import json

def load_beats(path, device, pre=False):
    checkpoint = torch.load(path, map_location=device)
    cfg = BEATsConfig(checkpoint["cfg"])
    
    model = BEATs(cfg)

    if not pre:
        model.load_state_dict(checkpoint["model"])

    model = model.to(device)
    
    return model

def collate_fn(batch):
    wavs, labels = [], []

    wavs = [item["waveform"] for item in batch]
    labels = [item["target"] for item in batch]

    wavs = torch.stack(wavs, dim=0)
    labels = torch.tensor(labels, dtype=torch.long)

    return {
        "waveform": wavs,
        "target": labels
    }

def train_dataloader_builder(dataset, batch_size=256, num_workers=4):
    train_sampler = DistributedSampler(dataset, shuffle=True)

    train_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )

    return train_loader, train_sampler

def valid_dataloader_builder(dataset, batch_size=256, num_workers=4):
    valid_sampler = DistributedSampler(dataset, shuffle=False)

    valid_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=valid_sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )

    return valid_loader, valid_sampler

def test_dataloader_builder( dataset, sampler, batch_size=256, num_workers=4):
    test_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )

    return test_loader

def setup_ddp():
    dist.init_process_group(backend="nccl")

    local_rank = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local_rank)

    return local_rank

def create_save_dir(base_dir, mode, act_name, device):
    if dist.get_rank() == 0:
        idx = 0
        while os.path.exists(os.path.join(base_dir, f"{mode}_{act_name}_{idx}")):
            idx += 1

        act_folder = f"{mode}_{act_name}_{idx}"
        save_dir = os.path.join(base_dir, act_folder)
        os.makedirs(save_dir, exist_ok=False)

        folder_info = [act_folder, save_dir]
    else:
        folder_info = [None, None]

    dist.barrier()

    dist.broadcast_object_list(folder_info, src=0)

    return folder_info
    
def main():
    local_rank = setup_ddp()
    device = torch.device(f"cuda:{local_rank}")
    idx = 0

    with open('./config.json') as json_file:
        config = json.load(json_file)

    mode = config.get('mode')
    train_file = config.get('train_file_list')
    valid_file = config.get('valid_file_list')
    test_file = config.get('test_file_list')
    model_pt_path = config.get('model_pt_path')
    epochs = config.get('epochs')
    save_term = config.get('save_term')
    model_type = config.get('model_type')
    act_name = config.get('act_name')
    resume_path = config.get('resum_path')

    base_dir = os.path.join(os.getcwd(), 'result')

    beats_model = load_beats(model_pt_path, device=device)

    if mode == 'train':
        act_folder, save_dir = create_save_dir(base_dir, "train", act_name, device)

        # train_dataset = BEATsDataset(train_file, sample_rate=16000, chunk_sec=1, mode="train")
        train_dataset = BEATsDataset(train_file, sample_rate=16000, chunk_sec=1, mode="train")
        train_loader, train_sampler = train_dataloader_builder(train_dataset)

        label_map = train_dataset.label_map
        
        valid_dataset = BEATsDataset(valid_file, sample_rate=16000, chunk_sec=1, mode="valid")
        val_loader, valid_sampler = valid_dataloader_builder(valid_dataset)

        if model_type == 'CNN':
            model = CNNBaseline(num_classes=len(label_map)).to(device)
        elif model_type == 'BEATs':
            model = BEATsClassifier(beats_model=beats_model, num_classes=len(label_map)).to(device)
        elif model_type == 'Transformer':
            model = TransformerBaseline(num_classes=len(label_map), d_model=128, nhead=4, num_layers=3,
                                        dim_feedforward=256, dropout=0.1).to(device)
        else:
            raise ValueError

        model = DDP(model, device_ids=[local_rank], 
                    output_device=local_rank, find_unused_parameters=True)

        print(model)
        
        num_classes = len(label_map)

        class_counts = torch.tensor(train_dataset.class_counts, dtype=torch.float32)
        
        class_weights = 1.0 / torch.sqrt(class_counts)
        class_weights = class_weights / class_weights.mean()
        class_weights = class_weights.to(device)

        optimizer = get_optimizer(model, config)
        criterion = get_criterion(config, class_weights)
        # criterion = get_criterion(config)
        scheduler = get_scheduler(optimizer, config)

        t = Trainer(model=model, optimizer=optimizer, criterion=criterion, scheduler=scheduler,
                    train_loader=train_loader, val_loader=val_loader, epochs=epochs, 
                    save_term=save_term, act_folder=act_folder, resume_path=resume_path, label_map=label_map, device=device)
        t.trainer()
    
    elif mode == 'inference':
        # s_time = time.time()
        
        act_folder, save_dir = create_save_dir(base_dir, "inference", act_name, device)

        checkpoint_path = config.get("classifier_pt_path")
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        label_map = ckpt["label_map"]
        
        if model_type == 'CNN':
            model = CNNBaseline(num_classes=len(label_map)).to(device)
        elif model_type == 'BEATs':
            model = BEATsClassifier(beats_model=beats_model, num_classes=len(label_map)).to(device)
        elif model_type == 'Transformer':
            model = TransformerBaseline(num_classes=len(label_map), d_model=128, nhead=4, num_layers=3,
                                        dim_feedforward=256, dropout=0.1).to(device)
        else:
            raise ValueError
        
        model.load_state_dict(ckpt["model_state_dict"])

        model = DDP(model, device_ids=[local_rank], 
                    output_device=local_rank, find_unused_parameters=True)

        test_dataset = BEATsDataset(test_file, sample_rate=16000, chunk_sec=1, mode="test")
        test_sampler = DistributedEvalSampler(test_dataset)
        test_loader = test_dataloader_builder(test_dataset, test_sampler)
        
        inferencer = Inferencer(model=model, test_loader=test_loader, act_folder=act_folder,
                                label_map=label_map, device=device)

        distributed = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if distributed else 0
        
        result = inferencer.inferencer()
        
        if result is not None and len(result) == 3:
            preds, pred_labels, targets = result
        else:
            preds, targets = [], []
        
        if distributed:
            gathered = [None] * dist.get_world_size()
        
            dist.all_gather_object(gathered, (preds, targets))
        
            if rank == 0:
                full_preds = [x for p, _ in gathered for x in p][:len(test_dataset)]
                full_targets = [x for _, t in gathered for x in t][:len(test_dataset)]
                inferencer.evaluate(full_preds, full_targets)
        elif result is not None and len(result) == 3:
            inferencer.evaluate(preds, targets)
        # e_time = time.time()
        
        # print(e_time - s_time)

if __name__ == "__main__":
    main()