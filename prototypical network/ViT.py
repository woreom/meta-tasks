import os
import math
import pickle
import random
from glob import glob
from functools import partial
from typing import Dict, Optional, Callable

# for math operations
import gdown
import numpy as np
from tqdm import tqdm

# ML packages
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils

# training visualization
# from tqdm import trange
import matplotlib.pyplot as plt
# from torch.utils.tensorboard import SummaryWriter

import learn2learn as l2l
from learn2learn.data.transforms import NWays, KShots, LoadData, RemapLabels

# impelementations
import sys
sys.path.append('../prototypical network/')
from autoencoders import ResNetAutoEncoder
from prototypical_network import ClassificationDataset, PrototypicalNetwork, Convnet, UnsupervisedDataset
from autoencoder_prototypical import PrototypicalAutoencoderNetwork, ArcAutoencoder, ArcLayer, ArcMarginProduct, AddMarginProduct, SphereProduct
from autoencoder_vit import DinoV2Autoencoder

state = 42
torch.manual_seed(state)
torch.cuda.manual_seed(state)
np.random.seed(state)
random.seed(state)
torch.backends.cudnn.enabled=False
torch.backends.cudnn.deterministic=True

# %%
def create_folder(path):
    if not os.path.exists(path):
        os.makedirs(path)

def get_mini_imagenet_dataset(path: str= "../../datasets/mini_imagenet/",
                        mode: str= "train") -> torch.utils.data.Dataset:
    
    transform = transforms.Compose(
        [transforms.ToTensor(),
         transforms.Resize((96,96), antialias=True),
         transforms.Normalize((0.5), (0.5))
        ])
    
    # mean = [x/255.0 for x in [120.39586422,  115.59361427, 104.54012653]]
    # std = [x/255.0 for x in [70.68188272,  68.27635443,  72.54505529]]
    # normalize = transforms.Normalize(mean=mean, std=std)
    # transform = transforms.Compose([transforms.RandomResizedCrop((96, 96), scale=(0.05, 1.0)),
    #                                 transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
    #                                 transforms.RandomHorizontalFlip(),
    #                                 #lambda x: np.asarray(x),
    #                                 transforms.ToTensor(),
    #                                 normalize
    #                                     ])

    # transform = transforms.ToTensor()

    dataset = datasets.ImageFolder(path+f'/{mode}/',
                                        transform=transform)
    dataset.y = [64] if mode == "train" else [20] if mode == "test" else [16]
    return dataset

def get_tiered_imagenet_dataset(path: str= "../../datasets/tiered_imagenet/",
                        mode: str= "train") -> torch.utils.data.Dataset:
    
    transform = transforms.Compose(
        [transforms.ToTensor(),
         transforms.Resize((96,96), antialias=True),
         transforms.Normalize((0.5), (0.5))
        ])

    # transform = transforms.ToTensor()

    dataset = datasets.ImageFolder(path+f'/{mode}/',
                                        transform=transform)
    dataset.y = [351] if mode == "train" else [160] if mode == "test" else [97]
    return dataset

def get_fc100_dataset(path: str= "../../datasets/FC100/",
                        mode: str= "train") -> torch.utils.data.Dataset:
    
    transform = transforms.Compose(
        [transforms.ToTensor(),
         transforms.Resize((96,96), antialias=True),
         transforms.Normalize((0.5), (0.5))
        ])

    # transform = transforms.ToTensor()

    dataset = datasets.ImageFolder(path+f'/{mode}/',
                                        transform=transform)
    dataset.y = [60] if mode == "train" else [20] if mode == "test" else [20]
    return dataset

def check_folder_loader(dataset: torch.utils.data.Dataset, grid_split: int= 10, num_img: int= 30) -> None:
    label_mapping = {y: x for x, y in dataset.class_to_idx.items()}

    fraction = math.ceil(num_img/grid_split)
    width = grid_split if fraction != 0 else num_img
    height = fraction if  width == grid_split else 1

    figure = plt.figure(figsize=(width, height))
    for i, (img, label) in enumerate(dataset):
        if i==0: print(f"image.shape: {img.shape}")
        elif i>=num_img: break
        
        figure.add_subplot(height, width, i+1)
        plt.title(label_mapping[label], fontsize=4)
        plt.axis("off")
        plt.imshow(img[0].numpy(), cmap="gray")
        
def check_MetaDataset_loader(dataset: torch.utils.data.Dataset, grid_split: int= 10, num_img: int= 30) -> None:
    sample = dataset.sample()
    fraction = math.ceil(num_img/grid_split)
    width = grid_split if fraction != 0 else num_img
    height = fraction if  width == grid_split else 1

    figure = plt.figure(figsize=(width, height))
    for i, img in enumerate(sample[0]):
        if i==0: print(f"image.shape: {img.shape}")
        elif i>=num_img: break
        
        figure.add_subplot(height, width, i+1)
        plt.title(sample[1][i].numpy(), fontsize=4)
        plt.axis("off")
        plt.imshow(img[0].numpy(), cmap="gray")

def proto_train(num_ways: int, num_shot: int, get_dataset: Callable, experiment_name: str,
          autoencoder_path: str="../outputs/exported/resnet_autoencoder/autoencoder_withouthist.pt"):
    print(f"\n ================== [PrototypicalNetwork][{experiment_name}] {num_ways}-WAY {num_shot}-SHOT ================== \n")
    torch.cuda.empty_cache()

    model = PrototypicalNetwork(encoder= torch.hub.load('facebookresearch/dino:main', 'dino_vitb8'))
    output_dir = "../outputs/exported/"
    save_dir = f"{output_dir}/ViT/{experiment_name}-{num_ways}way{num_shot}shot15query/"
    create_folder(f"{output_dir}/ViT/")
    create_folder(save_dir)
    # best parameters lr=1e-4, epochs= 50, eval_step= 5, episode=1000, step_size=5,
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=5e-5,  # Lower learning rate for ViT
        betas=(0.9, 0.999),
        weight_decay=0.01,  # L2 regularization
        eps=1e-8
    )
    
    # Cosine learning rate scheduler with warmup
    num_training_steps = 5 * 1000
    num_warmup_steps = num_training_steps // 10  # 10% of total steps for warmup
    
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=num_warmup_steps,  # First restart
        T_mult=2,  # Double the restart interval after each restart
        eta_min=1e-6  # Minimum learning rate
    )
    loss = F.cross_entropy

    model.fit(get_dataset=get_dataset, epochs= 6, train_num_episode=1000, test_num_episode= 1000,
                train_way= num_ways, train_shot= num_shot, train_query= 15, test_way= num_ways, test_shot= num_shot, test_query= 15,
                eval_step= 1, early_stop= True, optimizer= optimizer, lr_scheduler=lr_scheduler, loss= loss,
                output_path=save_dir)

def proto_autoencoder_train(num_ways: int, num_shot: int, get_dataset: Callable, experiment_name: str,
          autoencoder_path: str="../outputs/exported/resnet_autoencoder/autoencoder_withouthist.pt"):
    print(f"\n ================== [PrototypicalAutoencoderNetwork][{experiment_name}] {num_ways}-WAY {num_shot}-SHOT ================== \n")
    torch.cuda.empty_cache()

    autoencoder = DinoV2Autoencoder(freeze_encoder=False)
    checkpoint = torch.load("../outputs/exported/vit_autoencoder/epoch_25.pth")
    autoencoder.decoder = checkpoint.decoder
    autoencoder.eval()


    model = PrototypicalAutoencoderNetwork(autoencoder= autoencoder,)
    output_dir = "../outputs/exported/"
    save_dir = f"{output_dir}/ViT-meta-task/{experiment_name}-{num_ways}way{num_shot}shot15query/"
    create_folder(f"{output_dir}/ViT-meta-task/")
    create_folder(save_dir)

     # best parameters lr=1e-4, epochs= 50, eval_step= 5, episode=1000, step_size=5,
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=5e-5,  # Lower learning rate for ViT
        betas=(0.9, 0.999),
        weight_decay=0.01,  # L2 regularization
        eps=1e-8
    )
    
    # Cosine learning rate scheduler with warmup
    num_training_steps = 5 * 1000
    num_warmup_steps = num_training_steps // 10  # 10% of total steps for warmup
    
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=num_warmup_steps,  # First restart
        T_mult=2,  # Double the restart interval after each restart
        eta_min=1e-6  # Minimum learning rate
    )
    loss = F.cross_entropy

    model.fit(get_dataset=get_dataset, epochs= 6, train_num_episode=1000, test_num_episode= 1000,
                train_way= num_ways, train_shot= num_shot, train_query= 15, test_way= num_ways, test_shot= num_shot, test_query= 15,
                eval_step= 1, early_stop= True, optimizer= optimizer, lr_scheduler=lr_scheduler, loss= loss,
                output_path=save_dir,
                autoencoder_lr=1e-8, autoencoder_weight_decay= 1e-8,
                )

if __name__ == "__main__":
    # %%
    proto_autoencoder_train(num_ways= 5, num_shot= 5, get_dataset= partial(get_mini_imagenet_dataset, path="../../datasets/mini_imagenet/"), experiment_name="mini-imagenet", autoencoder_path="")

    # from torchinfo import summary

    # # Create model instance
    # model = DinoV2Autoencoder()
    # model = model.to('cuda')
    # model.eval()
    # # Print model summary with adjusted column width
    # summary(model, input_size=(1, 3, 96, 96), 
    #         batch_size=1,
    #         device='cuda' if torch.cuda.is_available() else 'cpu',
    #         col_width=16,
    #         col_names=["input_size", "output_size", "num_params", "kernel_size", "mult_adds"])

    # proto_train(num_ways= 5, num_shot= 5, get_dataset= partial(get_mini_imagenet_dataset, path="../../datasets/mini_imagenet/"), experiment_name="mini-imagenet", autoencoder_path="")


