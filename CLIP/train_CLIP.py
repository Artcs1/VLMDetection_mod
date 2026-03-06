import numpy as np
import torch.optim as optim
import torch.nn as nn
import datetime
import torch
import clip
from PIL import Image
import os
from tqdm import tqdm
from timm.scheduler import CosineLRScheduler
import matplotlib.pyplot as plt
import pickle
import torch.utils.data as data
import json
from models import TextCLIP, ImageCLIP, create_logits, TextCLIP_origin
from utils import GroupDataset, GroupDataset_cafe
from sklearn.metrics import f1_score
import torch
import time
import wandb
from pprint import pprint
import argparse
import random

parser = argparse.ArgumentParser(description='CLIP finetuning code', add_help=False)

#Dataset specification
parser.add_argument('--dataset', default='JRDB', type=str, help='dataset name')
parser.add_argument('--data_path', default=None, help='data path')
parser.add_argument('--data_size', default=None, type=float, help='data size')


# Training parameters
parser.add_argument('--random_seed', default=777, type=int, help='random seed for reproduction')
parser.add_argument('--epochs', default=30, type=int, help='Max epochs')
parser.add_argument('--test_freq', default=1, type=int, help='print frequency')
parser.add_argument('--batch', default=64, type=int, help='Batch size')
parser.add_argument('--lr', default=2e-6, type=float, help='learning rate')
parser.add_argument('--weightdecay', default=0.5, type=float, help='weightdecay')
parser.add_argument('--lr_min', default=5e-8, type=float, help='lr_min')
parser.add_argument('--warmup_t', default=2, type=int, help='epoch warmup')
parser.add_argument('--warmup_lr_init', default=1e-8, type=float, help='warmup_lr_init')
parser.add_argument('--occlusion', action='store_false', help='using occlusion label')
parser.add_argument('--vp', default='two_circles', type=str, help='visual prompt type')


#Device
parser.add_argument('--device', default=0, type=int, help='GPU device')
parser.add_argument('--num_worker', default=32, type=int, help='worker num')

#Model
parser.add_argument('--model', default="ViT-L/14@336px", type=str, help='model clip')

#Save
parser.add_argument('--savepath', default="./ckpt/", type=str, help='savepath')

#Wandb
parser.add_argument('--project', default=None, type=str, help='project name')
parser.add_argument('--exp', default=None, type=str, help='exp name')
parser.add_argument('--note', default=None, help='exp note')

args = parser.parse_args()
    
#wandb
run = wandb.init(
project=args.project,
name = args.exp,
notes = args.note,
config=args,
save_code = True,
mode = "disabled")

#config_visualization
pprint(vars(args))

# Specify the paths for train and val datasets
if args.dataset == "PANDA":
    train_list = [
        "04_Primary_School",
        "05_Basketball_Court",
        "06_Xinzhongguan",
        "10_Huaqiangbei",
        "07_University_Campus",
        "08_Xili_Street_1",
        "09_Xili_Street_2",
        "02_OCT_Habour",
        "03_Xili_Crossroad",
    ]
    val_list = ["01_University_Canteen"]
    if args.data_path == None:
        data_path = "../dataset/panda_imglist/train/imag_path_twored.json"
    else:
        data_path = args.data_path

elif args.dataset == "JRDB":
    train_list = [
        "tressider-2019-03-16_0",
        "svl-meeting-gates-2-2019-04-08_1",
        "svl-meeting-gates-2-2019-04-08_0",
        "stlc-111-2019-04-19_0",
        "packard-poster-session-2019-03-20_2",
        "packard-poster-session-2019-03-20_1",
        "packard-poster-session-2019-03-20_0",
        "memorial-court-2019-03-16_0",
        "jordan-hall-2019-04-22_0",
        "huang-lane-2019-02-12_0",
        "huang-basement-2019-01-25_0",
        "hewlett-packard-intersection-2019-01-24_0",
        "gates-to-clark-2019-02-28_1",
        "gates-basement-elevators-2019-01-17_1",
        "gates-159-group-meeting-2019-04-03_0",
        "forbes-cafe-2019-01-22_0",
        "cubberly-auditorium-2019-04-22_0",
        "clark-center-intersection-2019-02-28_0",
        "clark-center-2019-02-28_0",
        "bytes-cafe-2019-02-07_0",
    ]
    val_list = [
        "clark-center-2019-02-28_1",
        "gates-ai-lab-2019-02-08_0",
        "huang-2-2019-01-25_0",
        "meyer-green-2019-03-16_0",
        "nvidia-aud-2019-04-18_0",
        "tressider-2019-03-16_1",
        "tressider-2019-04-26_2",
    ]
    if args.data_path == None:
        data_path = "../dataset/jrdb_imglist/train/imag_path_twored.json"
    else:
        data_path = args.data_path
        
elif args.dataset == "Cafe_V":
    train_list = ['1', '2', '5', '6', '9', '10', '13', '14', '17', '18', '21', '22']
    val_list = ['3', '7', '11', '15', '19', '23']
    test_list = ['4', '8', '12', '16', '20', '24']
    if args.data_path == None:
        data_path = "../dataset/cafe_imglist/train/imag_path_twored.json"
    else:
        data_path = args.data_path
        
elif args.dataset == "Cafe_P":
    train_list = ['1', '2', '3', '4', '9', '10', '11', '12', '17', '18', '19', '20', '21', '22', '23', '24']
    val_list = ['13', '14', '15', '16']
    test_list = ['5', '6', '7', '8']
    if args.data_path == None:
        data_path = "../dataset/cafe_imglist/train/imag_path_twored.json"
    else:
        data_path = args.data_path

# device
device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"

# prompt
if args.occlusion:
    text = clip.tokenize(["individual people", "a group of people", "occlusion"]).to(device)
else:
    text = clip.tokenize(["individual people", "a group of people"]).to(device)

# set random seed
random.seed(args.random_seed)
np.random.seed(args.random_seed)
torch.manual_seed(args.random_seed)
torch.cuda.manual_seed(args.random_seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms = True
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

# Load CLIP model and preprocessing functions
clip_model, preprocess = clip.load(args.model, device=device, jit=False)

# Dataset
if args.dataset == "Cafe_P" or args.dataset == "Cafe_V":
    train_dataset = GroupDataset_cafe(data_path, train_list, preprocess, "train", args.data_size, vp = args.vp)
    val_dataset = GroupDataset_cafe(data_path, val_list, preprocess, "val", vp = args.vp)

else:
    train_dataset = GroupDataset(data_path, train_list, preprocess, "train", args.data_size, args.occlusion)
    val_dataset = GroupDataset(data_path, val_list, preprocess, "val", occlusion = args.occlusion)
g = torch.Generator()
g.manual_seed(args.random_seed)

# DataLoader
train_dataloader = data.DataLoader(
    train_dataset, batch_size=args.batch, shuffle=True, num_workers=args.num_worker, worker_init_fn=seed_worker,
    generator=g,
)
val_dataloader = data.DataLoader(
    val_dataset, batch_size=args.batch, shuffle=False, num_workers=args.num_worker, worker_init_fn=seed_worker,
    generator=g,
)

dataloaders_dict = {"train": train_dataloader, "val": val_dataloader}

# Define models
model_image = ImageCLIP(clip_model).to(device)
model_text = TextCLIP_origin(clip_model).to(device)

# Optimizer & loss function
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(
    clip_model.parameters(),
    lr=args.lr,
    betas=(0.9, 0.98),
    eps=1e-6,
    weight_decay=args.weightdecay,
)
scheduler = CosineLRScheduler(
    optimizer,
    t_initial=args.epochs,
    lr_min=args.lr_min,
    warmup_t=args.warmup_t,
    warmup_lr_init=args.warmup_lr_init,
    warmup_prefix=True,
)

# Make save_path
date = datetime.datetime.now()
save_path = os.path.join(
    args.savepath,
    args.dataset,
    args.model,
)
os.makedirs(save_path)

def image_logger(dataloader):
    examples = []
    my_testiter = iter(dataloader)
    images, labels = next(my_testiter)
    for img in images[:5]:
        img = torch.permute(img,(1,2,0))
        img = img.detach().numpy().copy()
        img *= np.array([0.229,0.224,0.225])
        img += np.array([0.485,0.456,0.406])
        img *= 255
        img = img.astype(np.int32)
        examples.append(img)
    wandb.log({"input_example" : [wandb.Image(img) for img in examples]},commit=False)
    
image_logger(train_dataloader)


def train_model(
    model,
    model_image,
    model_text,
    dataloaders_dict,
    loss_fn,
    optimizer,
    num_epochs,
    scheduler,
    save_path,
    text,
):
    time_s = time.time()
    softmax = torch.nn.Softmax(dim=1)

    for epoch in range(0, num_epochs + 1):
        print("Epoch {}/{}".format(epoch, num_epochs))
        print("----------------")
        loss_dict = dict()
        for phase in ["train", "val"]:

            epoch_loss = 0.0
            num = 0.0
            count = 0.0
            y_true = []
            y_pred = []
                            
            for images, labels in tqdm(dataloaders_dict[phase]):
                optimizer.zero_grad()
                images = images.to(device)
                
                with torch.set_grad_enabled(phase == "train"):
                    image_embedding = model_image(images)
                    text_embedding = model_text(text)
                    logit_scale = model.logit_scale.exp()
                    out, _ = create_logits(image_embedding, text_embedding, logit_scale)
                    labels = labels.to(device)
                    loss = loss_fn(out, labels)
                    pre = softmax(out)
                    pre = torch.argmax(pre, dim=1)  
                    acc = torch.count_nonzero(pre == labels)  

                if phase == "train":
                    loss.backward()
                    optimizer.step()

                epoch_loss += loss.item()
                num += acc
                count += labels.shape[0]
                pre = list(pre.to('cpu').detach().numpy().copy())
                labels = list(labels.to('cpu').detach().numpy().copy())
                y_pred.append(pre)
                y_true .append(labels)

            scheduler.step(epoch + 1)
            if phase == "train":
                loss_dict["train"] = epoch_loss
            else:
                loss_dict["val"] = epoch_loss
                accuracy = num / count
                y_true_all = np.concatenate(y_true)
                y_pred_all = np.concatenate(y_pred)
                f1_weighted = f1_score(y_true_all, y_pred_all, average='weighted')

        torch.save(model.state_dict(), os.path.join(save_path, f"{epoch}.pt"))
        print(
            "TRAIN Loss: {:.4f} VAL Loss: {:.4f} ACC: {:.4f} F1: {:.4f}".format(
                loss_dict["train"] / len(dataloaders_dict["train"]),
                loss_dict["val"] / len(dataloaders_dict["val"]),
                accuracy,
                f1_weighted
            )
        )
        time_e = time.time()
        print("total_time:",time_e-time_s)
        wandb.log({"train loss" : loss_dict["train"] / len(dataloaders_dict["train"]),
                    "validation loss" : loss_dict["val"] / len(dataloaders_dict["val"]),
                    "accuracy" : accuracy,
                    "wighted_f1" : f1_weighted,
                    "total_time" : time_e-time_s})

train_model(
    clip_model,
    model_image,
    model_text,
    dataloaders_dict,
    loss_fn,
    optimizer,
    args.epochs,
    scheduler,
    save_path,
    text,
)
