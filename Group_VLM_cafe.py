import torch
import torch.nn as nn
from model.bert import BertModel
from einops import repeat
import os
import copy
from model.predata import jrdb_person_analysis, jrdb_group_analysis
import numpy as np
from tqdm import tqdm
import torch.utils
import torch.utils.data
import datetime
import json
import torch.utils.data as data
from PIL import Image
import clip
import pickle
from model.Group_VLM import CLIP_BERT
from utils import Traj_Group_Dataset_cafe, get_person_traj_cafe
import time
import wandb
from pprint import pprint
from sklearn.metrics import f1_score
import argparse
import random
import dataset_config as cfg


parser = argparse.ArgumentParser(description='CLIP finetuning code', add_help=False)

#Dataset specification
parser.add_argument('--data_path', default=None, help='data path')
parser.add_argument('--dataset', default='Cafe_V', type=str, help='dataset name')
parser.add_argument('--data_size', default=None, type=float, help='data size')
parser.add_argument('--max_frame', default=70 , type=int, help='max_frame')


# Training parameters
parser.add_argument('--random_seed', default=777, type=int, help='random seed for reproduction')
parser.add_argument('--epochs', default=30, type=int, help='Max epochs')
parser.add_argument('--test_freq', default=1, type=int, help='print frequency')
parser.add_argument('--batch', default=16, type=int, help='Batch size')
parser.add_argument('--lr', default=0.0001, type=float, help='learning rate')
parser.add_argument('--weightdecay', default=0.0005, type=float, help='weightdecay')
parser.add_argument('--fusion_type', default="Concat", type=str, help='fusion type')
parser.add_argument('--appearance', action='store_false', help='using appearance')
parser.add_argument('--trajectory', action='store_false', help='using trajectory')
parser.add_argument('--vp', default='two_circles', type=str, help='visual prompt type')
parser.add_argument('--range_frame', default=-1, type=int, help='input_frame_range')
parser.add_argument('--joint', default=None, type=str, help='JLstrategy')



#Model
parser.add_argument('--indim', default=10 , type=int, help='input dimension')
parser.add_argument('--temporal_hidden_dim1', default=128 , type=int, help='temporal_hidden_dim1')
parser.add_argument('--temporal_hidden_middle_dim1', default=64 , type=int, help='temporal_hidden_dim1')
parser.add_argument('--temporal_hidden_layernum1', default=2 , type=int, help='temporal_hidden_layernum1')
parser.add_argument('--max_position_embeddings', default=150 , type=int, help='max_position_embeddings')
parser.add_argument('--hidden_size', default=128 , type=int, help='temporal_hidden_dim1')
parser.add_argument('--hidden_dropout_prob', default=0.1 , type=float, help='hidden_dropout_prob')
parser.add_argument('--num_attention_heads', default=16 , type=int, help='num_attention_heads')
parser.add_argument('--attention_head_size', default=256 , type=int, help='attention_head_size')
parser.add_argument('--attention_probs_dropout_prob', default=0.1 , type=float, help='attention_probs_dropout_prob')
parser.add_argument('--intermediate_size', default=256 , type=int, help='intermediate_size')
parser.add_argument('--num_hidden_layers', default=24 , type=int, help='num_hidden_layers')
parser.add_argument('--scale_emb', default=True , type=bool, help='scale_emb')
parser.add_argument('--out_dim', default=2 , type=int, help='out_dim')
parser.add_argument('--clip_hidden_size', default=768 , type=int, help='clip_hidden_size')
parser.add_argument('--add_layer', default=True , type=bool, help='add_layer')
parser.add_argument('--textencoder', default=False , type=bool, help='textencoder')
parser.add_argument('--model', default="ViT-L/14@336px", type=str, help='model clip')
parser.add_argument('--ckpt', required= True, type=str, help='model path')

#Device
parser.add_argument('--device', default=0, type=int, help='GPU device')
parser.add_argument('--num_worker', default=32, type=int, help='worker num')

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

# Specify the paths for train and val datasets
if args.dataset == "Cafe_V":
    train_list = ['1', '2', '5', '6', '9', '10', '13', '14', '17', '18', '21', '22']
    val_list = ['3', '7', '11', '15', '19', '23']
    test_list = ['4', '8', '12', '16', '20', '24']
    if args.data_path == None:
        data_path = "./dataset/cafe_imglist/train/imag_path_twored.json"
    else:
        data_path = args.data_path
        
elif args.dataset == "Cafe_P":
    train_list = ['1', '2', '3', '4', '9', '10', '11', '12', '17', '18', '19', '20', '21', '22', '23', '24']
    val_list = ['13', '14', '15', '16']
    test_list = ['5', '6', '7', '8']
    if args.data_path == None:
        data_path = "./dataset/cafe_imglist/train/imag_path_twored.json"
    else:
        data_path = args.data_path

# device
device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"

# Load CLIP model and preprocessing functions
model, preprocess = clip.load(args.model, device=device, jit=False)
ckpt_path = args.ckpt
model.load_state_dict(torch.load(ckpt_path, map_location=device))

# Dataset

traj = get_person_traj_cafe(cfg.cafe_save_path)

train_dataset = Traj_Group_Dataset_cafe(
    data_path,traj, train_list, preprocess, "train", args.max_frame, args.data_size, vp = args.vp, range_frame=args.range_frame)
val_dataset = Traj_Group_Dataset_cafe(
    data_path,traj, val_list, preprocess, "val", args.max_frame, args.data_size, vp = args.vp, range_frame=args.range_frame)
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

# Load the model
clipbert = CLIP_BERT(clip_model=model, bert_config=args, device=device).to(
    device
)

# Optimizer & loss function
loss_fn = nn.CrossEntropyLoss()
if args.joint == "small":
    optimizer = torch.optim.SGD([{'params': clipbert.clip_model.parameters(), 'lr': 2e-7},
                {'params': clipbert.bert.parameters()},
                {'params': clipbert.fusion.parameters()}
            ],lr=args.lr)
else:
    optimizer = torch.optim.SGD(
            clipbert.parameters(),
            lr=args.lr,
        )

# Make save_path
date = datetime.datetime.now()
save_path = os.path.join(
    args.savepath,
    args.dataset,
    args.model,
)
os.makedirs(save_path)

def image_traj_logger(dataloader):
    examples_img = []
    examples_traj = []
    my_testiter = iter(dataloader)
    red = red = np.array([255, 0, 0])
    blue = np.array([0, 0, 255])
    images, traj, pairs, seq_clip, labels, frame = next(my_testiter)
    for img in images[:5]:
        img = torch.permute(img,(1,2,0))
        img = img.detach().numpy().copy()
        img *= np.array([0.229,0.224,0.225])
        img += np.array([0.485,0.456,0.406])
        img *= 255
        img = img.astype(np.int32)
        examples_img.append(img)
    for t in traj[:5]:
        traj_vis = np.full((1080, 1920, 3), 255)
        for frame in range(t.shape[1]):
            x11 = t[0][frame].item() * 1920
            y11 = t[1][frame].item() * 1080
            x12 = t[2][frame].item() * 1920
            y12 = t[3][frame].item() * 1080
            x21 = t[5][frame].item() * 1920
            y21 = t[6][frame].item() * 1080
            x22 = t[7][frame].item() * 1920
            y22 = t[8][frame].item() * 1080
            
            if [x11,y11,x12,y12] != [0,0,0,0]:
                center_y = int((y11 + y12) / 2)
                center_x = int((x11 + x12) / 2)
                traj_vis[center_y:center_y+10, center_x : center_x+10] = red
                
            if [x21,y21,x22,y22] != [0,0,0,0]:
                center_y = int((y21 + y22) / 2)
                center_x = int((x21 + x22) / 2)
                traj_vis[center_y:center_y+10, center_x : center_x+10] = red
        traj_vis = traj_vis.astype(np.int32)
        examples_traj.append(traj_vis)
        
    wandb.log({"input_example_img" : [wandb.Image(img) for img in examples_img]},commit=False)
    wandb.log({"input_example_traj" : [wandb.Image(traj) for traj in examples_traj]},commit=False)
    
image_traj_logger(train_dataloader)

# training_loop
def training_loop(n_epochs, optimizer, clipbert, loss_fn, save_path, dataloaders_dict):
    time_s = time.time()
    softmax = torch.nn.Softmax(dim=1)
    for epoch in range(0,n_epochs+1):
        print("Epoch {}/{}".format(epoch, n_epochs))
        print("----------------")
        loss_dict = dict()
        for phase in ["train", "val"]:
            epoch_loss = 0.0
            num = 0.0
            count = 0.0
            y_true = []
            y_pred = []
            
            for img, traj, pairs, seq_clip, labels, frame in tqdm(dataloaders_dict[phase]):
                optimizer.zero_grad()
                traj = traj.to(device)
                labels = labels.to(device)
                img = img.to(device)
                frame = frame.to(device)
                
                with torch.set_grad_enabled(phase == "train"):
                    result = clipbert(img, traj, frame)
                    loss = loss_fn(result, labels)
                    pre = softmax(result)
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
        
            if phase == "train":
                loss_dict["train"] = epoch_loss
            else:
                loss_dict["val"] = epoch_loss
                accuracy = num / count
                y_true_all = np.concatenate(y_true)
                y_pred_all = np.concatenate(y_pred)
                f1_weighted = f1_score(y_true_all, y_pred_all, average='weighted')
        torch.save(
            clipbert.state_dict(),
            os.path.join(save_path, "{}.pt".format(epoch)),
        )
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

training_loop(
    n_epochs=30,
    optimizer=optimizer,
    clipbert=clipbert,
    loss_fn=loss_fn,
    save_path=save_path,
    dataloaders_dict=dataloaders_dict,
)