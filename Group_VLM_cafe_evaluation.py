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
import dataset_config as cfg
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
import pickle
from utils_eval import Load_GT_cafe, Evaluation_cafe, Predict_graph_cafe


parser = argparse.ArgumentParser(description='CLIP finetuning code', add_help=False)

#Dataset specification
parser.add_argument('--data_path', default=None, help='data path')
parser.add_argument('--dataset', default='Cafe_V', type=str, help='dataset name')
parser.add_argument('--data_size', default=None, type=float, help='data size')
parser.add_argument('--max_frame', default=70 , type=int, help='max_frame')


# Training parameters
parser.add_argument('--random_seed', default=777, type=int, help='random seed for reproduction')
parser.add_argument('--epochs', default=30, type=int, help='Max epochs')
parser.add_argument('--test_freq', default=2, type=int, help='print frequency')
parser.add_argument('--batch', default=16, type=int, help='Batch size')
parser.add_argument('--test_batch', default=300, type=int, help='Batch size')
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
parser.add_argument('--savepath', default="./result/", type=str, help='savepath')

#Evaluation
parser.add_argument('--SCORE_TH', default=0.6, type=float, help='threshold')
parser.add_argument('--LABEL_PROPAGATION_MAX_SIZE', default=6, type=int)
parser.add_argument('--LABEL_PROPAGATION_STEP', default=1e-1, type=float)
parser.add_argument('--LABEL_PROPAGATION_POOL', default='avg', type=str)
parser.add_argument('--LOUVAIN_LOOP_NUM', default=1, type=int)
parser.add_argument('--TH', default=0.6, type=float, help='threshold')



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
mode = "diabled")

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
        data_path_test = "./dataset/cafe_imglist/val/imag_path_twored.json"
    else:
        data_path = args.data_path
        data_path_test = args.data_path
elif args.dataset == "Cafe_P":
    train_list = ['1', '2', '3', '4', '9', '10', '11', '12', '17', '18', '19', '20', '21', '22', '23', '24']
    val_list = ['13', '14', '15', '16']
    test_list = ['5', '6', '7', '8']
    if args.data_path == None:
        data_path = "./dataset/cafe_imglist/train/imag_path_twored.json"
        data_path_test = "./dataset/cafe_imglist/val/imag_path_twored.json"
    else:
        data_path = args.data_path
        data_path_test = args.data_path

# device
device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"

root_path = cfg.cafe_save_path
id_path = os.path.join(root_path,"id_dict_cafe.json")


get_gt = Load_GT_cafe(root_path)
gt = get_gt(test_list, frame_wise=True)
gt_whole = get_gt(test_list, frame_wise=False)


# Load CLIP model and preprocessing functions
model, preprocess = clip.load(args.model, device=device, jit=False)

# Dataset
traj = get_person_traj_cafe(root_path)

val_dataset = Traj_Group_Dataset_cafe(
    data_path_test,traj, test_list, preprocess, "val", args.max_frame,  args.data_size, vp = args.vp, range_frame=args.range_frame)
g = torch.Generator()
g.manual_seed(args.random_seed)

val_dataloader = data.DataLoader(
    val_dataset, batch_size=args.test_batch, shuffle=False, num_workers=args.num_worker, worker_init_fn=seed_worker,
    generator=g,
)

dataloaders_dict = {"val": val_dataloader}

# Load the model
clipbert = CLIP_BERT(clip_model=model, bert_config=args, device=device).to(
    device
)
ckpt_path = args.ckpt
clipbert.load_state_dict(torch.load(ckpt_path, map_location=device))


# Make save_path
date = datetime.datetime.now()
print(args.savepath,args.project,args.exp,args.model)
save_path = os.path.join(
    args.savepath,
    args.dataset,
    args.model,
)
os.makedirs(save_path)

# training_loop
def training_loop(clipbert, save_path, dataloaders_dict):
    softmax = torch.nn.Softmax(dim=1)
    time_s = time.time()
    result_scene = {}
    clipbert.eval()
    for img, traj, pairs, seq_clip, labels, frame in tqdm(dataloaders_dict["val"]):
        with torch.no_grad():
            traj = traj.to(device)
            img = img.to(device)
            frame = frame.to(device)
            result = clipbert(img, traj, frame)
            pre = softmax(result)
            pairs = torch.stack([pairs[0], pairs[1]], dim=1)
            for i in range(pairs.shape[0]):
                scene_index = f"{seq_clip[i][0].item()}_{seq_clip[i][1].item()}"
                if not scene_index in result_scene:
                    result_scene[scene_index] = {}
                if not frame[i].item() in result_scene[scene_index]:
                    result_scene[scene_index][frame[i].item()] = {}
                result_scene[scene_index][frame[i].item()][
                    (pairs[i][0].item(), pairs[i][1].item())
                ] = [pre[i][1].item()]
    pre = Predict_graph_cafe(result_scene, args, id_path,seed=90)
    pre_louvain = pre.louvain_only()
    pickle.dump(result_scene,open(os.path.join(save_path,f"result.pkl"),"wb"))
    Evaluater = Evaluation_cafe(whole=False, alone=False, pre_dict=pre_louvain, GT_dict=gt)
    pre_d, rec_d, f1_d = Evaluater()

    whole = pre.clustering_framewise_scene_jrdb()
    Evaluater = Evaluation_cafe(whole=True, alone=False, pre_dict=whole, GT_dict=gt_whole)
    pre_s, rec_s, f1_s = Evaluater()
    time_e = time.time()
    print("total_time:",time_e-time_s)
    wandb.log({     "precision_static" : pre_s,
                    "recall_static" : rec_s,
                    "f1_static" : f1_s,
                    "precision_dynamic" : pre_d,
                    "recall_dynamic" : rec_d,
                    "f1_dynamic" : f1_d,
                    "total_time" : time_e-time_s})

training_loop(
    clipbert=clipbert,
    save_path=save_path,
    dataloaders_dict=dataloaders_dict,
)
