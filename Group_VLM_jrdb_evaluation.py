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
from utils import Get_preson_traj_group, Traj_Group_Dataset
from sklearn.metrics import f1_score
import time
import wandb
from pprint import pprint
import argparse
import random
import pickle
from utils_eval import Load_GT, Evaluation, Predict_graph


parser = argparse.ArgumentParser(description='CLIP finetuning code', add_help=False)

#Dataset specification
parser.add_argument('--data_path', default=None, help='data path')
parser.add_argument('--max_frame', default=150 , type=int, help='max_frame')
parser.add_argument('--data_size', default=None, type=float, help='data size')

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
parser.add_argument('--scale_emb', action='store_false', help='scale_emb')
parser.add_argument('--out_dim', default=2 , type=int, help='out_dim')
parser.add_argument('--clip_hidden_size', default=768 , type=int, help='clip_hidden_size')
parser.add_argument('--add_layer',action='store_false', help='add_layer')
parser.add_argument('--textencoder', action='store_true', help='textencoder')
parser.add_argument('--model', default="ViT-L/14@336px", type=str, help='model clip')
parser.add_argument('--ckpt', required= True, type=str, help='model path')

#Device
parser.add_argument('--device', default=0, type=int, help='GPU device')
parser.add_argument('--num_worker', default=32, type=int, help='worker num')

#Save
parser.add_argument('--savepath', default="./result/", type=str, help='savepath')

#Evaluation
parser.add_argument('--SCORE_TH', default=0.9, type=float, help='threshold')
parser.add_argument('--LABEL_PROPAGATION_MAX_SIZE', default=6, type=int)
parser.add_argument('--LABEL_PROPAGATION_STEP', default=1e-1, type=float)
parser.add_argument('--LABEL_PROPAGATION_POOL', default='avg', type=str)
parser.add_argument('--LOUVAIN_LOOP_NUM', default=1, type=int)
parser.add_argument('--TH', default=0.9, type=float, help='threshold')


#Wandb
parser.add_argument('--project', default=None, type=str, help='project name')
parser.add_argument('--exp', default=None, type=str, help='exp name')
parser.add_argument('--note', default=None, help='exp note')

args = parser.parse_args()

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

# device
device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"

# Specify the paths for train and val datasets
#train_list = [
#    "tressider-2019-03-16_0",
#    "svl-meeting-gates-2-2019-04-08_1",
#    "svl-meeting-gates-2-2019-04-08_0",
#    "stlc-111-2019-04-19_0",
#    "packard-poster-session-2019-03-20_2",
#    "packard-poster-session-2019-03-20_1",
#    "packard-poster-session-2019-03-20_0",
#    "memorial-court-2019-03-16_0",
#    "jordan-hall-2019-04-22_0",
#    "huang-lane-2019-02-12_0",
#    "huang-basement-2019-01-25_0",
#    "hewlett-packard-intersection-2019-01-24_0",
#    "gates-to-clark-2019-02-28_1",
#    "gates-basement-elevators-2019-01-17_1",
#    "gates-159-group-meeting-2019-04-03_0",
#    "forbes-cafe-2019-01-22_0",
#    "cubberly-auditorium-2019-04-22_0",
#    "clark-center-intersection-2019-02-28_0",
#    "clark-center-2019-02-28_0",
#    "bytes-cafe-2019-02-07_0",
#]
#val_list = [
#    "clark-center-2019-02-28_1",
#    "gates-ai-lab-2019-02-08_0",
#    "huang-2-2019-01-25_0",
#    "meyer-green-2019-03-16_0",
#    "nvidia-aud-2019-04-18_0",
#    "tressider-2019-03-16_1",
#    "tressider-2019-04-26_2",
#]
#

train_list = [
    "cubberly-auditorium-2019-04-22_1",
    "gates-basement-elevators-2019-01-17_0",
    "huang-2-2019-01-25_1",
    "nvidia-aud-2019-01-25_0",
    "serra-street-2019-01-30_0",
    "tressider-2019-04-26_1",
    "discovery-walk-2019-02-28_0",
    "gates-foyer-2019-01-17_0",
    "huang-intersection-2019-01-22_0",
    "nvidia-aud-2019-04-18_1",
    "stlc-111-2019-04-19_1",
    "tressider-2019-04-26_3",
    "discovery-walk-2019-02-28_1",
    "gates-to-clark-2019-02-28_0",
    "indoor-coupa-cafe-2019-02-06_0",
    "nvidia-aud-2019-04-18_2",
    "stlc-111-2019-04-19_2",
    "food-trucks-2019-02-12_0",
    "hewlett-class-2019-01-23_0",
    "lomita-serra-intersection-2019-01-30_0",
    "outdoor-coupa-cafe-2019-02-06_0",
    "tressider-2019-03-16_2",
    "gates-ai-lab-2019-04-17_0",
    "hewlett-class-2019-01-23_1",
    "meyer-green-2019-03-16_1",
    "quarry-road-2019-02-28_0",
    "tressider-2019-04-26_0",
]

val_list = [
    "cubberly-auditorium-2019-04-22_1",
    "gates-basement-elevators-2019-01-17_0",
    "huang-2-2019-01-25_1",
    "nvidia-aud-2019-01-25_0",
    "serra-street-2019-01-30_0",
    "tressider-2019-04-26_1",
    "discovery-walk-2019-02-28_0",
    "gates-foyer-2019-01-17_0",
    "huang-intersection-2019-01-22_0",
    "nvidia-aud-2019-04-18_1",
    "stlc-111-2019-04-19_1",
    "tressider-2019-04-26_3",
    "discovery-walk-2019-02-28_1",
    "gates-to-clark-2019-02-28_0",
    "indoor-coupa-cafe-2019-02-06_0",
    "nvidia-aud-2019-04-18_2",
    "stlc-111-2019-04-19_2",
    "food-trucks-2019-02-12_0",
    "hewlett-class-2019-01-23_0",
    "lomita-serra-intersection-2019-01-30_0",
    "outdoor-coupa-cafe-2019-02-06_0",
    "tressider-2019-03-16_2",
    "gates-ai-lab-2019-04-17_0",
    "hewlett-class-2019-01-23_1",
    "meyer-green-2019-03-16_1",
    "quarry-road-2019-02-28_0",
    "tressider-2019-04-26_0",
]

if args.data_path == None:
    data_path = "./dataset/jrdb_imglist/train/imag_path_twored.json"
    data_path_test = "./dataset/jrdb_imglist/val/imag_path_val_2.json"
else:
    data_path = args.data_path
    data_path_test = args.data_path

        
READ_DATA_PATH_PERSON = "./dataset/jrdb_annotation/video_annos"
READ_DATA_PATH_GROUP = "./dataset/jrdb_annotation/grouping_annotation_train"
framewise_group_path = "./dataset/jrdb_annotation/grouping_annotation_train_framewise"

id_path = "./dataset/id_jrdb/id_dict_val_jrdb.json"
group_path_framewise = "./dataset/jrdb_annotation/grouping_annotation_train_framewise"
group_path = "./dataset/jrdb_annotation/grouping_annotation_train"


get_gt = Load_GT(group_path_framewise, group_path, id_path)
gt = get_gt(val_list, frame_wise=True)
gt_whole = get_gt(val_list, frame_wise=False)

print(gt_whole)

#print(get_gt)
#input()

#print(gt)
#print(gt[0])
#input()

#print(gt_whole)

#input()



# Retrieve trajectory information
get_traj = Get_preson_traj_group(READ_DATA_PATH_PERSON, READ_DATA_PATH_GROUP)
traj_set = get_traj(train_list, val_list)

# Load CLIP model and preprocessing functions
model, preprocess = clip.load(args.model, device=device, jit=False)

# Dataset
val_dataset = Traj_Group_Dataset(
    data_path_test, traj_set, val_list, "val", max_frame=args.max_frame, preprocess=preprocess
)
g = torch.Generator()
g.manual_seed(args.random_seed)

val_dataloader = data.DataLoader(
    val_dataset, batch_size=args.batch, shuffle=False, num_workers=args.num_worker, worker_init_fn=seed_worker,
    generator=g,
)
# dataloader_dict
dataloaders_dict = {"val": val_dataloader}

# Load the model
clipbert = CLIP_BERT(clip_model=model, bert_config=args, device=device).to(
    device
)
ckpt_path = args.ckpt
clipbert.load_state_dict(torch.load(ckpt_path, map_location=device))


# Make save_path
date = datetime.datetime.now()
save_path = os.path.join(
    args.savepath,
    "JRDB",
    args.model,
)
os.makedirs(save_path)

def image_traj_logger(dataloader):
    examples_img = []
    examples_traj = []
    my_testiter = iter(dataloader)
    red = red = np.array([255, 0, 0])
    blue = np.array([0, 0, 255])
    images, traj, pairs, scene_index, frame, labels = next(my_testiter)
    for img in images[:5]:
        img = torch.permute(img,(1,2,0))
        img = img.detach().numpy().copy()
        img *= np.array([0.229,0.224,0.225])
        img += np.array([0.485,0.456,0.406])
        img *= 255
        img = img.astype(np.int32)
        examples_img.append(img)
    for t in traj[:5]:
        traj_vis = np.full((480, 3760, 3), 255)
        for frame in range(t.shape[1]):
            y11 = t[0][frame].item() * 480
            x11 = t[1][frame].item() * 3760
            y12 = t[2][frame].item() * 480
            x12 = t[3][frame].item() * 3760
            y21 = t[5][frame].item() * 480
            x21 = t[6][frame].item() * 3760
            y22 = t[7][frame].item() * 480
            x22 = t[8][frame].item() * 3760
            
            if [x11,y11,x12,y12] != [0,0,0,0]:
                center_y = int((y11 + y12) / 2)
                center_x = int((x11 + x12) / 2)
                traj_vis[center_y:center_y+10, center_x : center_x+10] = red
                
            if [x21,y21,x22,y22] != [0,0,0,0]:
                center_y = int((y21 + y22) / 2)
                center_x = int((x21 + x22) / 2)
                traj_vis[center_y:center_y+10, center_x : center_x+10] = blue
        traj_vis = traj_vis.astype(np.int32)
        examples_traj.append(traj_vis)
        
    wandb.log({"input_example_img" : [wandb.Image(img) for img in examples_img]},commit=False)
    wandb.log({"input_example_traj" : [wandb.Image(traj) for traj in examples_traj]},commit=False)
    
# training_loop
def training_loop(clipbert, save_path, dataloaders_dict):
    softmax = torch.nn.Softmax(dim=1)
    time_s = time.time()
    result_scene = {}
    clipbert.eval()
    for img, traj, pairs, scene_index, frame, labels in tqdm(dataloaders_dict["val"]):
        with torch.no_grad():
            traj = traj.to(device)
            img = img.to(device)
            frame = frame.to(device)
            result = clipbert(img, traj, frame)
            pre = softmax(result)
            pairs = torch.stack([pairs[0], pairs[1]], dim=1)
            for i in range(pairs.shape[0]):
                if not scene_index[i].item() in result_scene:
                    result_scene[scene_index[i].item()] = {}
                if not frame[i].item() in result_scene[scene_index[i].item()]:
                    result_scene[scene_index[i].item()][frame[i].item()] = {}
                result_scene[scene_index[i].item()][frame[i].item()][
                    (pairs[i][0].item(), pairs[i][1].item())
                ] = [pre[i][1].item()]
    pre = Predict_graph(result_scene, args, id_path,seed=90)
    pre_louvain = pre.louvain_only()
    pickle.dump(result_scene,open(os.path.join(save_path,f"result.pkl"),"wb"))

    #print(pre_louvain)
    #print(gt)

    Evaluater = Evaluation(whole=False, alone=False, pre_dict=pre_louvain, GT_dict=gt)
    pre_d, rec_d, f1_d = Evaluater()

    Evaluater = Evaluation(whole=False, alone=True, pre_dict=pre_louvain, GT_dict=gt)
    pre_d, rec_d, f1_d = Evaluater()

    whole = pre.clustering_framewise_scene_jrdb()
    Evaluater = Evaluation(whole=True, alone=False, pre_dict=whole, GT_dict=gt_whole)
    pre_s, rec_s, f1_s = Evaluater()

    whole = pre.clustering_framewise_scene_jrdb()
    Evaluater = Evaluation(whole=True, alone=True, pre_dict=whole, GT_dict=gt_whole)
    pre_s, rec_s, f1_s = Evaluater()

    time_e = time.time()
    print("total_time:",time_e-time_s)
    wandb.log({
                "precision_static" : pre_s,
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
