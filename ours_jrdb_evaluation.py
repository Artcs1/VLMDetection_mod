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

parser = argparse.ArgumentParser(description="Evaluate prediction pickle file")
parser.add_argument("--det", type=str, required=True, help="Path to the detected pickle file")
parser.add_argument("--gt", type=str, required=True, help="Path to the GT pickle file")
args = parser.parse_args()

with open(args.det, "rb") as f:
    pred = pickle.load(f)

with open(args.gt, "rb") as f:
    gt = pickle.load(f)

#print(gt[65])



Evaluater = Evaluation(whole=False, alone=False, pre_dict=pred, GT_dict=gt)
pre_d, rec_d, f1_d = Evaluater()

print(pre_d)
print(rec_d)
print(f1_d)

