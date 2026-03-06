# ライブラリの読み込み
from __future__ import print_function
from __future__ import division
from __future__ import absolute_import
import pickle
from utils_eval import Load_GT_cafe, Evaluation_cafe, Predict_graph_cafe, Load_GT, Predict_graph, Evaluation
import time
import argparse
import os
from pprint import pprint
import dataset_config as cfg
import json


parser = argparse.ArgumentParser(description='clustering') 

parser.add_argument('--result',required=True, type=str,help='pkl')
parser.add_argument('--dataset', default='Cafe_V', type=str, help='dataset name')
parser.add_argument('--mode', default='louvain', type=str, help='dataset name')

#Evaluation
parser.add_argument('--SCORE_TH', default=0.9, type=float, help='threshold')
parser.add_argument('--LABEL_PROPAGATION_MAX_SIZE', default=6, type=int)
parser.add_argument('--LABEL_PROPAGATION_STEP', default=1e-1, type=float)
parser.add_argument('--LABEL_PROPAGATION_POOL', default='avg', type=str)
parser.add_argument('--LOUVAIN_LOOP_NUM', default=1, type=int)
parser.add_argument('--TH', default=0.9, type=float, help='threshold')

args = parser.parse_args()    

#config_visualization
pprint(vars(args))

if args.dataset == "Cafe_V":
    train_list = ['1', '2', '5', '6', '9', '10', '13', '14', '17', '18', '21', '22']
    val_list = ['3', '7', '11', '15', '19', '23']
    test_list = ['4', '8', '12', '16', '20', '24']
        
elif args.dataset == "Cafe_P":
    train_list = ['1', '2', '3', '4', '9', '10', '11', '12', '17', '18', '19', '20', '21', '22', '23', '24']
    val_list = ['13', '14', '15', '16']
    test_list = ['5', '6', '7', '8']

if args.dataset == "PANDA":
    group_path = "./dataset/panda_annotation/grouping_annotation_train"
    group_path_framewise = ""
    test_list = ["01_University_Canteen"]
    id_path = "./dataset/id_panda/id_dict_val_panda.json"


elif args.dataset == "JRDB":
    group_path = "./dataset/jrdb_annotation/grouping_annotation_train"
    group_path_framewise = (
        "./dataset/jrdb_annotation/grouping_annotation_train_framewise"
    )
    test_list = [
        "clark-center-2019-02-28_1",
        "gates-ai-lab-2019-02-08_0",
        "huang-2-2019-01-25_0",
        "meyer-green-2019-03-16_0",
        "nvidia-aud-2019-04-18_0",
        "tressider-2019-03-16_1",
        "tressider-2019-04-26_2",
    ]
    id_path = "./dataset/id_jrdb/id_dict_val_jrdb.json"


if args.dataset == "Cafe_V" or args.dataset == "Cafe_P":
    # GT
    root_path = cfg.cafe_save_path
    id_path = os.path.join(root_path,"id_dict_cafe.json")
    
    get_gt = Load_GT_cafe(root_path)
    gt = get_gt(test_list, frame_wise=True)
    gt_whole = get_gt(test_list, frame_wise=False)

    result = args.result
    result = pickle.load(open(result, "rb"))
    time_s = time.time()
    pre = Predict_graph_cafe(result, args, id_path,seed=90)
    pre_louvain = pre.clustering(args.mode)

    time_e = time.time()
    print("inference_time:", time_e-time_s)
    Evaluater = Evaluation_cafe(whole=False, alone=False, pre_dict=pre_louvain, GT_dict=gt)
    pre_d, rec_d, f1_d = Evaluater()

    whole = pre.clustering_framewise_scene_jrdb()
    Evaluater = Evaluation_cafe(whole=True, alone=False, pre_dict=whole, GT_dict=gt_whole)
    pre_s, rec_s, f1_s = Evaluater()

elif args.dataset == "JRDB":
    get_gt = Load_GT(group_path_framewise, group_path, id_path)
    gt = get_gt(test_list, frame_wise=True)
    gt_whole = get_gt(test_list, frame_wise=False)
    
    result = args.result
    result = pickle.load(open(result, "rb"))
    time_s = time.time()
    pre = Predict_graph(result, args, id_path,seed=90)
    pre_louvain = pre.louvain_only()
    time_e = time.time()
    print("inference_time:", time_e-time_s)

    Evaluater = Evaluation(whole=False, alone=True, pre_dict=pre_louvain, GT_dict=gt)
    Evaluater()

    whole = pre.clustering_framewise_scene_jrdb()
    Evaluater = Evaluation(whole=True, alone=True, pre_dict=whole, GT_dict=gt_whole)
    Evaluater()
    
elif args.dataset == "PANDA":
    get_gt = Load_GT(group_path_framewise, group_path, id_path)
    gt_whole = get_gt(test_list, frame_wise=False)

    result = args.result
    result = pickle.load(open(result, "rb"))

    time_s = time.time()
    pre = Predict_graph(result, args, id_path,seed=90)
    pre_louvain = pre.louvain_only()
    time_e = time.time()
    print("inference_time:", time_e-time_s)
    whole = pre.clustering_framewise_scene()

    Evaluater = Evaluation(whole=True, alone=False, pre_dict=whole, GT_dict=gt_whole)
    Evaluater()
