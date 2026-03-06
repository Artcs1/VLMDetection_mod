import json
from PIL import Image
import os
import os.path
import numpy as np
import cv2
from tqdm import tqdm
from numpy import random
import matplotlib.pyplot as plt
import random
import dataset_config

random.seed(123)

img_path = "./dataset/JRDB/images/image_stitched_key/"
ann_path = "./dataset/jrdb_annotation/video_annos/"
save_path = os.path.join(dataset_config.jrdb_save_path, "train_twored/")

#ann_list = [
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
#    "clark-center-2019-02-28_1",
#    "gates-ai-lab-2019-02-08_0",
#    "huang-2-2019-01-25_0",
#    "meyer-green-2019-03-16_0",
#    "nvidia-aud-2019-04-18_0",
#    "tressider-2019-03-16_1",
#    "tressider-2019-04-26_2",
#]
#

ann_list = [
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


def get_same_group(data, fmid, target):
    """Function to find individuals in the same group"""
    res = []
    info = data[fmid]
    for i, ps in enumerate(info["info"]):
        if ps["id"] != target["id"]:
            if ps["cluster_ID"] == target["cluster_ID"]:
                res.append(i)
    return res


def get_negative_sample(all_pos, same_group, ps_num, neg_num, kouho=None):
    """Function to extract individuals near the target"""
    res = []
    dis = {}
    target_y = abs(all_pos[ps_num][1] + all_pos[ps_num][3]) / 2
    target_x = abs(all_pos[ps_num][0] + all_pos[ps_num][2]) / 2
    for i, ps in enumerate(all_pos):
        if i == ps_num:
            continue
        if i in same_group:
            continue
        x = abs(ps[0] + ps[2]) / 2
        y = abs(ps[1] + ps[3]) / 2
        distance = (target_x - x) ** 2 + (target_y - y) ** 2
        dis[i] = distance
    # dis = sorted(dis.items(), reverse=True)
    dis = sorted(dis.items(), key=lambda x: x[1])
    if kouho != None:
        for key, val in dis[:kouho]:
            res.append(key)
        random.shuffle(res)
        res = res[:neg_num]
    else:
        for key, val in dis[:neg_num]:
            res.append(key)
    return res


def get_all_pos(data, fmid, height, width):
    """Function to get the location"""
    res = []
    info = data[fmid]
    for i, ps in enumerate(info["info"]):
        tl_y = max(int(ps["rect"]["tl"]["y"] * height), 0)
        tl_x = max(int(ps["rect"]["tl"]["x"] * width), 0)
        br_y = min(int(ps["rect"]["br"]["y"] * height), height)
        br_x = min(int(ps["rect"]["br"]["x"] * width), width)
        res.append((tl_x, tl_y, br_x, br_y))
    return res


def get_all_pos(data, fmid, height, width):
    """Function to get the location"""
    res = []
    info = data[fmid]
    for i, ps in enumerate(info["info"]):
        tl_y = max(int(ps["rect"]["tl"]["y"] * height), 0)
        tl_x = max(int(ps["rect"]["tl"]["x"] * width), 0)
        br_y = min(int(ps["rect"]["br"]["y"] * height), height)
        br_x = min(int(ps["rect"]["br"]["x"] * width), width)
        res.append((tl_x, tl_y, br_x, br_y))
    return res


def get_all_occ_state(data, fmid):
    """Function to retrieve the occlusion status of each individual"""
    res = []
    info = data[fmid]
    for i, ps in enumerate(info["info"]):
        occ_state = ps["occlusion"]
        if occ_state == "Fully_occluded":
            occ = 1
        else:
            occ = 0
        res.append(occ)
    return res


import torch
from PIL import Image


def rectangule(x1, x2, y1, y2, height, width):
    """Adjust the crop area to be as close to square as possible"""
    X = abs(x1 - x2)
    Y = abs(y1 - y2)
    if X > Y:
        sa = (X - Y) // 2
        if y1 - sa > 0 and y2 + sa < height:
            y1 -= sa
            y2 += sa
        elif y1 - sa <= 0 and y2 + sa + abs(y1 - sa) < height:
            y2 = y2 + sa + abs(y1 - sa)
            y1 = 1
        elif y1 - sa - abs(y2 + sa - height) > 0 and y2 + sa >= height:
            y1 = y1 - sa - abs(y2 + sa - height)
            y2 = height
    elif Y > X:
        sa = (Y - X) // 2
        if x1 - sa > 0 and x2 + sa < width:
            x1 -= sa
            x2 += sa
        elif x1 - sa <= 0 and x2 + sa + abs(x1 - sa) < width:
            x2 = x2 + sa + abs(x1 - sa)
            x1 = 1
        elif x1 - sa - abs(x2 + sa - width) > 0 and x2 + sa >= width:
            x1 = x1 - sa - abs(x2 + sa - width)
            x2 = width
    extend = np.array([np.abs(y1), np.abs(x1), np.abs(height - y2), np.abs(width - x2)])
    min_extend = np.min(extend)
    return y1 - min_extend, y2 + min_extend, x1 - min_extend, x2 + min_extend


def red_circle(pos, img, sin, cos):
    """Function to draw redcircle"""
    center_y = (pos[3] + pos[1]) / 2
    center_x = (pos[2] + pos[0]) / 2
    r_x = (pos[2] - pos[0]) / 2
    r_y = (pos[3] - pos[1]) / 2
    pos_sin = (r_y * sin + center_y).astype(int)
    pos_cos = (r_x * cos + center_x).astype(int)
    red = np.array([0, 0, 255])
    side_1 = img.shape[0]
    side_2 = img.shape[1]
    for i in range(len(cos)):
        if pos_sin[i] > 0 and pos_sin[i] < 478 and pos_cos[i] > 0 and pos_cos[i] < 3758:
            img[pos_sin[i] : pos_sin[i] + 2, pos_cos[i] : pos_cos[i] + 2] = red
    return img


def red_circle_(pos, img, sin, cos, height, width):
    """Function to draw redcircle"""
    center_y = (pos[3] + pos[1]) / 2
    center_x = (pos[2] + pos[0]) / 2
    r_x = (pos[2] - pos[0]) / 2
    r_y = (pos[3] - pos[1]) / 2
    pos_sin = (r_y * sin + center_y).astype(int)
    pos_cos = (r_x * cos + center_x).astype(int)
    red = np.array([0, 0, 255])
    if r_x > r_y:  
        circle_thin = int(height * 0.03)
    else:
        circle_thin = int(height * 0.03)
    for i in range(len(cos)):
        if (
            pos_sin[i] > 0
            and pos_sin[i] < height - circle_thin
            and pos_cos[i] > 0
            and pos_cos[i] < width - circle_thin
        ):
            img[
                pos_sin[i] : pos_sin[i] + circle_thin,
                pos_cos[i] : pos_cos[i] + circle_thin,
            ] = red
    return img


def red_circle(pos, img, sin, cos):
    """Function to draw redcircle"""
    center_y = (pos[3] + pos[1]) / 2
    center_x = (pos[2] + pos[0]) / 2
    r_x = (pos[2] - pos[0]) / 2
    r_y = (pos[3] - pos[1]) / 2
    pos_sin = (r_y * sin + center_y).astype(int)
    pos_cos = (r_x * cos + center_x).astype(int)
    red = np.array([0, 0, 255])
    side_1 = img.shape[0]
    side_2 = img.shape[1]
    for i in range(len(cos)):
        if pos_sin[i] > 0 and pos_sin[i] < 478 and pos_cos[i] > 0 and pos_cos[i] < 3758:
            img[pos_sin[i] : pos_sin[i] + 2, pos_cos[i] : pos_cos[i] + 2] = red
    return img


path_dic = {}
postive = 0
negative = 0
degree = np.arange(0, 360, 0.1)
cos = np.cos(np.radians(degree))
sin = np.sin(np.radians(degree))
for i in tqdm(range(0, len(ann_list))):
    path_dic[ann_list[i]] = []
    img_path1 = img_path + ann_list[i]
    img_list = sorted(os.listdir(img_path1))  # the imgs in the sequence
    store_path = save_path + ann_list[i]
    if not os.path.isdir(store_path):
        os.makedirs(store_path)
    height = 480
    width = 3760
    ann_tracks = ann_path + "/" + ann_list[i] + "/tracks_new_for_clip_occ.json"
    with open(ann_tracks, "r", encoding="UTF-8") as load_f:
        data = json.load(load_f)
        for fmid, info in tqdm(enumerate(data)):
            cropped_pairs = []
            img_name = img_list[fmid]
            tmp1 = img_name.split("_")
            img_pt = os.path.join(img_path1, img_name)
            all_pos = get_all_pos(data, fmid, height, width)
            all_occ = get_all_occ_state(data, fmid)
            for ps_num, ps in enumerate(info["info"]):
                same_group = get_same_group(data, fmid, ps)
                neg_samples = get_negative_sample(
                    all_pos, same_group, ps_num, neg_num=1
                )
                # print(neg_samples,same_group)
                target_pos = all_pos[ps_num]
                PS_ID = ps["id"]
                if len(same_group) != 0:
                    for person in same_group:
                        pair = [ps_num, person]
                        pair.sort()
                        person_pos = all_pos[person]
                        if pair in cropped_pairs:
                            continue
                        else:
                            cropped_pairs.append(pair)
                        PERSON_ID = info["info"][person]["id"]
                        if all_occ[ps_num] == 1 or all_occ[person] == 1:
                            label = 2
                        else:
                            label = 1
                        path_dic[ann_list[i]].append(
                            f"{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{PS_ID}_{PERSON_ID}_{1}.jpg"
                        )
                        postive += 1
                if len(neg_samples) != 0:
                    for person in neg_samples:
                        pair = [ps_num, person]
                        pair.sort()
                        person_pos = all_pos[person]
                        if pair in cropped_pairs:
                            continue
                        else:
                            cropped_pairs.append(pair)
                        PERSON_ID = info["info"][person]["id"]
                        if all_occ[ps_num] == 1 or all_occ[person] == 1:
                            label = 2
                        else:
                            label = 0
                        path_dic[ann_list[i]].append(
                            f"{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{PS_ID}_{PERSON_ID}_{0}.jpg"
                        )
                        negative += 1
# print(negative)
# print(postive)
if not os.path.isdir("./dataset/jrdb_imglist/train/"):
    os.makedirs("./dataset/jrdb_imglist/train/")
with open("./dataset/jrdb_imglist/train/imag_path_twored.json", "w") as f:
    json.dump(path_dic, f, indent=2)

degree = np.arange(0, 360, 0.1)
cos = np.cos(np.radians(degree))
sin = np.sin(np.radians(degree))
for i in tqdm(range(0, len(ann_list))):
    img_path1 = img_path + ann_list[i]
    img_list = sorted(os.listdir(img_path1))  # the imgs in the sequence
    store_path = save_path + ann_list[i]
    if not os.path.isdir(store_path):
        os.makedirs(store_path)
    height = 480
    width = 3760
    ann_tracks = ann_path + "/" + ann_list[i] + "/tracks_new_for_clip_occ.json"
    with open(ann_tracks, "r", encoding="UTF-8") as load_f:
        data = json.load(load_f)
        for fmid, info in tqdm(enumerate(data)):
            cropped_pairs = []
            img_name = img_list[fmid]
            tmp1 = img_name.split("_")
            img_pt = os.path.join(img_path1, img_name)
            img = cv2.imread(img_pt)
            img_mask_all = img.copy()
            all_pos = get_all_pos(data, fmid, height, width)
            all_occ = get_all_occ_state(data, fmid)
            for ps_num, ps in enumerate(info["info"]):
                same_group = get_same_group(data, fmid, ps)
                neg_samples = get_negative_sample(
                    all_pos, same_group, ps_num, neg_num=1
                )
                # print(neg_samples,same_group)
                target_pos = all_pos[ps_num]
                PS_ID = ps["id"]
                if len(same_group) != 0:
                    for person in same_group:
                        pair = [ps_num, person]
                        pair.sort()
                        person_pos = all_pos[person]
                        if (
                            os.path.isfile(
                                f'{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{PS_ID}_{info["info"][person]["id"]}_1.jpg'
                            )
                            or os.path.isfile(
                                f'{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{info["info"][person]["id"]}_{PS_ID}_1.jpg'
                            )
                            or os.path.isfile(
                                f'{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{PS_ID}_{info["info"][person]["id"]}_2.jpg'
                            )
                            or os.path.isfile(
                                f'{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{info["info"][person]["id"]}_{PS_ID}_2.jpg'
                            )
                        ):
                            continue
                        if pair in cropped_pairs:
                            continue
                        else:
                            cropped_pairs.append(pair)
                        img_revise = img.copy()
                        img_mask = img_mask_all.copy()
                        # 赤丸
                        for x in [all_pos[ps_num], all_pos[person]]:
                            img_mask = red_circle(x, img_mask, sin, cos)
                        if target_pos[1] >= person_pos[1]:
                            crop_y1 = person_pos[1]
                        else:
                            crop_y1 = target_pos[1]
                        if target_pos[0] >= person_pos[0]:
                            crop_x1 = person_pos[0]
                        else:
                            crop_x1 = target_pos[0]
                        if target_pos[3] >= person_pos[3]:
                            crop_y2 = target_pos[3]
                        else:
                            crop_y2 = person_pos[3]
                        if target_pos[2] >= person_pos[2]:
                            crop_x2 = target_pos[2]
                        else:
                            crop_x2 = person_pos[2]
                        crop_y1, crop_y2, crop_x1, crop_x2 = rectangule(
                            crop_x1, crop_x2, crop_y1, crop_y2, height, width
                        )
                        cropped = img_mask[crop_y1:crop_y2, crop_x1:crop_x2]
                        cropped = np.array(cropped)
                        PERSON_ID = info["info"][person]["id"]
                        if all_occ[ps_num] == 1 or all_occ[person] == 1:
                            label = 2
                        else:
                            label = 1
                        cv2.imwrite(
                            f"{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{PS_ID}_{PERSON_ID}_{label}.jpg",
                            cropped,
                        )
                if len(neg_samples) != 0:
                    for person in neg_samples:
                        pair = [ps_num, person]
                        pair.sort()
                        person_pos = all_pos[person]
                        if (
                            os.path.isfile(
                                f'{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{PS_ID}_{info["info"][person]["id"]}_0.jpg'
                            )
                            or os.path.isfile(
                                f'{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{info["info"][person]["id"]}_{PS_ID}_0.jpg'
                            )
                            or os.path.isfile(
                                f'{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{PS_ID}_{info["info"][person]["id"]}_2.jpg'
                            )
                            or os.path.isfile(
                                f'{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{info["info"][person]["id"]}_{PS_ID}_2.jpg'
                            )
                        ):
                            continue
                        if pair in cropped_pairs:
                            continue
                        else:
                            cropped_pairs.append(pair)
                        img_revise = img.copy()
                        img_mask = img_mask_all.copy()
                        # redcircle
                        for x in [all_pos[ps_num], all_pos[person]]:
                            img_mask = red_circle(x, img_mask, sin, cos)

                        if target_pos[1] >= person_pos[1]:
                            crop_y1 = person_pos[1]
                        else:
                            crop_y1 = target_pos[1]
                        if target_pos[0] >= person_pos[0]:
                            crop_x1 = person_pos[0]
                        else:
                            crop_x1 = target_pos[0]
                        if target_pos[3] >= person_pos[3]:
                            crop_y2 = target_pos[3]
                        else:
                            crop_y2 = person_pos[3]
                        if target_pos[2] >= person_pos[2]:
                            crop_x2 = target_pos[2]
                        else:
                            crop_x2 = person_pos[2]
                        crop_y1, crop_y2, crop_x1, crop_x2 = rectangule(
                            crop_x1, crop_x2, crop_y1, crop_y2, height, width
                        )
                        cropped = img_mask[crop_y1:crop_y2, crop_x1:crop_x2]
                        cropped = np.array(cropped)
                        PERSON_ID = info["info"][person]["id"]
                        if all_occ[ps_num] == 1 or all_occ[person] == 1:
                            label = 2
                        else:
                            label = 0
                        cv2.imwrite(
                            f"{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{PS_ID}_{PERSON_ID}_{label}.jpg",
                            cropped,
                        )
