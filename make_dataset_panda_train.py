from genericpath import isfile
import json
from PIL import Image
import os
import os.path
import numpy as np
import cv2
from tqdm import tqdm
from numpy import random
import matplotlib.pyplot as plt
from PIL import Image
from math import sqrt
import dataset_config

GROUP_GT_PATH = os.path.join(
    dataset_config.panda_root_path,
    "PANDA_Video_groups_and_interactions/train/group_annotation/annotator_1",
)
img_path = os.path.join(dataset_config.panda_root_path, "video_train/")
ann_path = "./dataset/panda_annotation/video_annos/"
save_path = os.path.join(dataset_config.panda_save_path, "train_twored/")

ann_list = [
    "01_University_Canteen",
    "02_OCT_Habour",
    "03_Xili_Crossroad",
    "04_Primary_School",
    "05_Basketball_Court",
    "06_Xinzhongguan",
    "07_University_Campus",
    "08_Xili_Street_1",
    "09_Xili_Street_2",
    "10_Huaqiangbei",
]
height_width = {
    "01_University_Canteen": {"height": 15052, "width": 26753},
    "02_OCT_Habour": {"height": 15052, "width": 26753},
    "03_Xili_Crossroad": {"height": 15052, "width": 26753},
    "04_Primary_School": {"height": 26012, "width": 34682},
    "05_Basketball_Court": {"height": 23810, "width": 31746},
    "06_Xinzhongguan": {"height": 14957, "width": 26583},
    "07_University_Campus": {"height": 14335, "width": 25479},
    "08_Xili_Street_1": {"height": 14957, "width": 26583},
    "09_Xili_Street_2": {"height": 14957, "width": 26583},
    "10_Huaqiangbei": {"height": 14238, "width": 25306},
}


def get_same_group(target_1, scene):
    """Function to find individuals in the same group"""
    group_path = os.path.join(GROUP_GT_PATH, scene + ".json")
    same_group = []
    with open(group_path, "r") as f:
        data = json.load(f)
    for group in data:
        members = group["members"]
        if target_1 in members:
            same_group += members
            same_group.remove(target_1)
    return set(same_group)


def get_negative_sample(all_pos, same_group, ps_num, neg_num):
    """Function to extract individuals near the target"""
    res = []
    dis = {}
    target_y = abs(all_pos[ps_num][1] + all_pos[ps_num][3]) / 2
    target_x = abs(all_pos[ps_num][0] + all_pos[ps_num][2]) / 2
    for i, ps in all_pos.items():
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
    for key, val in dis[:neg_num]:
        res.append(key)
    return res


def get_all_pos(info, height, width):
    """Function to get the location"""
    res = {}
    for ps in info:
        tl_y = max(int(ps["rect"]["tl"]["y"] * height), 0)
        tl_x = max(int(ps["rect"]["tl"]["x"] * width), 0)
        br_y = min(int(ps["rect"]["br"]["y"] * height), height)
        br_x = min(int(ps["rect"]["br"]["x"] * width), width)
        # res.append((tl_x, tl_y, br_x, br_y))
        res[ps["id"]] = (tl_x, tl_y, br_x, br_y)
    return res


def red_circle(pos, img, sin, cos, height, weidth):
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
    """if side_1 > side_2:
        width = int(side_1*0.005)
    else:
        width = int(side_2*0.005)
    if width > 1:
        for i in range(len(cos)):
            if pos_sin[i] > 0 and pos_sin[i] < 480 and pos_cos[i] > 0 and pos_cos[i] < 3760:
                img[pos_sin[i]:pos_sin[i]+width,pos_cos[i]:pos_cos[i]+width] = red
    else:
        for i in range(len(cos)):
            if pos_sin[i] > 0 and pos_sin[i] < 480 and pos_cos[i] > 0 and pos_cos[i] < 3760:
                img[pos_sin[i]][pos_cos[i]] = red"""
    for i in range(len(cos)):
        if (
            pos_sin[i] > 0
            and pos_sin[i] < height
            and pos_cos[i] > 0
            and pos_cos[i] < width
        ):
            img[pos_sin[i] : pos_sin[i] + 10, pos_cos[i] : pos_cos[i] + 10] = red
    return img


def get_all_occ_state(info):
    """Function to retrieve the occlusion status of each individual"""
    res = {}
    for ps in info:
        occ_state = ps["occlusin"]
        if occ_state == "disappear" or occ_state == "serious hide":
            occ = 1
        else:
            occ = 0
        res[ps["id"]] = occ
    return res


import torch
import clip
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
    if Y > X:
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
    return y1, y2, x1, x2


positive = 0
negative = 0
result = {}
degree = np.arange(0, 360, 0.1)
cos = np.cos(np.radians(degree))
sin = np.sin(np.radians(degree))
for i in tqdm(range(0, 10)):
    result[ann_list[i]] = []
    img_path1 = os.path.join(
        img_path, ann_list[i]
    )  # Get the directory path where the scene images are stored
    img_list = os.listdir(img_path1)  # the imgs in the sequence
    store_path = os.path.join(save_path, ann_list[i])
    ann_tracks = ann_path + "/" + ann_list[i] + "/tracks_new_for_clip.json"
    if not os.path.isdir(store_path):
        os.makedirs(store_path)
    # Get the resolution of the image
    height = height_width[ann_list[i]]["height"]
    width = height_width[ann_list[i]]["width"]

    # Load annotationdata
    ann_tracks = os.path.join(ann_path, ann_list[i], "tracks_4_clip.json")
    with open(ann_tracks, "r", encoding="UTF-8") as load_f:
        data = json.load(load_f)
        for img_name, info in tqdm(data.items()):
            cropped_pairs = []
            tmp1 = img_name.split("_")
            fmid = tmp1[-1].split(".")[0]
            img_pt = os.path.join(img_path1, img_name)
            all_pos = get_all_pos(info, height, width)
            all_occ = get_all_occ_state(info)
            for ps in info:
                same_group = get_same_group(ps["id"], ann_list[i])
                neg_samples = get_negative_sample(
                    all_pos, same_group, ps["id"], neg_num=1
                )
                target_y = (
                    abs(all_pos[ps["id"]][1] + all_pos[ps["id"]][3]) / 2
                ) / height
                target_x = (
                    abs(all_pos[ps["id"]][0] + all_pos[ps["id"]][2]) / 2
                ) / width
                # print(neg_samples,same_group)
                target_pos = all_pos[ps["id"]]
                if len(same_group) != 0:
                    for person in same_group:
                        # print(ps["id"], person)
                        if not person in all_pos:
                            continue
                        pair = [ps["id"], person]
                        pair.sort()
                        person_pos = all_pos[person]
                        x = (abs(person_pos[0] + person_pos[2]) / 2) / width
                        y = (abs(person_pos[1] + person_pos[3]) / 2) / height
                        distance = sqrt((target_x - x) ** 2 + (target_y - y) ** 2)
                        if distance > 0.1:
                            # print(ps["id"],person)
                            # print(target_x,target_y,x,y)
                            # print(distance)
                            continue
                        if pair in cropped_pairs:
                            continue
                        else:
                            cropped_pairs.append(pair)
                        # img_revise = img.copy()
                        if all_pos[ps["id"]] == all_pos[person]:
                            continue
                        positive += 1
                        result[ann_list[i]].append(
                            f'{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{ps["id"]}_{person}_1.jpg'
                        )
                if len(neg_samples) != 0:
                    for person in neg_samples:
                        pair = [ps["id"], person]
                        pair.sort()
                        person_pos = all_pos[person]
                        if pair in cropped_pairs:
                            continue
                        else:
                            cropped_pairs.append(pair)
                        """if type(img) != np.ndarray:
                            print(img_pt)
                            continue"""
                        # img_revise = img.copy()
                        if all_pos[ps["id"]] == all_pos[person]:
                            continue
                        negative += 1
                        result[ann_list[i]].append(
                            f'{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{ps["id"]}_{person}_0.jpg'
                        )
if not os.path.isdir("./dataset/panda_imglist/train/"):
    os.makedirs("./dataset/panda_imglist/train/")
json.dump(
    result, open("./dataset/panda_imglist/train/imag_path_twored.json", "w"), indent=2
)
print(positive, negative)


degree = np.arange(0, 360, 0.1)
cos = np.cos(np.radians(degree))
sin = np.sin(np.radians(degree))
# for i in tqdm(range(0,len(ann_list))):
for i in range(10):
    img_path1 = os.path.join(
        img_path, ann_list[i]
    )  # Get the directory path where the scene images are stored
    img_list = os.listdir(img_path1)  # the imgs in the sequence
    store_path = os.path.join(save_path, ann_list[i])
    ann_tracks = ann_path + "/" + ann_list[i] + "/tracks_new_for_clip.json"
    if not os.path.isdir(store_path):
        os.makedirs(store_path)
    # Get the resolution of the image
    height = height_width[ann_list[i]]["height"]
    width = height_width[ann_list[i]]["width"]

    # Load annotation data
    ann_tracks = os.path.join(ann_path, ann_list[i], "tracks_4_clip.json")
    with open(ann_tracks, "r", encoding="UTF-8") as load_f:
        data = json.load(load_f)
        for img_name, info in tqdm(data.items()):
            cropped_pairs = []
            tmp1 = img_name.split("_")
            fmid = tmp1[-1].split(".")[0]
            # if int(fmid)%5 !=1:
            # continue
            # print(fmid)
            img_pt = os.path.join(img_path1, img_name)
            # print(img_pt)
            img = cv2.imread(img_pt)
            """if type(img) != np.ndarray:
                print(img_pt)
                continue"""
            img_mask_all = img.copy()
            all_pos = get_all_pos(info, height, width)
            all_occ = get_all_occ_state(info)
            for ps in info:
                same_group = get_same_group(ps["id"], ann_list[i])
                neg_samples = get_negative_sample(
                    all_pos, same_group, ps["id"], neg_num=1
                )
                target_y = (
                    abs(all_pos[ps["id"]][1] + all_pos[ps["id"]][3]) / 2
                ) / height
                target_x = (
                    abs(all_pos[ps["id"]][0] + all_pos[ps["id"]][2]) / 2
                ) / width
                # print(neg_samples,same_group)
                target_pos = all_pos[ps["id"]]
                if len(same_group) != 0:
                    for person in same_group:
                        # print(ps["id"], person)
                        if os.path.isfile(
                            f'{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{ps["id"]}_{person}_1.jpg'
                        ) or os.path.isfile(
                            f'{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{ps["id"]}_{person}_2.jpg'
                        ):
                            continue
                        if not person in all_pos:
                            continue
                        pair = [ps["id"], person]
                        pair.sort()
                        person_pos = all_pos[person]
                        x = (abs(person_pos[0] + person_pos[2]) / 2) / width
                        y = (abs(person_pos[1] + person_pos[3]) / 2) / height
                        distance = sqrt((target_x - x) ** 2 + (target_y - y) ** 2)
                        if distance > 0.1:
                            # print(ps["id"],person)
                            # print(target_x,target_y,x,y)
                            # print(distance)
                            continue
                        if pair in cropped_pairs:
                            continue
                        else:
                            cropped_pairs.append(pair)
                        img_revise = img.copy()
                        if all_pos[ps["id"]] == all_pos[person]:
                            continue
                        img_mask = img_mask_all.copy()
                        # red circle
                        for x in [all_pos[ps["id"]], all_pos[person]]:
                            img_mask = red_circle(x, img_mask, sin, cos, height, width)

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
                        if crop_x1 - 100 < 0:
                            crop_x1 = 1
                        else:
                            crop_x1 = crop_x1 - 100
                        if crop_x2 + 100 > width:
                            crop_x2 = width
                        else:
                            crop_x2 = crop_x2 + 100
                        if crop_y1 - 100 < 0:
                            crop_y1 = 1
                        else:
                            crop_y1 = crop_y1 - 100
                        if crop_y2 + 100 > height:
                            crop_y2 = height
                        else:
                            crop_y2 = crop_y2 + 100
                        crop_y1, crop_y2, crop_x1, crop_x2 = rectangule(
                            crop_x1, crop_x2, crop_y1, crop_y2, height, width
                        )
                        # print(abs(crop_y1-crop_y2), abs(crop_x1-crop_x2))
                        cropped = img_mask[crop_y1:crop_y2, crop_x1:crop_x2]
                        cropped = np.array(cropped)
                        cropped = cropped[:, :, ::-1]
                        cropped = Image.fromarray(cropped)
                        cropped = cropped.resize((336, 336), Image.BICUBIC)
                        print(
                            f'{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{ps["id"]}_{person}_1.jpg'
                        )
                        if all_occ[ps["id"]] != 1 and all_occ[person] != 1:
                            cropped.save(
                                f'{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{ps["id"]}_{person}_1.jpg'
                            )
                        else:
                            cropped.save(
                                f'{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{ps["id"]}_{person}_2.jpg'
                            )
                if len(neg_samples) != 0:
                    for person in neg_samples:
                        if os.path.isfile(
                            f'{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{ps["id"]}_{person}_0.jpg'
                        ) or os.path.isfile(
                            f'{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{ps["id"]}_{person}_2.jpg'
                        ):
                            continue
                        pair = [ps["id"], person]
                        pair.sort()
                        person_pos = all_pos[person]
                        if pair in cropped_pairs:
                            continue
                        else:
                            cropped_pairs.append(pair)
                        """if type(img) != np.ndarray:
                            print(img_pt)
                            continue"""
                        img_revise = img.copy()
                        if all_pos[ps["id"]] == all_pos[person]:
                            continue
                        img_mask = img_mask_all.copy()
                        # redcircle
                        for x in [all_pos[ps["id"]], all_pos[person]]:
                            img_mask = red_circle(x, img_mask, sin, cos, height, width)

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
                        if crop_x1 - 100 < 0:
                            crop_x1 = 1
                        else:
                            crop_x1 = crop_x1 - 100
                        if crop_x2 + 100 > width:
                            crop_x2 = width
                        else:
                            crop_x2 = crop_x2 + 100
                        if crop_y1 - 100 < 0:
                            crop_y1 = 1
                        else:
                            crop_y1 = crop_y1 - 100
                        if crop_y2 + 100 > height:
                            crop_y2 = height
                        else:
                            crop_y2 = crop_y2 + 100
                        crop_y1, crop_y2, crop_x1, crop_x2 = rectangule(
                            crop_x1, crop_x2, crop_y1, crop_y2, height, width
                        )
                        cropped = img_mask[crop_y1:crop_y2, crop_x1:crop_x2]
                        cropped = np.array(cropped)
                        cropped = cropped[:, :, ::-1]
                        cropped = Image.fromarray(cropped)
                        cropped = cropped.resize((336, 336), Image.BICUBIC)
                        if all_occ[ps["id"]] != 1 and all_occ[person] != 1:
                            cropped.save(
                                f'{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{ps["id"]}_{person}_0.jpg'
                            )
                        else:
                            cropped.save(
                                f'{save_path}{ann_list[i]}/{ann_list[i]}_frame_{fmid}_person_{ps["id"]}_{person}_2.jpg'
                            )
