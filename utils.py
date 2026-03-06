import torch
import torch.nn as nn
from model.bert import BertModel
from einops import repeat
import os
import copy
from model.predata import jrdb_person_analysis, jrdb_group_analysis
import numpy as np
import tqdm as tqdm
import torch.utils
import torch.utils.data
import datetime
import json
import torch.utils.data as data
from PIL import Image
import random
random.seed(123)


class Get_preson_traj_group:

    def __init__(self, person_json_path, group_json_path):
        self.person_json_path = person_json_path
        self.group_json_path = group_json_path

    def __call__(self, train_list, val_list):
        train_set = []
        val_set = []

        for phase in ["train", "val"]:
            if phase == "train":
                lists = train_list
            elif phase == "val":
                lists = val_list

            for scene in lists:
                person_json_path = os.path.join(
                    self.person_json_path, scene, "tracks_new.json"
                )
                group_json_path = os.path.join(self.group_json_path, scene + ".json")
                rt = {}
                alltrajc = []
                persons_file = jrdb_person_analysis(person_json_path)
                persons_file_save_for_rt = copy.deepcopy(persons_file)
                tmp_persons_file = {}
                for person in persons_file:
                    tmp_persons_file[int(person["idx"])] = person
                persons_file = tmp_persons_file

                group_file = jrdb_group_analysis(group_json_path)
                group_file_save_for_rt = copy.deepcopy(group_file)
                tmp_group_file = {}
                for group in group_file:
                    tmp_group_file[int(group["group_id"])] = group
                group_file = tmp_group_file

                # find max frame count
                max_frame_count = 0
                min_frame_count = 9999
                for person_id, person in persons_file.items():
                    # print(person["frames list"][0])
                    for i, frame in enumerate(person["frames list"]):
                        max_frame_count = max(max_frame_count, frame["frame_id"])
                        min_frame_count = min(min_frame_count, frame["frame_id"])
                        # if frame['frame_id'] == 0:
                        #     print(person_id,i,'frame id 0')
                # print(min_frame_count,max_frame_count)
                max_frame_count += 1
                empty_feature = [0, 0, 0, 0, 0]
                # create attribute dictionary for each person
                for person_id, person in persons_file.items():
                    tmp_person = {
                        "traj": [empty_feature for i in range(max_frame_count)],
                        "traj_mask": [0 for i in range(max_frame_count)],
                        "group": [],
                        "same_group_persons": [],
                        "diff_group": [],
                        "different_group_persons": [],
                    }
                    if group_json_path.endswith("tressider-2019-03-16_1.json"):
                        print("pid,nframe", person_id, len(person["frames list"]))
                    for frame_id in range(len(person["frames list"])):
                        # print(person["frames list"][frame_id], frame_id)
                        fid = person["frames list"][frame_id]["frame_id"]
                        assert fid >= 0
                        tmp_person["traj"][fid] = [
                            float(person["frames list"][frame_id]["rect"]["tl"]["y"]),
                            float((person["frames list"][frame_id]["rect"]["tl"]["x"])),
                            float(person["frames list"][frame_id]["rect"]["br"]["y"]),
                            float((person["frames list"][frame_id]["rect"]["br"]["x"])),
                            int(person["face orientation"][frame_id]),
                        ]
                        tmp_person["traj_mask"][fid] = 1
                    # pad one frame
                    """for i in range(20):
                        for frame_id in range(1,max_frame_count-1):
                            if tmp_person['traj_mask'][frame_id] != 1:
                                continue

                            if tmp_person['traj_mask'][frame_id - 1] == 0:
                                tmp_person['traj'][frame_id - 1] = tmp_person['traj'][frame_id]
                                tmp_person['traj_mask'][frame_id-1]=1
                            if tmp_person['traj_mask'][frame_id + 1] == 0:
                                tmp_person['traj'][frame_id + 1] = tmp_person['traj'][frame_id]
                                tmp_person['traj_mask'][frame_id+1]=1"""
                    tmp_person["traj"] = np.array(tmp_person["traj"]).T

                    tmp_person["traj_mask"] = np.array(tmp_person["traj_mask"])
                    rt[person_id] = tmp_person

                # add group attribute excepting single person
                for group_id, group in group_file.items():
                    if group["group_type"] != "Single person":
                        for group_member in group["person"]:
                            person_id = group_member["idx"]
                            if person_id in rt.keys():
                                rt[person_id]["group"].append(int(group["group_id"]))

                for person_id, person in rt.items():

                    # add person who share the same group as anchor person
                    for pos_group in person["group"]:
                        for positive_person in group_file[int(pos_group)]["person"]:
                            pid = int(positive_person["idx"])
                            if pid in rt.keys():
                                rt[person_id]["same_group_persons"].append(pid)

                    # add person who is in the different group of anchor person
                    for neg_group_id, neg_group in group_file.items():
                        if int(neg_group["group_id"]) in person["group"]:
                            continue
                        tmp_neg_group = {
                            "group_id": int(neg_group["group_id"]),
                            "person_id": [],
                        }
                        for negtive_person in group_file[int(neg_group["group_id"])][
                            "person"
                        ]:
                            npid = int(negtive_person["idx"])
                            if (
                                npid in rt.keys()
                                and npid not in rt[person_id]["same_group_persons"]
                            ):
                                tmp_neg_group["person_id"].append(negtive_person["idx"])
                        rt[person_id]["diff_group"].append(tmp_neg_group)

                if phase == "train":
                    train_set.append(
                        (rt, persons_file_save_for_rt, group_file_save_for_rt)
                    )
                elif phase == "val":
                    val_set.append(
                        (rt, persons_file_save_for_rt, group_file_save_for_rt)
                    )
        return {"train": train_set, "val": val_set}


# Dataset

class Traj_Group_Dataset(data.Dataset):

    def __init__(
        self, img_path_json, traj_set, target_lists, phase, max_frame, preprocess, size = None
    ):
        self.img_path_json = img_path_json
        self.traj_set = traj_set
        self.target_lists = target_lists
        self.phase = phase
        self.max_frame = max_frame
        self.preprocess = preprocess
        self.rng = np.random.default_rng()
        self.file_list = []
        data = json.load(open(img_path_json, "r"))
        for scene in data:
            if scene in target_lists:
                pair_list = []
                for img_path in data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
                    if img_name[-1] == "?":
                        label = -1
                    else:
                        label = int(img_name[-1])
                    pair = sorted((int(img_name[-3]), int(img_name[-2])))
                    pair_list.append(pair)
                    self.file_list.append(img_path)
        if size != None:
            data_index = random.sample(range(0,len(self.file_list)-1), k=int(len(self.file_list)*(1-size)))
            for i in sorted(data_index,reverse=True):
                self.file_list.pop(i)
        

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, index):

        img_path = self.file_list[index]
        if img_path[-5] == "?":
            label = -1
        else:
            label = int(img_path[-5])
        if not os.path.isfile(img_path):
            img_path = img_path.replace(f"{label}.jpg", "2.jpg")
            if not os.path.isfile(img_path):
                img_name = img_path.strip(".jpg").split("_")
                pair = [int(img_name[-3]), int(img_name[-2])]
                img_path = img_path.replace(
                    f"{pair[0]}_{pair[1]}_2.jpg", f"{pair[1]}_{pair[0]}_{label}.jpg"
                )
                if not os.path.isfile(img_path):
                    img_path = img_path.replace(f"{label}.jpg", "2.jpg")
        image = self.preprocess(Image.open(img_path))
        scene_name = img_path.split("/")[-2]
        img_path = img_path.strip(".jpg").split("_")
        pair = sorted((int(img_path[-3]), int(img_path[-2])))
        frame = int(img_path[-5])
        scene_index = self.target_lists.index(scene_name)
        traj = torch.concat(
            [
                torch.tensor(
                    self.traj_set[self.phase][scene_index][0][pair[0]]["traj"]
                ),
                torch.tensor(
                    self.traj_set[self.phase][scene_index][0][pair[1]]["traj"]
                ),
            ],
            dim=0,
        )
        traj = torch.concat(
            [traj, torch.zeros(10, self.max_frame - traj.shape[1] - 1)], dim=1
        )

        return image, traj, pair, scene_index, frame, label
    

class Traj_Group_Dataset_cafe(data.Dataset):

    def __init__(
        self, img_path,traj, scene_list, preprocess, phase, max_frame, size = None, vp = "two_circles", range_frame = -1, crop = "small"
    ):
        self.scene_list = scene_list
        self.traj = traj
        self.preprocess = preprocess
        self.vp = vp
        self.crop = crop
        self.size = size
        self.range_frame = range_frame
        self.max_frame = max_frame
        self.degree = np.arange(0, 360, 0.1)
        self.cos = np.cos(np.radians(self.degree))
        self.sin = np.sin(np.radians(self.degree))
        self.phase = phase
        self.file_list = []
        data = json.load(open(img_path, "r"))
        self.root = data["root"]
        for scene in data:
            if scene in scene_list:
                for img_info in data[scene]:
                    self.file_list.append(img_info)
        if size != None:
            data_index = random.sample(range(0,len(self.file_list)-1), k=int(len(self.file_list)*(1-size)))
            for i in sorted(data_index,reverse=True):
                self.file_list.pop(i)

    def __len__(self):

        return len(self.file_list)
    
    def circle(self, tickness, fig1, fig2 ,img):
        for fig in [fig1, fig2]:
            x1 = fig[0]
            y1 = fig[1]
            x2 = fig[2]
            y2 = fig[3]
            center_y = (y1 + y2) / 2
            center_x = (x1 + x2) / 2
            r_x = (x2 - x1) / 2
            r_y = (y2 - y1) / 2
            pos_sin = (r_y * self.sin + center_y).astype(int)
            pos_cos = (r_x * self.cos + center_x).astype(int)
            red = np.array([255, 0, 0])
            for i in range(len(self.cos)):
                if pos_sin[i] > 0 and pos_sin[i] < img.shape[0] and pos_cos[i] > 0 and pos_cos[i] < img.shape[1]:
                    img[pos_sin[i] : pos_sin[i] +  tickness, pos_cos[i] : pos_cos[i] +  tickness] = red
        
        return img
    
    def a_circle(self, tickness, fig1, fig2 ,img):
        x1 = min(fig1[0], fig2[0])
        y1 = min(fig1[1], fig2[1])
        x2 = max(fig1[2], fig2[2])
        y2 = max(fig1[3], fig2[3])
        center_y = (y1 + y2) / 2
        center_x = (x1 + x2) / 2
        r_x = (x2 - x1) / 2
        r_y = (y2 - y1) / 2
        pos_sin = (r_y * self.sin + center_y).astype(int)
        pos_cos = (r_x * self.cos + center_x).astype(int)
        red = np.array([255, 0, 0])
        for i in range(len(self.cos)):
            if pos_sin[i] > 0 and pos_sin[i] < img.shape[0] and pos_cos[i] > 0 and pos_cos[i] < img.shape[1]:
                img[pos_sin[i] : pos_sin[i] +  tickness, pos_cos[i] : pos_cos[i] +  tickness] = red
        
        return img
    
    def mask(self, img_info, fig1, fig2,img):
        data = json.load(open(os.path.join(self.root, img_info[0], img_info[1],"tracks.json"), "r"))
        img_origin = img.copy()
        for fig in data[img_info[2]]["figures"]:
            if fig["id"] == fig1:
                x1 = int(fig["coordinate"][0][0])
                y1 = int(fig["coordinate"][0][1])
                x2 = int(fig["coordinate"][1][0])
                y2 = int(fig["coordinate"][1][1])
                fig_1_bbox = img_origin[y1:y2,x1:x2]
                fig1_c = [x1,y1,x2,y2]
            elif fig["id"] == fig2:
                x1 = int(fig["coordinate"][0][0])
                y1 = int(fig["coordinate"][0][1])
                x2 = int(fig["coordinate"][1][0])
                y2 = int(fig["coordinate"][1][1])
                fig_2_bbox = img_origin[y1:y2,x1:x2]
                fig2_c = [x1,y1,x2,y2]
            else:
                x1 = int(fig["coordinate"][0][0])
                y1 = int(fig["coordinate"][0][1])
                x2 = int(fig["coordinate"][1][0])
                y2 = int(fig["coordinate"][1][1])
                black = np.array([0, 0, 0])
                if y1 > 0 and y2 < img.shape[0] and x1 > 0 and x2 < img.shape[1]:
                    img[y1 : y2 , x1 : x2] = black
        img[fig1_c[1]:fig1_c[3],fig1_c[0]:fig1_c[2]] = fig_1_bbox
        img[fig2_c[1]:fig2_c[3],fig2_c[0]:fig2_c[2]] = fig_2_bbox
        
        return img
    
    def group_crop(self, fig1, fig2, img):
        x1_min = np.min(np.array([fig1[0], fig2[0]]))
        x2_max = np.max(np.array([fig1[2], fig2[2]]))
        y1_min = np.min(np.array([fig1[1], fig2[1]]))
        y2_max = np.max(np.array([fig1[3], fig2[3]])) 
        center_y = (y1_min + y2_max) // 2
        center_x = (x1_min + x2_max) // 2
        if center_x + img.shape[0]//2 > img.shape[1] :
            img = img[:,int(center_x - img.shape[0]//2 - (center_x + img.shape[0]//2-img.shape[1])):]
        elif center_x - img.shape[0]//2 < 0 :
            img = img[:,0:int(center_x + img.shape[0]//2 + (img.shape[0]//2-center_x))]
        else:
            img = img[:,int(center_x-img.shape[0]//2):int(center_x + img.shape[0]//2)]
        return img
    
    def group_crop_small(self, fig1, fig2, img):
        x1_min = np.clip(np.min(np.array([fig1[0], fig2[0]])),0, 1920)
        x2_max = np.clip(np.max(np.array([fig1[2], fig2[2]])),0, 1920)
        y1_min = np.clip(np.min(np.array([fig1[1], fig2[1]])),0,1080)
        y2_max = np.clip(np.max(np.array([fig1[3], fig2[3]])),0,1080)
        if [int(y1_min),int(y2_max),int(x1_min),int(x2_max)] == [0,0,0,0]:
            return img
        img = img[int(y1_min):int(y2_max),int(x1_min):int(x2_max)]
        return img

    def get_traj(self, id, ann):
        max_frame = sorted([int(i) for i in list(ann.keys())])[-1]
        result = []
        for _ in range(5):
            result.append([0 for _ in range(max_frame+1)])
        for frame, values in ann.items():
            for fig in values["figures"]:
                if fig["id"] == id:
                    result[0][int(frame)] = fig["coordinate"][0][0] / 1920
                    result[1][int(frame)] = fig["coordinate"][0][1] / 1080
                    result[2][int(frame)] = fig["coordinate"][1][0] / 1920
                    result[3][int(frame)] = fig["coordinate"][1][1] / 1080
                    result[4][int(frame)] = -1             
        return result
    
    def slice_traj(self,traj, target_frame, range_frame):
        shape = traj.shape
        start_frame = target_frame - range_frame
        end_frame = target_frame + range_frame + 1

        # マスクを作成（不足部分を後ろに回す）
        mask = torch.zeros_like(traj)

        if start_frame < 0:
            shift = abs(start_frame)  
            mask[:, 0:end_frame] = 1  
            mask[:, end_frame:end_frame + shift] = 1  
        elif end_frame > shape[1]:
            shift = end_frame - shape[1]  
            mask[:, start_frame:shape[1]] = 1
            mask[:, 0:shift] = 1  
        else:
            mask[:, start_frame:end_frame] = 1

        traj = traj * mask
        
        return traj        
    
    def __getitem__(self, index):

        img_info = self.file_list[index].split("_")
        img_path = os.path.join(self.root, img_info[0], img_info[1], "images/frames_%s.jpg" % img_info[2])
        ann_path = os.path.join(self.root, img_info[0], img_info[1], "tracks.json")
        ann = json.load(open(ann_path, "r"))
        #fig_1_traj = self.get_traj(int(img_info[3]), ann)
        #fig_2_traj = self.get_traj(int(img_info[4]), ann)
        fig_1_traj = self.traj[(int(img_info[0]), int(img_info[1]))][int(img_info[3])]
        fig_2_traj = self.traj[(int(img_info[0]), int(img_info[1]))][int(img_info[4])]
        if img_info[5] == "?":
            label = -1
        else:
            label = int(img_info[5])
        fig_1_coordinate = [int(i) for i in img_info[6:10]]
        fig_2_coordinate = [int(i) for i in img_info[10:14]]
        img = Image.open(os.path.join(img_path))
        img = np.array(img)
        
        if self.vp == "two_circles":
            img = self.circle(5 ,fig_1_coordinate, fig_2_coordinate, img)
        elif self.vp == "no_prompt":
            pass
        elif self.vp == "a_circle":
            img = self.a_circle(5 ,fig_1_coordinate, fig_2_coordinate, img)
        elif self.vp == "mask":
            img = self.mask(img_info, int(img_info[3]), int(img_info[4]), img)
            
        if self.crop == "normal":
            img = self.group_crop(fig_1_coordinate, fig_2_coordinate, img)
            img = Image.fromarray(img)
        elif self.crop == "big":
            img = Image.fromarray(img)
            img = img.resize((336,336))
        elif self.crop == "small":
            img = self.group_crop_small(fig_1_coordinate, fig_2_coordinate, img)
            img = Image.fromarray(img)
            img = img.resize((336,336))
        else:
            AssertionError
        img = self.preprocess(img)
        
        traj = torch.concat([torch.tensor(fig_1_traj),torch.tensor(fig_2_traj)],dim=0)
        traj = torch.concat([traj, torch.zeros(10, self.max_frame - traj.shape[1])], dim=1)
        frame = int(img_info[2])
        if self.range_frame != -1:
            traj = self.slice_traj(traj,frame,range_frame=self.range_frame)
        pair = sorted((int(img_info[3]), int(img_info[4])))
        seq_clip = torch.tensor([int(img_info[0]), int(img_info[1])])
        return img, traj,pair, seq_clip, label, frame

def get_person_traj_cafe(img_path):
    result = dict()
    sequences = os.listdir(img_path)
    for seq in sequences: 
        if seq == "gt_tracks.pkl" or seq == "id_dict_cafe.json":
            continue
        clips = os.listdir(os.path.join(img_path,seq))
        
        for clip in clips:
            result[(int(seq), int(clip))] = {}
            ann =  json.load(open(os.path.join(img_path,seq,clip,"tracks.json"), "r"))
            max_frame = sorted([int(i) for i in list(ann.keys())])[-1]
            for frame, values in ann.items():
                for fig in values["figures"]:
                    id = fig["id"]
                    
                    if not id in result[(int(seq), int(clip))]:
                        result[(int(seq), int(clip))][id] = []
                        for _ in range(5):
                            result[(int(seq), int(clip))][id].append([0 for _ in range(max_frame+1)])
                            
                    result[(int(seq), int(clip))][id][0][int(frame)] = fig["coordinate"][0][0] / 1920
                    result[(int(seq), int(clip))][id][1][int(frame)] = fig["coordinate"][0][1] / 1080
                    result[(int(seq), int(clip))][id][2][int(frame)] = fig["coordinate"][1][0] / 1920
                    result[(int(seq), int(clip))][id][3][int(frame)] = fig["coordinate"][1][1] / 1080
                    result[(int(seq), int(clip))][id][4][int(frame)] = -1
    return result 
                                

class Traj_Group_Dataset_old(data.Dataset):

    def __init__(
        self,
        img_path_json,
        traj_set,
        target_lists,
        phase,
        max_frame,
        preprocess,
        whole_frame,
    ):
        self.img_path_json = img_path_json
        self.traj_set = traj_set
        self.target_lists = target_lists
        self.phase = phase
        self.max_frame = max_frame
        self.preprocess = preprocess
        self.file_list = []
        self.whole_frame = whole_frame
        data = json.load(open(img_path_json, "r"))
        positive = 0
        negative = 0
        for scene in data:
            if scene in target_lists:
                pair_list = []
                for img_path in data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
                    label = int(img_name[-1])
                    pair = sorted((int(img_name[-3]), int(img_name[-2])))
                    if whole_frame == True:
                        if pair in pair_list:
                            continue
                        if phase == "train" or phase == "val":
                            if positive < negative and label == 0:
                                continue
                        if label == 1:
                            positive += 1
                        else:
                            negative += 1
                    pair_list.append(pair)
                    self.file_list.append(img_path)

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, index):
        img_path = self.file_list[index]
        label = int(img_path[-5])
        if not os.path.isfile(img_path):
            img_path = img_path.replace(f"{label}.jpg", "2.jpg")
        image = self.preprocess(Image.open(img_path))
        scene_name = img_path.split("/")[-2]
        img_path = img_path.strip(".jpg").split("_")
        pair = sorted((int(img_path[-3]), int(img_path[-2])))
        frame = int(img_path[-5])
        scene_index = self.target_lists.index(scene_name)
        if self.whole_frame == True:
            traj = torch.concat(
                [
                    torch.tensor(
                        self.traj_set[self.phase][scene_index][0][pair[0]]["traj"]
                    ),
                    torch.tensor(
                        self.traj_set[self.phase][scene_index][0][pair[1]]["traj"]
                    ),
                ],
                dim=0,
            )
            traj = torch.concat(
                [traj, torch.zeros(10, self.max_frame - traj.shape[1] - 1)], dim=1
            )
        else:
            traj = torch.concat(
                [
                    torch.tensor(
                        self.traj_set[self.phase][scene_index][0][pair[0]]["traj"][
                            :, : frame + 1
                        ]
                    ),
                    torch.tensor(
                        self.traj_set[self.phase][scene_index][0][pair[1]]["traj"][
                            :, : frame + 1
                        ]
                    ),
                ],
                dim=0,
            )
            traj = torch.concat(
                [traj, torch.zeros(10, self.max_frame - traj.shape[1] - 1)], dim=1
            )

        return image, traj, label


# Dataset
class Traj_Group_Dataset_validation(data.Dataset):

    def __init__(
        self, img_path_json, traj_set, target_lists, phase, max_frame, preprocess
    ):
        self.img_path_json = img_path_json
        self.traj_set = traj_set
        self.target_lists = target_lists
        self.phase = phase
        self.max_frame = max_frame
        self.preprocess = preprocess
        self.file_list = []
        data = json.load(open(img_path_json, "r"))
        positive = 0
        negative = 0
        for scene in data:
            if scene in target_lists:
                pair_list = []
                for img_path in data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
                    label = -1
                    pair = sorted((int(img_name[-3]), int(img_name[-2])))

                    pair_list.append(pair)
                    self.file_list.append(img_path)

    def __len__(self):
        return len(self.file_list)

    def get_framerange(self, frame, seq_length, range):
        if frame - range < 0:
            frame_s = 0
            frame_e = frame + range + (range - frame)
            return frame_s, frame_e
        elif frame + range > seq_length:
            frame_e = seq_length
            frame_s = frame - range - (frame + range - seq_length)
            return frame_s, frame_e
        else:
            frame_s = frame - range
            frame_e = frame + range
            return frame_s, frame_e

    def __getitem__(self, index):
        img_path = self.file_list[index]
        if img_path[-5] == "?":
            label = -1
            if not os.path.isfile(img_path):
                img_name = img_path.strip(".jpg").split("_")
                pair = [int(img_name[-3]), int(img_name[-2])]
                img_path = img_path.replace(
                    f"{pair[0]}_{pair[1]}_?.jpg", f"{pair[1]}_{pair[0]}_?.jpg"
                )
        else:
            label = int(img_path[-5])
            if not os.path.isfile(img_path):
                img_path = img_path.replace(f"{label}.jpg", "2.jpg")
        image = self.preprocess(Image.open(img_path))
        label = -1
        scene_name = img_path.split("/")[-2]
        img_path = img_path.strip(".jpg").split("_")
        pair = sorted((int(img_path[-3]), int(img_path[-2])))
        frame = int(img_path[-5])
        scene_index = self.target_lists.index(scene_name)
        traj = torch.concat(
            [
                torch.tensor(
                    self.traj_set[self.phase][scene_index][0][pair[0]]["traj"]
                ),
                torch.tensor(
                    self.traj_set[self.phase][scene_index][0][pair[1]]["traj"]
                ),
            ],
            dim=0,
        )
        traj = torch.concat(
            [traj, torch.zeros(10, self.max_frame - traj.shape[1] - 1)], dim=1
        )
        return image, traj, pair, scene_index, frame, label

class Traj_Group_Dataset_validation_res(data.Dataset):

    def __init__(
        self, img_path_json, traj_set, target_lists, phase, max_frame, preprocess, res
    ):
        self.img_path_json = img_path_json
        self.traj_set = traj_set
        self.target_lists = target_lists
        self.phase = phase
        self.scale = res
        self.max_frame = max_frame
        self.preprocess = preprocess
        self.file_list = []
        data = json.load(open(img_path_json, "r"))
        positive = 0
        negative = 0
        for scene in data:
            if scene in target_lists:
                pair_list = []
                for img_path in data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
                    label = -1
                    pair = sorted((int(img_name[-3]), int(img_name[-2])))

                    pair_list.append(pair)
                    self.file_list.append(img_path)

    def __len__(self):
        return len(self.file_list)

    def get_framerange(self, frame, seq_length, range):
        if frame - range < 0:
            frame_s = 0
            frame_e = frame + range + (range - frame)
            return frame_s, frame_e
        elif frame + range > seq_length:
            frame_e = seq_length
            frame_s = frame - range - (frame + range - seq_length)
            return frame_s, frame_e
        else:
            frame_s = frame - range
            frame_e = frame + range
            return frame_s, frame_e

    def __getitem__(self, index):
        img_path = self.file_list[index]
        if img_path[-5] == "?":
            label = -1
            if not os.path.isfile(img_path):
                img_name = img_path.strip(".jpg").split("_")
                pair = [int(img_name[-3]), int(img_name[-2])]
                img_path = img_path.replace(
                    f"{pair[0]}_{pair[1]}_?.jpg", f"{pair[1]}_{pair[0]}_?.jpg"
                )
        else:
            label = int(img_path[-5])
            if not os.path.isfile(img_path):
                img_path = img_path.replace(f"{label}.jpg", "2.jpg")
        image = Image.open(img_path)
        new_size = (int(image.width*self.scale), int(image.height*self.scale))
        image = image.resize(new_size, Image.Resampling.BILINEAR)
        image = self.preprocess(image)
        label = -1
        scene_name = img_path.split("/")[-2]
        img_path = img_path.strip(".jpg").split("_")
        pair = sorted((int(img_path[-3]), int(img_path[-2])))
        frame = int(img_path[-5])
        scene_index = self.target_lists.index(scene_name)
        traj = torch.concat(
            [
                torch.tensor(
                    self.traj_set[self.phase][scene_index][0][pair[0]]["traj"]
                ),
                torch.tensor(
                    self.traj_set[self.phase][scene_index][0][pair[1]]["traj"]
                ),
            ],
            dim=0,
        )
        traj = torch.concat(
            [traj, torch.zeros(10, self.max_frame - traj.shape[1] - 1)], dim=1
        )
        return image, traj, pair, scene_index, frame, label


class Get_preson_traj_group_panda:

    def __init__(self, person_json_path, group_json_path):
        self.person_json_path = person_json_path
        self.group_json_path = group_json_path

    def __call__(self, train_list, val_list):
        train_set = []
        val_set = []

        for phase in ["train", "val"]:
            if phase == "train":
                lists = train_list
            elif phase == "val":
                lists = val_list

            for scene in lists:
                person_json_path = os.path.join(
                    self.person_json_path, scene, "tracks_new.json"
                )
                group_json_path = os.path.join(self.group_json_path, scene + ".json")
                rt = {}
                alltrajc = []
                persons_file = jrdb_person_analysis(person_json_path)
                persons_file_save_for_rt = copy.deepcopy(persons_file)
                tmp_persons_file = {}
                for person in persons_file:
                    tmp_persons_file[int(person["idx"])] = person
                persons_file = tmp_persons_file

                group_file = jrdb_group_analysis(group_json_path)
                group_file_save_for_rt = copy.deepcopy(group_file)
                tmp_group_file = {}
                for group in group_file:
                    tmp_group_file[int(group["group_id"])] = group
                group_file = tmp_group_file

                # find max frame count
                max_frame_count = 0
                min_frame_count = 9999
                for person_id, person in persons_file.items():
                    # print(person["frames list"][0])
                    for i, frame in enumerate(person["frames list"]):
                        max_frame_count = max(max_frame_count, frame["frame_id"])
                        min_frame_count = min(min_frame_count, frame["frame_id"])
                        # if frame['frame_id'] == 0:
                        #     print(person_id,i,'frame id 0')
                # print(min_frame_count,max_frame_count)
                max_frame_count += 1
                empty_feature = [0, 0, 0, 0, 0]
                # create attribute dictionary for each person
                for person_id, person in persons_file.items():
                    tmp_person = {
                        "traj": [empty_feature for i in range(max_frame_count)],
                        "traj_mask": [0 for i in range(max_frame_count)],
                        "group": [],
                        "same_group_persons": [],
                        "diff_group": [],
                        "different_group_persons": [],
                    }
                    if group_json_path.endswith("tressider-2019-03-16_1.json"):
                        print("pid,nframe", person_id, len(person["frames list"]))
                    for frame_id in range(len(person["frames list"])):
                        # print(person["frames list"][frame_id], frame_id)
                        fid = person["frames list"][frame_id]["frame_id"]
                        assert fid >= 0
                        tmp_person["traj"][fid] = [
                            float(person["frames list"][frame_id]["rect"]["tl"]["y"]),
                            float((person["frames list"][frame_id]["rect"]["tl"]["x"])),
                            float(person["frames list"][frame_id]["rect"]["br"]["y"]),
                            float((person["frames list"][frame_id]["rect"]["br"]["x"])),
                            float(person["face orientation"][frame_id]),
                        ]
                        tmp_person["traj_mask"][fid] = 1
                    # pad one frame
                    for i in range(20):
                        for frame_id in range(1, max_frame_count - 1):
                            if tmp_person["traj_mask"][frame_id] != 1:
                                continue

                            if tmp_person["traj_mask"][frame_id - 1] == 0:
                                tmp_person["traj"][frame_id - 1] = tmp_person["traj"][
                                    frame_id
                                ]
                                tmp_person["traj_mask"][frame_id - 1] = 1
                            if tmp_person["traj_mask"][frame_id + 1] == 0:
                                tmp_person["traj"][frame_id + 1] = tmp_person["traj"][
                                    frame_id
                                ]
                                tmp_person["traj_mask"][frame_id + 1] = 1
                    tmp_person["traj"] = np.array(tmp_person["traj"]).T

                    tmp_person["traj_mask"] = np.array(tmp_person["traj_mask"])
                    rt[person_id] = tmp_person

                # add group attribute excepting single person
                for group_id, group in group_file.items():
                    if group["group_type"] != "Single person":
                        for group_member in group["person"]:
                            person_id = group_member["idx"]
                            if person_id in rt.keys():
                                rt[person_id]["group"].append(int(group["group_id"]))

                for person_id, person in rt.items():

                    # add person who share the same group as anchor person
                    for pos_group in person["group"]:
                        for positive_person in group_file[int(pos_group)]["person"]:
                            pid = int(positive_person["idx"])
                            if pid in rt.keys():
                                rt[person_id]["same_group_persons"].append(pid)

                    # add person who is in the different group of anchor person
                    for neg_group_id, neg_group in group_file.items():
                        if int(neg_group["group_id"]) in person["group"]:
                            continue
                        tmp_neg_group = {
                            "group_id": int(neg_group["group_id"]),
                            "person_id": [],
                        }
                        for negtive_person in group_file[int(neg_group["group_id"])][
                            "person"
                        ]:
                            npid = int(negtive_person["idx"])
                            if (
                                npid in rt.keys()
                                and npid not in rt[person_id]["same_group_persons"]
                            ):
                                tmp_neg_group["person_id"].append(negtive_person["idx"])
                        rt[person_id]["diff_group"].append(tmp_neg_group)

                if phase == "train":
                    train_set.append(
                        (rt, persons_file_save_for_rt, group_file_save_for_rt)
                    )
                elif phase == "val":
                    val_set.append(
                        (rt, persons_file_save_for_rt, group_file_save_for_rt)
                    )
        return {"train": train_set, "val": val_set}


class Traj_Group_Dataset_panda(data.Dataset):

    def __init__(
        self, img_path_json, traj_set, target_lists, phase, max_frame, preprocess, range
    ):
        self.img_path_json = img_path_json
        self.traj_set = traj_set
        self.target_lists = target_lists
        self.range = range
        self.phase = phase
        self.max_frame = max_frame
        self.preprocess = preprocess
        self.rng = np.random.default_rng()
        self.file_list = []
        data = json.load(open(img_path_json, "r"))
        positive = 0
        negative = 0
        for scene in data:
            if scene in target_lists:
                pair_list = []
                for img_path in data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
                    label = int(img_name[-1])
                    pair = sorted((int(img_name[-3]), int(img_name[-2])))
                    if phase == "val":
                        self.file_list.append(img_path)
                    """if pair in pair_list:
                        continue
                    if phase == "train" or phase == "val":
                        if positive < negative and label==0:
                            continue"""
                    if phase == "train":
                        if positive * 1 < negative and label == 0:
                            continue
                        if label == 1:
                            positive += 1
                        else:
                            negative += 1
                        self.file_list.append(img_path)
                    pair_list.append(pair)

    def __len__(self):
        return len(self.file_list)

    def get_framerange(self, frame, seq_length, range):
        if frame - range < 0:
            frame_s = 0
            frame_e = frame + range + (range - frame)
            return frame_s, frame_e
        elif frame + range > seq_length:
            frame_e = seq_length
            frame_s = frame - range - (frame + range - seq_length)
            return frame_s, frame_e
        else:
            frame_s = frame - range
            frame_e = frame + range
            return frame_s, frame_e

    def __getitem__(self, index):
        img_path = self.file_list[index]
        label = int(img_path[-5])
        if not os.path.isfile(img_path):
            img_path = img_path.replace(f"{label}.jpg", "2.jpg")
            if not os.path.isfile(img_path):
                img_name = img_path.strip(".jpg").split("_")
                pair = [int(img_name[-3]), int(img_name[-2])]
                img_path = img_path.replace(
                    f"{pair[0]}_{pair[1]}_2.jpg", f"{pair[1]}_{pair[0]}_{label}.jpg"
                )
                if not os.path.isfile(img_path):
                    img_path = img_path.replace(f"{label}.jpg", "2.jpg")
        image = self.preprocess(Image.open(img_path))
        scene_name = img_path.split("/")[-2]
        img_path = img_path.strip(".jpg").split("_")
        pair = sorted((int(img_path[-3]), int(img_path[-2])))
        frame = int(img_path[-5])
        scene_index = self.target_lists.index(scene_name)
        traj = torch.concat(
            [
                torch.tensor(
                    self.traj_set[self.phase][scene_index][0][pair[0]]["traj"]
                ),
                torch.tensor(
                    self.traj_set[self.phase][scene_index][0][pair[1]]["traj"]
                ),
            ],
            dim=0,
        )
        traj = torch.concat(
            [traj, torch.zeros(10, self.max_frame - traj.shape[1] - 1)], dim=1
        )
        frame_s, frame_e = self.get_framerange(
            frame, seq_length=traj.size(1), range=self.range
        )
        traj = traj[:, frame_s:frame_e]

        return image, traj, label, frame
    

class Traj_Group_Dataset_jrdbpanda(data.Dataset):

    def __init__(
        self, panda_img_path_json,jrdb_img_path_json, panda_traj_set,jrdb_traj_set, panda_target_lists,jrdb_target_lists, phase, max_frame, preprocess
    ):
        self.jrdb_img_path_json = jrdb_img_path_json
        self.jrdb_traj_set = jrdb_traj_set
        self.jrdb_target_lists = jrdb_target_lists
        self.panda_img_path_json = panda_img_path_json
        self.panda_traj_set = panda_traj_set
        self.panda_target_lists = panda_target_lists
        self.phase = phase
        self.max_frame = max_frame
        self.preprocess = preprocess
        self.rng = np.random.default_rng()
        self.file_list = []
        jrdb_data = json.load(open(jrdb_img_path_json, "r"))
        panda_data = json.load(open(panda_img_path_json, "r"))
        positive = 0
        negative = 0
        for scene in jrdb_data:
            if scene in jrdb_target_lists:
                pair_list = []
                for img_path in jrdb_data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
                    label = int(img_name[-1])
                    pair = sorted((int(img_name[-3]), int(img_name[-2])))
                    pair_list.append(pair)
                    self.file_list.append(img_path)
        for scene in panda_data:
            if scene in panda_target_lists:
                pair_list = []
                for img_path in panda_data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
                    label = int(img_name[-1])
                    pair = sorted((int(img_name[-3]), int(img_name[-2])))
                    if phase == "val":
                        self.file_list.append(img_path)
                    """if pair in pair_list:
                        continue
                    if phase == "train" or phase == "val":
                        if positive < negative and label==0:
                            continue"""
                    if phase == "train":
                        if positive * 1 < negative and label == 0:
                            continue
                        if label == 1:
                            positive += 1
                        else:
                            negative += 1
                        self.file_list.append(img_path)
                    pair_list.append(pair)

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, index):

        img_path = self.file_list[index]
        label = int(img_path[-5])
        if not os.path.isfile(img_path):
            img_path = img_path.replace(f"{label}.jpg", "2.jpg")
            if not os.path.isfile(img_path):
                img_name = img_path.strip(".jpg").split("_")
                pair = [int(img_name[-3]), int(img_name[-2])]
                img_path = img_path.replace(
                    f"{pair[0]}_{pair[1]}_2.jpg", f"{pair[1]}_{pair[0]}_{label}.jpg"
                )
                if not os.path.isfile(img_path):
                    img_path = img_path.replace(f"{label}.jpg", "2.jpg")
        image = self.preprocess(Image.open(img_path))
        scene_name = img_path.split("/")[-2]
        if scene_name in self.jrdb_target_lists:
            scene_name = img_path.split("/")[-2]
            img_path = img_path.strip(".jpg").split("_")
            pair = sorted((int(img_path[-3]), int(img_path[-2])))
            frame = int(img_path[-5])
            scene_index = self.jrdb_target_lists.index(scene_name)
            traj = torch.concat(
                [
                    torch.tensor(
                        self.jrdb_traj_set[self.phase][scene_index][0][pair[0]]["traj"]
                    ),
                    torch.tensor(
                        self.jrdb_traj_set[self.phase][scene_index][0][pair[1]]["traj"]
                    ),
                ],
                dim=0,
            )
            traj = torch.concat(
                [traj, torch.zeros(10, self.max_frame - traj.shape[1] - 1)], dim=1
            )
        elif scene_name in self.panda_target_lists:
            scene_name = img_path.split("/")[-2]
            img_path = img_path.strip(".jpg").split("_")
            pair = sorted((int(img_path[-3]), int(img_path[-2])))
            frame = int(img_path[-5])
            scene_index = self.panda_target_lists.index(scene_name)
            traj = torch.concat(
                [
                    torch.tensor(
                        self.panda_traj_set[self.phase][scene_index][0][pair[0]]["traj"]
                    ),
                    torch.tensor(
                        self.panda_traj_set[self.phase][scene_index][0][pair[1]]["traj"]
                    ),
                ],
                dim=0,
            )
            traj = torch.concat(
                [traj, torch.zeros(10, self.max_frame - traj.shape[1] - 1)], dim=1
            )

        return image, traj, label, frame
class Traj_Group_Dataset_panda_jrdbpanda(data.Dataset):

    def __init__(
        self, panda_img_path_json,jrdb_img_path_json, panda_traj_set,jrdb_traj_set, panda_target_lists,jrdb_target_lists, phase, max_frame, preprocess, range
    ):
        self.jrdb_img_path_json = jrdb_img_path_json
        self.jrdb_traj_set = jrdb_traj_set
        self.jrdb_target_lists = jrdb_target_lists
        self.panda_img_path_json = panda_img_path_json
        self.panda_traj_set = panda_traj_set
        self.panda_target_lists = panda_target_lists
        self.range = range
        self.phase = phase
        self.max_frame = max_frame
        self.preprocess = preprocess
        self.rng = np.random.default_rng()
        self.file_list = []
        jrdb_data = json.load(open(jrdb_img_path_json, "r"))
        panda_data = json.load(open(panda_img_path_json, "r"))
        positive = 0
        negative = 0
        for scene in jrdb_data:
            if scene in jrdb_target_lists:
                pair_list = []
                for img_path in jrdb_data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
                    label = int(img_name[-1])
                    pair = sorted((int(img_name[-3]), int(img_name[-2])))
                    if phase == "val":
                        self.file_list.append(img_path)
                    """if pair in pair_list:
                        continue
                    if phase == "train" or phase == "val":
                        if positive < negative and label==0:
                            continue"""
                    if phase == "train":
                        if positive * 1 < negative and label == 0:
                            continue
                        if label == 1:
                            positive += 1
                        else:
                            negative += 1
                        self.file_list.append(img_path)
                    pair_list.append(pair)
        for scene in panda_data:
            if scene in panda_target_lists:
                pair_list = []
                for img_path in panda_data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
                    label = int(img_name[-1])
                    pair = sorted((int(img_name[-3]), int(img_name[-2])))
                    if phase == "val":
                        self.file_list.append(img_path)
                    """if pair in pair_list:
                        continue
                    if phase == "train" or phase == "val":
                        if positive < negative and label==0:
                            continue"""
                    if phase == "train":
                        if positive * 1 < negative and label == 0:
                            continue
                        if label == 1:
                            positive += 1
                        else:
                            negative += 1
                        self.file_list.append(img_path)
                    pair_list.append(pair)

    def __len__(self):
        return len(self.file_list)

    def get_framerange(self, frame, seq_length, range):
        if frame - range < 0:
            frame_s = 0
            frame_e = frame + range + (range - frame)
            return frame_s, frame_e
        elif frame + range > seq_length:
            frame_e = seq_length
            frame_s = frame - range - (frame + range - seq_length)
            return frame_s, frame_e
        else:
            frame_s = frame - range
            frame_e = frame + range
            return frame_s, frame_e

    def __getitem__(self, index):
        img_path = self.file_list[index]
        label = int(img_path[-5])
        if not os.path.isfile(img_path):
            img_path = img_path.replace(f"{label}.jpg", "2.jpg")
            if not os.path.isfile(img_path):
                img_name = img_path.strip(".jpg").split("_")
                pair = [int(img_name[-3]), int(img_name[-2])]
                img_path = img_path.replace(
                    f"{pair[0]}_{pair[1]}_2.jpg", f"{pair[1]}_{pair[0]}_{label}.jpg"
                )
                if not os.path.isfile(img_path):
                    img_path = img_path.replace(f"{label}.jpg", "2.jpg")
        image = self.preprocess(Image.open(img_path))
        scene_name = img_path.split("/")[-2]
        if scene_name in self.panda_target_lists:
            img_path = img_path.strip(".jpg").split("_")
            pair = sorted((int(img_path[-3]), int(img_path[-2])))
            frame = int(img_path[-5])
            scene_index = self.panda_target_lists.index(scene_name)
            traj = torch.concat(
                [
                    torch.tensor(
                        self.panda_traj_set[self.phase][scene_index][0][pair[0]]["traj"]
                    ),
                    torch.tensor(
                        self.panda_traj_set[self.phase][scene_index][0][pair[1]]["traj"]
                    ),
                ],
                dim=0,
            )
            traj = torch.concat(
                [traj, torch.zeros(10, self.max_frame - traj.shape[1] - 1)], dim=1
            )
            frame_s, frame_e = self.get_framerange(
                frame, seq_length=traj.size(1), range=self.range
            )
            traj = traj[:, frame_s:frame_e]
        elif scene_name in self.jrdb_target_lists:
            img_path = img_path.strip(".jpg").split("_")
            pair = sorted((int(img_path[-3]), int(img_path[-2])))
            frame = int(img_path[-5])
            scene_index = self.jrdb_target_lists.index(scene_name)
            traj = torch.concat(
                [
                    torch.tensor(
                        self.jrdb_traj_set[self.phase][scene_index][0][pair[0]]["traj"]
                    ),
                    torch.tensor(
                        self.jrdb_traj_set[self.phase][scene_index][0][pair[1]]["traj"]
                    ),
                ],
                dim=0,
            )
            traj = torch.concat(
                [traj, torch.zeros(10, self.max_frame - traj.shape[1] - 1)], dim=1
            )
            frame_s, frame_e = self.get_framerange(
                frame, seq_length=traj.size(1), range=self.range
            )
            traj = traj[:, frame_s:frame_e]

        return image, traj, label, frame

class Traj_Group_Dataset_panda_size(data.Dataset):

    def __init__(
        self, img_path_json, traj_set, target_lists, phase, max_frame, preprocess, ranges, size
    ):
        self.img_path_json = img_path_json
        self.traj_set = traj_set
        self.target_lists = target_lists
        self.range = ranges
        self.phase = phase
        self.size = size
        self.max_frame = max_frame
        self.preprocess = preprocess
        self.rng = np.random.default_rng()
        self.file_list = []
        data = json.load(open(img_path_json, "r"))
        positive = 0
        negative = 0
        for scene in data:
            if scene in target_lists:
                pair_list = []
                for img_path in data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
                    label = int(img_name[-1])
                    pair = sorted((int(img_name[-3]), int(img_name[-2])))
                    if phase == "val":
                        self.file_list.append(img_path)
                    """if pair in pair_list:
                        continue
                    if phase == "train" or phase == "val":
                        if positive < negative and label==0:
                            continue"""
                    if phase == "train":
                        if positive * 1 < negative and label == 0:
                            continue
                        if label == 1:
                            positive += 1
                        else:
                            negative += 1
                        self.file_list.append(img_path)
                    pair_list.append(pair)
        data_index = random.sample(range(0,len(self.file_list)-1), k=int(len(self.file_list)*(1-size)))
        for i in sorted(data_index,reverse=True):
            self.file_list.pop(i)

    def __len__(self):
        return len(self.file_list)

    def get_framerange(self, frame, seq_length, range):
        if frame - range < 0:
            frame_s = 0
            frame_e = frame + range + (range - frame)
            return frame_s, frame_e
        elif frame + range > seq_length:
            frame_e = seq_length
            frame_s = frame - range - (frame + range - seq_length)
            return frame_s, frame_e
        else:
            frame_s = frame - range
            frame_e = frame + range
            return frame_s, frame_e

    def __getitem__(self, index):
        img_path = self.file_list[index]
        label = int(img_path[-5])
        if not os.path.isfile(img_path):
            img_path = img_path.replace(f"{label}.jpg", "2.jpg")
            if not os.path.isfile(img_path):
                img_name = img_path.strip(".jpg").split("_")
                pair = [int(img_name[-3]), int(img_name[-2])]
                img_path = img_path.replace(
                    f"{pair[0]}_{pair[1]}_2.jpg", f"{pair[1]}_{pair[0]}_{label}.jpg"
                )
                if not os.path.isfile(img_path):
                    img_path = img_path.replace(f"{label}.jpg", "2.jpg")
        image = self.preprocess(Image.open(img_path))
        scene_name = img_path.split("/")[-2]
        img_path = img_path.strip(".jpg").split("_")
        pair = sorted((int(img_path[-3]), int(img_path[-2])))
        frame = int(img_path[-5])
        scene_index = self.target_lists.index(scene_name)
        traj = torch.concat(
            [
                torch.tensor(
                    self.traj_set[self.phase][scene_index][0][pair[0]]["traj"]
                ),
                torch.tensor(
                    self.traj_set[self.phase][scene_index][0][pair[1]]["traj"]
                ),
            ],
            dim=0,
        )
        traj = torch.concat(
            [traj, torch.zeros(10, self.max_frame - traj.shape[1] - 1)], dim=1
        )
        frame_s, frame_e = self.get_framerange(
            frame, seq_length=traj.size(1), range=self.range
        )
        traj = traj[:, frame_s:frame_e]

        return image, traj, label, frame
    
class Traj_Group_Dataset_panda_res(data.Dataset):

    def __init__(
        self, img_path_json, traj_set, target_lists, phase, max_frame, preprocess, ranges, res
    ):
        self.img_path_json = img_path_json
        self.traj_set = traj_set
        self.target_lists = target_lists
        self.range = ranges
        self.phase = phase
        self.scale = res
        self.max_frame = max_frame
        self.preprocess = preprocess
        self.rng = np.random.default_rng()
        self.file_list = []
        data = json.load(open(img_path_json, "r"))
        positive = 0
        negative = 0
        for scene in data:
            if scene in target_lists:
                pair_list = []
                for img_path in data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
                    label = int(img_name[-1])
                    pair = sorted((int(img_name[-3]), int(img_name[-2])))
                    if phase == "val":
                        self.file_list.append(img_path)
                    """if pair in pair_list:
                        continue
                    if phase == "train" or phase == "val":
                        if positive < negative and label==0:
                            continue"""
                    if phase == "train":
                        if positive * 1 < negative and label == 0:
                            continue
                        if label == 1:
                            positive += 1
                        else:
                            negative += 1
                        self.file_list.append(img_path)
                    pair_list.append(pair)

    def __len__(self):
        return len(self.file_list)

    def get_framerange(self, frame, seq_length, range):
        if frame - range < 0:
            frame_s = 0
            frame_e = frame + range + (range - frame)
            return frame_s, frame_e
        elif frame + range > seq_length:
            frame_e = seq_length
            frame_s = frame - range - (frame + range - seq_length)
            return frame_s, frame_e
        else:
            frame_s = frame - range
            frame_e = frame + range
            return frame_s, frame_e

    def __getitem__(self, index):
        img_path = self.file_list[index]
        label = int(img_path[-5])
        if not os.path.isfile(img_path):
            img_path = img_path.replace(f"{label}.jpg", "2.jpg")
            if not os.path.isfile(img_path):
                img_name = img_path.strip(".jpg").split("_")
                pair = [int(img_name[-3]), int(img_name[-2])]
                img_path = img_path.replace(
                    f"{pair[0]}_{pair[1]}_2.jpg", f"{pair[1]}_{pair[0]}_{label}.jpg"
                )
                if not os.path.isfile(img_path):
                    img_path = img_path.replace(f"{label}.jpg", "2.jpg")
        image = Image.open(img_path)
        new_size = (int(image.width*self.scale), int(image.height*self.scale))
        image = image.resize(new_size, Image.Resampling.BILINEAR)
        image = self.preprocess(image)
        scene_name = img_path.split("/")[-2]
        img_path = img_path.strip(".jpg").split("_")
        pair = sorted((int(img_path[-3]), int(img_path[-2])))
        frame = int(img_path[-5])
        scene_index = self.target_lists.index(scene_name)
        traj = torch.concat(
            [
                torch.tensor(
                    self.traj_set[self.phase][scene_index][0][pair[0]]["traj"]
                ),
                torch.tensor(
                    self.traj_set[self.phase][scene_index][0][pair[1]]["traj"]
                ),
            ],
            dim=0,
        )
        traj = torch.concat(
            [traj, torch.zeros(10, self.max_frame - traj.shape[1] - 1)], dim=1
        )
        frame_s, frame_e = self.get_framerange(
            frame, seq_length=traj.size(1), range=self.range
        )
        traj = traj[:, frame_s:frame_e]

        return image, traj, label, frame


class Traj_Group_Dataset_validation_panda(data.Dataset):

    def __init__(
        self, img_path_json, traj_set, target_lists, phase, max_frame, preprocess, range
    ):
        self.img_path_json = img_path_json
        self.traj_set = traj_set
        self.target_lists = target_lists
        self.phase = phase
        self.max_frame = max_frame
        self.preprocess = preprocess
        self.rng = np.random.default_rng()
        self.file_list = []
        self.range = range
        data = json.load(open(img_path_json, "r"))
        positive = 0
        negative = 0
        for scene in data:
            if scene in target_lists:
                pair_list = []
                for img_path in data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
                    label = -1
                    pair = sorted((int(img_name[-3]), int(img_name[-2])))
                    pair_list.append(pair)
                    self.file_list.append(img_path)

    def __len__(self):
        return len(self.file_list)

    def get_framerange(self, frame, seq_length, range):
        if frame - range < 0:
            frame_s = 0
            frame_e = frame + range + (range - frame)
            return frame_s, frame_e
        elif frame + range > seq_length:
            frame_e = seq_length
            frame_s = frame - range - (frame + range - seq_length)
            return frame_s, frame_e
        else:
            frame_s = frame - range
            frame_e = frame + range
            return frame_s, frame_e

    def __getitem__(self, index):
        img_path = self.file_list[index]
        part = img_path[-1]
        if img_path[-5] == "?":
            label = -1
            if not os.path.isfile(img_path):
                img_path = img_path.replace("?.jpg", "2.jpg")
                if not os.path.isfile(img_path):
                    img_path = img_path.replace("2.jpg", "?.jpg")
                    pair_after = (
                        img_path.strip(".jpg").split("_")[-2]
                        + "_"
                        + img_path.strip(".jpg").split("_")[-3]
                    )
                    pair_before = (
                        img_path.strip(".jpg").split("_")[-3]
                        + "_"
                        + img_path.strip(".jpg").split("_")[-2]
                    )
                    img_path = img_path.replace(pair_before, pair_after)
        else:
            label = -1
            if not os.path.isfile(img_path):
                img_path = img_path.replace(f"{label}.jpg", "2.jpg")
        image = self.preprocess(Image.open(img_path))
        scene_name = img_path.split("/")[-2]
        img_path = img_path.strip(".jpg").split("_")
        pair = sorted((int(img_path[-3]), int(img_path[-2])))
        frame = int(img_path[-5])
        scene_index = self.target_lists.index(scene_name)
        traj = torch.concat(
            [
                torch.tensor(self.traj_set[self.phase][scene_index][0][pair[0]]["traj"]),
                torch.tensor(self.traj_set[self.phase][scene_index][0][pair[1]]["traj"]),
            ],
            dim=0,
        )
        traj = torch.concat(
            [traj, torch.zeros(10, self.max_frame - traj.shape[1] - 1)], dim=1
        )
        frame_s, frame_e = self.get_framerange(
            frame, seq_length=traj.size(1), range=self.range
        )
        traj = traj[:, frame_s:frame_e]
        return image, traj, pair, scene_index, frame, label

class Traj_Group_Dataset_validation_panda_res(data.Dataset):

    def __init__(
        self, img_path_json, traj_set, target_lists, phase, max_frame, preprocess, range, res
    ):
        self.img_path_json = img_path_json
        self.traj_set = traj_set
        self.target_lists = target_lists
        self.phase = phase
        self.scale = res
        self.max_frame = max_frame
        self.preprocess = preprocess
        self.rng = np.random.default_rng()
        self.file_list = []
        self.range = range
        data = json.load(open(img_path_json, "r"))
        positive = 0
        negative = 0
        for scene in data:
            if scene in target_lists:
                pair_list = []
                for img_path in data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
                    label = -1
                    pair = sorted((int(img_name[-3]), int(img_name[-2])))
                    pair_list.append(pair)
                    self.file_list.append(img_path)

    def __len__(self):
        return len(self.file_list)

    def get_framerange(self, frame, seq_length, range):
        if frame - range < 0:
            frame_s = 0
            frame_e = frame + range + (range - frame)
            return frame_s, frame_e
        elif frame + range > seq_length:
            frame_e = seq_length
            frame_s = frame - range - (frame + range - seq_length)
            return frame_s, frame_e
        else:
            frame_s = frame - range
            frame_e = frame + range
            return frame_s, frame_e

    def __getitem__(self, index):
        img_path = self.file_list[index]
        part = img_path[-1]
        if img_path[-5] == "?":
            label = -1
            if not os.path.isfile(img_path):
                img_path = img_path.replace("?.jpg", "2.jpg")
                if not os.path.isfile(img_path):
                    img_path = img_path.replace("2.jpg", "?.jpg")
                    pair_after = (
                        img_path.strip(".jpg").split("_")[-2]
                        + "_"
                        + img_path.strip(".jpg").split("_")[-3]
                    )
                    pair_before = (
                        img_path.strip(".jpg").split("_")[-3]
                        + "_"
                        + img_path.strip(".jpg").split("_")[-2]
                    )
                    img_path = img_path.replace(pair_before, pair_after)
        else:
            label = -1
            if not os.path.isfile(img_path):
                img_path = img_path.replace(f"{label}.jpg", "2.jpg")
        image = Image.open(img_path)
        new_size = (int(image.width*self.scale), int(image.height*self.scale))
        image = image.resize(new_size, Image.Resampling.BILINEAR)
        image = self.preprocess(image)
        scene_name = img_path.split("/")[-2]
        img_path = img_path.strip(".jpg").split("_")
        pair = sorted((int(img_path[-3]), int(img_path[-2])))
        frame = int(img_path[-5])
        scene_index = self.target_lists.index(scene_name)
        traj = torch.concat(
            [
                torch.tensor(self.traj_set[self.phase][scene_index][0][pair[0]]["traj"]),
                torch.tensor(self.traj_set[self.phase][scene_index][0][pair[1]]["traj"]),
            ],
            dim=0,
        )
        traj = torch.concat(
            [traj, torch.zeros(10, self.max_frame - traj.shape[1] - 1)], dim=1
        )
        frame_s, frame_e = self.get_framerange(
            frame, seq_length=traj.size(1), range=self.range
        )
        traj = traj[:, frame_s:frame_e]
        return image, traj, pair, scene_index, frame, label
    
class GroupDataset_cafe(data.Dataset):

    def __init__(self, img_path, scene_list, preprocess, phase, size = None, vp = "two_circles"):
        self.scene_list = scene_list
        self.preprocess = preprocess
        self.vp = vp
        self.size = size
        self.degree = np.arange(0, 360, 0.1)
        self.cos = np.cos(np.radians(self.degree))
        self.sin = np.sin(np.radians(self.degree))
        self.phase = phase
        self.file_list = []
        data = json.load(open(img_path, "r"))
        self.root = data["root"]
        for scene in data:
            if scene in scene_list:
                for img_info in data[scene]:
                    self.file_list.append(img_info)
        if size != None:
            data_index = random.sample(range(0,len(self.file_list)-1), k=int(len(self.file_list)*(1-size)))
            for i in sorted(data_index,reverse=True):
                self.file_list.pop(i)

    def __len__(self):

        return len(self.file_list)
    
    def circle(self, tickness, fig1, fig2 ,img):
        for fig in [fig1, fig2]:
            x1 = fig[0]
            y1 = fig[1]
            x2 = fig[2]
            y2 = fig[3]
            center_y = (y1 + y2) / 2
            center_x = (x1 + x2) / 2
            r_x = (x2 - x1) / 2
            r_y = (y2 - y1) / 2
            pos_sin = (r_y * self.sin + center_y).astype(int)
            pos_cos = (r_x * self.cos + center_x).astype(int)
            red = np.array([255, 0, 0])
            for i in range(len(self.cos)):
                if pos_sin[i] > 0 and pos_sin[i] < img.shape[0] and pos_cos[i] > 0 and pos_cos[i] < img.shape[1]:
                    img[pos_sin[i] : pos_sin[i] +  tickness, pos_cos[i] : pos_cos[i] +  tickness] = red
        
        return img
    
    def a_circle(self, tickness, fig1, fig2 ,img):
        x1 = min(fig1[0], fig2[0])
        y1 = min(fig1[1], fig2[1])
        x2 = max(fig1[2], fig2[2])
        y2 = max(fig1[3], fig2[3])
        center_y = (y1 + y2) / 2
        center_x = (x1 + x2) / 2
        r_x = (x2 - x1) / 2
        r_y = (y2 - y1) / 2
        pos_sin = (r_y * self.sin + center_y).astype(int)
        pos_cos = (r_x * self.cos + center_x).astype(int)
        red = np.array([255, 0, 0])
        for i in range(len(self.cos)):
            if pos_sin[i] > 0 and pos_sin[i] < img.shape[0] and pos_cos[i] > 0 and pos_cos[i] < img.shape[1]:
                img[pos_sin[i] : pos_sin[i] +  tickness, pos_cos[i] : pos_cos[i] +  tickness] = red
        
        return img
    
    def mask(self, img_info, fig1, fig2,img):
        data = json.load(open(os.path.join(self.root, img_info[0], img_info[1],"tracks.json"), "r"))
        img_origin = img.copy()
        for fig in data[img_info[2]]["figures"]:
            if fig["id"] == fig1:
                x1 = int(fig["coordinate"][0][0])
                y1 = int(fig["coordinate"][0][1])
                x2 = int(fig["coordinate"][1][0])
                y2 = int(fig["coordinate"][1][1])
                fig_1_bbox = img_origin[y1:y2,x1:x2]
                fig1_c = [x1,y1,x2,y2]
            elif fig["id"] == fig2:
                x1 = int(fig["coordinate"][0][0])
                y1 = int(fig["coordinate"][0][1])
                x2 = int(fig["coordinate"][1][0])
                y2 = int(fig["coordinate"][1][1])
                fig_2_bbox = img_origin[y1:y2,x1:x2]
                fig2_c = [x1,y1,x2,y2]
            else:
                x1 = int(fig["coordinate"][0][0])
                y1 = int(fig["coordinate"][0][1])
                x2 = int(fig["coordinate"][1][0])
                y2 = int(fig["coordinate"][1][1])
                black = np.array([0, 0, 0])
                if y1 > 0 and y2 < img.shape[0] and x1 > 0 and x2 < img.shape[1]:
                    img[y1 : y2 , x1 : x2] = black
        img[fig1_c[1]:fig1_c[3],fig1_c[0]:fig1_c[2]] = fig_1_bbox
        img[fig2_c[1]:fig2_c[3],fig2_c[0]:fig2_c[2]] = fig_2_bbox
        
        return img
    
    def group_crop(self, fig1, fig2, img):
        x1_min = np.min(np.array([fig1[0], fig2[0]]))
        x2_max = np.max(np.array([fig1[2], fig2[2]]))
        y1_min = np.min(np.array([fig1[1], fig2[1]]))
        y2_max = np.max(np.array([fig1[3], fig2[3]])) 
        center_y = (y1_min + y2_max) // 2
        center_x = (x1_min + x2_max) // 2
        if center_x + img.shape[0]//2 > img.shape[1] :
            img = img[:,int(center_x - img.shape[0]//2 - (center_x + img.shape[0]//2-img.shape[1])):]
        elif center_x - img.shape[0]//2 < 0 :
            img = img[:,0:int(center_x + img.shape[0]//2 + (img.shape[0]//2-center_x))]
        else:
            img = img[:,int(center_x-img.shape[0]//2):int(center_x + img.shape[0]//2)]
        return img

    def __getitem__(self, index):

        img_info = self.file_list[index].split("_")
        img_path = os.path.join(self.root, img_info[0], img_info[1], "images/frames_%s.jpg" % img_info[2])
        label = int(img_info[5])
        fig_1_coordinate = [int(i) for i in img_info[6:10]]
        fig_2_coordinate = [int(i) for i in img_info[10:14]]
        img = Image.open(os.path.join(img_path))
        img = np.array(img)
        
        if self.vp == "two_circles":
            img = self.circle(5 ,fig_1_coordinate, fig_2_coordinate, img)
        elif self.vp == "no_prompt":
            pass
        elif self.vp == "a_circle":
            img = self.a_circle(5 ,fig_1_coordinate, fig_2_coordinate, img)
        elif self.vp == "mask":
            img = self.mask(img_info, int(img_info[3]), int(img_info[4]), img)
            
        img = self.group_crop(fig_1_coordinate, fig_2_coordinate, img)
        img = Image.fromarray(img)
        img = self.preprocess(img)

        return img, label
    
def create_logits(x1, x2, logit_scale):
    x1 = x1 / x1.norm(dim=-1, keepdim=True)
    x2 = x2 / x2.norm(dim=-1, keepdim=True)

    # cosine similarity as logits
    logits_per_x1 = logit_scale * x1 @ x2.t()
    logits_per_x2 = logit_scale * x2 @ x1.t()

    # shape = [global_batch_size, global_batch_size]
    return logits_per_x1, logits_per_x2