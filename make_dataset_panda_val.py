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
save_path = os.path.join(dataset_config.panda_save_path, "val_twored/")
id_list_path = "./dataset/id_panda/id_dict_val_panda.json"

if not os.path.isdir(save_path):
    os.mkdir(save_path)

ann_list = ["01_University_Canteen"]
height_width = {"01_University_Canteen": {"height": 15052, "width": 26753}}


class Make_data_list_panda:
    """
    Class to preprocess and save the Panda dataset

    Attributes
    ------------
    group_gt_path : str
        Path to the directory containing the JSON file with ground truth group annotations
    img_path : str
        Path to the directory containing the images
    ann_path : str
        Path to the directory containing the JSON file with individual annotations
    ann_list : list
        List of scene names that are the target for processing
    save_path : str
        Path to the directory where preprocessed images will be stored
    id_list_path : str
        Path to the list of IDs for each individual
    height_width : dict
        Dictionary containing the resolution for each scene
    """
    def __init__(
        self,
        group_gt_path,
        img_path,
        ann_path,
        ann_list,
        save_path,
        id_list_path,
        height_width,
    ):
        self.grop_gt_path = group_gt_path
        self.img_path = img_path
        self.ann_path = ann_path
        self.ann_list = ann_list
        self.save_path = save_path
        self.id_dict = json.load(open(id_list_path, "r"))
        self.height_width = height_width

    def get_same_group(self, ps_id, scene):
        """Function to find individuals in the same group"""
        group_path = os.path.join(GROUP_GT_PATH, scene + ".json")
        same_group = []
        with open(group_path, "r") as f:
            data = json.load(f)
        for group in data:
            members = group["members"]
            if ps_id in members:
                same_group += members
                same_group.remove(ps_id)
        return set(same_group)

    def get_nearest_sample(
        self, phase, all_pos, ps_id, n_sample, id_list, same_group=None
    ):
        """Function to extract individuals near the target"""
        res = []
        dis = {}
        target_y = abs(all_pos[ps_id][1] + all_pos[ps_id][3]) / 2
        target_x = abs(all_pos[ps_id][0] + all_pos[ps_id][2]) / 2
        for i, ps in all_pos.items():
            if i == ps_id or i in id_list[str(ps_id)]:
                continue
            if phase == "train":
                if i in same_group:
                    continue
            x = abs(ps[0] + ps[2]) / 2
            y = abs(ps[1] + ps[3]) / 2
            distance = (target_x - x) ** 2 + (target_y - y) ** 2
            dis[i] = distance
        # dis = sorted(dis.items(), reverse=True)
        dis = sorted(dis.items(), key=lambda x: x[1])
        for key, val in dis[:n_sample]:
            res.append(key)
        return res

    def get_all_pos(self, info, height, width):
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

    def red_circle(self, pos, img, sin, cos, height, width):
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
            if (
                pos_sin[i] > 0
                and pos_sin[i] < height
                and pos_cos[i] > 0
                and pos_cos[i] < width
            ):
                img[pos_sin[i] : pos_sin[i] + 10, pos_cos[i] : pos_cos[i] + 10] = red
        return img

    def get_all_occ_state(self, info):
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

    def make_rectangule(self, x1, x2, y1, y2, height, width):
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

    def make_datast(self, phase):
        degree = np.arange(0, 360, 0.1)
        cos = np.cos(np.radians(degree))
        sin = np.sin(np.radians(degree))

        result = {}

        for scene_id, scene_name in enumerate(self.ann_list):
            # Get the list of images
            img_dir_path = os.path.join(self.img_path, scene_name)
            store_path = os.path.join(self.save_path, scene_name)
            # Load track annotations
            ann_track = os.path.join(self.ann_path, scene_name, "tracks_4_clip.json")
            data = json.load(open(ann_track, "r"))
            # Get the resolution of the image
            height = self.height_width[scene_name]["height"]
            width = self.height_width[scene_name]["width"]
            result[scene_name] = []

            for img_name, info in tqdm(data.items()):
                # Preprocess
                cropped_pairs = []
                tmp1 = img_name.split("_")
                frame_id = tmp1[-1].split(".")[0]
                img_path = os.path.join(img_dir_path, img_name)

                all_pos = self.get_all_pos(info, height, width)
                all_occ = self.get_all_occ_state(info)

                # Draw a red circle on each individual, crop the image, and save it
                for ps in info:
                    # Identify target pairs
                    if phase == "train":
                        same_group = self.get_same_group(ps["id"], scene_name)
                        neg_samples = self.get_nearest_sample(
                            phase,
                            all_pos,
                            ps["id"],
                            n_sample=1,
                            id_list=self.id_dict[str(scene_id)],
                            same_group=same_group,
                        )
                    elif phase == "val":
                        neg_samples = self.get_nearest_sample(
                            phase,
                            all_pos,
                            ps["id"],
                            n_sample=2,
                            id_list=self.id_dict[str(scene_id)],
                        )
                    # Identify target locations
                    target_y = (
                        abs(all_pos[ps["id"]][1] + all_pos[ps["id"]][3]) / 2
                    ) / height
                    target_x = (
                        abs(all_pos[ps["id"]][0] + all_pos[ps["id"]][2]) / 2
                    ) / width
                    target_pos = all_pos[ps["id"]]

                    # Negative sample
                    for person in neg_samples:
                        if not person in all_pos:
                            continue
                        pair = [
                            self.id_dict[str(scene_id)][str(ps["id"])][0],
                            self.id_dict[str(scene_id)][str(person)][0],
                        ]
                        pair.sort()
                        if pair in cropped_pairs:
                            continue
                        else:
                            cropped_pairs.append(pair)

                        # # Exclude candidates from the list if the distance between the negative sample and the target individual is too large
                        person_pos = all_pos[person]
                        x = (abs(person_pos[0] + person_pos[2]) / 2) / width
                        y = (abs(person_pos[1] + person_pos[3]) / 2) / height
                        distance = sqrt((target_x - x) ** 2 + (target_y - y) ** 2)
                        if distance > 0.2:
                            continue

                        if all_pos[ps["id"]] == all_pos[person]:
                            continue

                        if phase == "val":
                            if not os.path.isfile(
                                os.path.join(
                                    store_path,
                                    f"{scene_name}_frame_{frame_id}_person_{ps["id"]}_{person}_?.jpg",
                                )
                            ):
                                if not os.path.isfile(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{person}_{ps["id"]}_?.jpg",
                                    )
                                ):
                                    pass
                            result[scene_name].append(
                                os.path.join(
                                    store_path,
                                    f"{scene_name}_frame_{frame_id}_person_{ps["id"]}_{person}_?.jpg",
                                )
                            )
                        elif phase == "train":
                            if all_occ[ps["id"]] != 1 and all_occ[person] != 1:
                                result[scene_name].append(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{ps["id"]}_{person}_0.jpg",
                                    )
                                )
                            else:
                                result[scene_name].append(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{ps["id"]}_{person}_1.jpg",
                                    )
                                )

                    # Postive(onlytrain)
                    if phase == "train":
                        for person in same_group:
                            if (
                                os.path.isfile(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{ps["id"]}_{person}_?.jpg",
                                    )
                                )
                                or os.path.isfile(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{ps["id"]}_{person}_1.jpg",
                                    )
                                )
                                or os.path.isfile(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{ps["id"]}_{person}_2.jpg",
                                    )
                                )
                                or os.path.isfile(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{ps["id"]}_{person}_0.jpg",
                                    )
                                )
                            ):
                                continue
                            if (
                                os.path.isfile(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{person}_{ps["id"]}_?.jpg",
                                    )
                                )
                                or os.path.isfile(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{person}_{ps["id"]}_1.jpg",
                                    )
                                )
                                or os.path.isfile(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{person}_{ps["id"]}_2.jpg",
                                    )
                                )
                                or os.path.isfile(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{person}_{ps["id"]}_0.jpg",
                                    )
                                )
                            ):
                                continue
                            if not person in all_pos:
                                continue
                            pair = [
                                self.id_dict[str(scene_id)][str(ps["id"])][0],
                                self.id_dict[str(scene_id)][str(person)][0],
                            ]
                            pair.sort()
                            if pair in cropped_pairs:
                                continue
                            else:
                                cropped_pairs.append(pair)

                            person_pos = all_pos[person]
                            x = (abs(person_pos[0] + person_pos[2]) / 2) / width
                            y = (abs(person_pos[1] + person_pos[3]) / 2) / height
                            distance = sqrt((target_x - x) ** 2 + (target_y - y) ** 2)
                            if distance > 0.2:
                                continue

                            if all_pos[ps["id"]] == all_pos[person]:
                                continue

                            if phase == "val":
                                result[scene_name].append(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{ps["id"]}_{person}_?.jpg",
                                    )
                                )
                            elif phase == "train":
                                if all_occ[ps["id"]] != 1 and all_occ[person] != 1:
                                    result[scene_name].append(
                                        os.path.join(
                                            store_path,
                                            f"{scene_name}_frame_{frame_id}_person_{ps["id"]}_{person}_1.jpg",
                                        )
                                    )
                                else:
                                    result[scene_name].append(
                                        os.path.join(
                                            store_path,
                                            f"{scene_name}_frame_{frame_id}_person_{ps["id"]}_{person}_2.jpg",
                                        )
                                    )

        if phase == "train":
            json.dump(
                result,
                open("./PANDA/train/imag_path_notrandom_full_2.json", "w"),
                indent=2,
            )
        elif phase == "val":
            json.dump(
                result,
                open("./dataset/panda_imglist/val/imag_path_val_two_red.json", "w"),
                indent=2,
            )


if not os.path.isdir("./dataset/panda_imglist/val/"):
    os.makedirs("./dataset/panda_imglist/val/")
get_data = Make_data_list_panda(
    group_gt_path=GROUP_GT_PATH,
    img_path=img_path,
    ann_path=ann_path,
    ann_list=ann_list,
    save_path=save_path,
    id_list_path=id_list_path,
    height_width=height_width,
)
get_data.make_datast(phase="val")


class Make_data_panda:

    def __init__(
        self,
        group_gt_path,
        img_path,
        ann_path,
        ann_list,
        save_path,
        id_list_path,
        height_width,
    ):
        self.grop_gt_path = group_gt_path
        self.img_path = img_path
        self.ann_path = ann_path
        self.ann_list = ann_list
        self.save_path = save_path
        self.id_dict = json.load(open(id_list_path, "r"))
        self.height_width = height_width

    def get_same_group(self, ps_id, scene):
        group_path = os.path.join(GROUP_GT_PATH, scene + ".json")
        same_group = []
        with open(group_path, "r") as f:
            data = json.load(f)
        for group in data:
            members = group["members"]
            if ps_id in members:
                same_group += members
                same_group.remove(ps_id)
        return set(same_group)

    def get_nearest_sample(
        self, phase, all_pos, ps_id, n_sample, id_list, same_group=None
    ):
        """Function to extract individuals near the target"""
        res = []
        dis = {}
        target_y = abs(all_pos[ps_id][1] + all_pos[ps_id][3]) / 2
        target_x = abs(all_pos[ps_id][0] + all_pos[ps_id][2]) / 2
        for i, ps in all_pos.items():
            if i == ps_id or i in id_list[str(ps_id)]:
                continue
            if phase == "train":
                if i in same_group:
                    continue
            x = abs(ps[0] + ps[2]) / 2
            y = abs(ps[1] + ps[3]) / 2
            distance = (target_x - x) ** 2 + (target_y - y) ** 2
            dis[i] = distance
        # dis = sorted(dis.items(), reverse=True)
        dis = sorted(dis.items(), key=lambda x: x[1])
        for key, val in dis[:n_sample]:
            res.append(key)
        return res

    def get_all_pos(self, info, height, width):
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

    def red_circle(self, pos, img, sin, cos, height, width):
        """Function to draw redcircles"""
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
            if (
                pos_sin[i] > 0
                and pos_sin[i] < height
                and pos_cos[i] > 0
                and pos_cos[i] < width
            ):
                img[pos_sin[i] : pos_sin[i] + 10, pos_cos[i] : pos_cos[i] + 10] = red
        return img

    def get_all_occ_state(self, info):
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

    def make_rectangule(self, x1, x2, y1, y2, height, width):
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

    def make_datast(self, phase):
        degree = np.arange(0, 360, 0.1)
        cos = np.cos(np.radians(degree))
        sin = np.sin(np.radians(degree))

        for scene_id, scene_name in enumerate(self.ann_list[0:3]):
            img_dir_path = os.path.join(self.img_path, scene_name)
            store_path = os.path.join(self.save_path, scene_name)
            if not os.path.isdir(store_path):
                os.mkdir(store_path)
            # Load track annotations
            ann_track = os.path.join(self.ann_path, scene_name, "tracks_4_clip.json")
            data = json.load(open(ann_track, "r"))
            height = self.height_width[scene_name]["height"]
            width = self.height_width[scene_name]["width"]

            for img_name, info in tqdm(data.items()):
                # Preprocess
                cropped_pairs = []
                tmp1 = img_name.split("_")
                frame_id = tmp1[-1].split(".")[0]
                img_path = os.path.join(img_dir_path, img_name)

                img = cv2.imread(img_path)
                img_mask_all = img.copy()
                all_pos = self.get_all_pos(info, height, width)
                all_occ = self.get_all_occ_state(info)

                # Draw a red circle on each individual, crop the image, and save it
                for ps in tqdm(info):
                    # Identify target pairs
                    if phase == "train":
                        same_group = self.get_same_group(ps["id"], scene_name)
                        neg_samples = self.get_nearest_sample(
                            phase,
                            all_pos,
                            ps["id"],
                            n_sample=1,
                            id_list=self.id_dict[str(scene_id)],
                            same_group=same_group,
                        )
                    elif phase == "val":
                        neg_samples = self.get_nearest_sample(
                            phase,
                            all_pos,
                            ps["id"],
                            n_sample=2,
                            id_list=self.id_dict[str(scene_id)],
                        )
                    target_y = (
                        abs(all_pos[ps["id"]][1] + all_pos[ps["id"]][3]) / 2
                    ) / height
                    target_x = (
                        abs(all_pos[ps["id"]][0] + all_pos[ps["id"]][2]) / 2
                    ) / width
                    target_pos = all_pos[ps["id"]]

                    # Negative
                    for person in neg_samples:
                        if (
                            os.path.isfile(
                                os.path.join(
                                    store_path,
                                    f"{scene_name}_frame_{frame_id}_person_{ps['id']}_{person}_?.jpg",
                                )
                            )
                            or os.path.isfile(
                                os.path.join(
                                    store_path,
                                    f"{scene_name}_frame_{frame_id}_person_{ps['id']}_{person}_1.jpg",
                                )
                            )
                            or os.path.isfile(
                                os.path.join(
                                    store_path,
                                    f"{scene_name}_frame_{frame_id}_person_{ps['id']}_{person}_2.jpg",
                                )
                            )
                            or os.path.isfile(
                                os.path.join(
                                    store_path,
                                    f"{scene_name}_frame_{frame_id}_person_{ps['id']}_{person}_0.jpg",
                                )
                            )
                        ):
                            continue
                        if (
                            os.path.isfile(
                                os.path.join(
                                    store_path,
                                    f"{scene_name}_frame_{frame_id}_person_{person}_{ps['id']}_?.jpg",
                                )
                            )
                            or os.path.isfile(
                                os.path.join(
                                    store_path,
                                    f"{scene_name}_frame_{frame_id}_person_{person}_{ps['id']}_1.jpg",
                                )
                            )
                            or os.path.isfile(
                                os.path.join(
                                    store_path,
                                    f"{scene_name}_frame_{frame_id}_person_{person}_{ps['id']}_2.jpg",
                                )
                            )
                            or os.path.isfile(
                                os.path.join(
                                    store_path,
                                    f"{scene_name}_frame_{frame_id}_person_{person}_{ps['id']}_0.jpg",
                                )
                            )
                        ):
                            continue
                        if not person in all_pos:
                            continue
                        pair = [
                            self.id_dict[str(scene_id)][str(ps["id"])][0],
                            self.id_dict[str(scene_id)][str(person)][0],
                        ]
                        pair.sort()
                        if pair in cropped_pairs:
                            continue
                        else:
                            cropped_pairs.append(pair)

                        # Exclude candidates from the list if the distance between the negative sample and the target individual is too large
                        person_pos = all_pos[person]
                        x = (abs(person_pos[0] + person_pos[2]) / 2) / width
                        y = (abs(person_pos[1] + person_pos[3]) / 2) / height
                        distance = sqrt((target_x - x) ** 2 + (target_y - y) ** 2)
                        if distance > 0.2:
                            continue

                        if all_pos[ps["id"]] == all_pos[person]:
                            continue

                        img_revise = img.copy()
                        img_mask = img_mask_all.copy()
                        for x in [all_pos[ps["id"]], all_pos[person]]:
                            img_mask = self.red_circle(
                                x, img_mask, sin, cos, height, width
                            )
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
                        crop_y1, crop_y2, crop_x1, crop_x2 = self.make_rectangule(
                            crop_x1, crop_x2, crop_y1, crop_y2, height, width
                        )

                        cropped = img_mask[crop_y1:crop_y2, crop_x1:crop_x2]
                        cropped = np.array(cropped)
                        cropped = cropped[:, :, ::-1]
                        cropped = Image.fromarray(cropped)
                        cropped = cropped.resize((336, 336), Image.BICUBIC)

                        if phase == "val":
                            cropped.save(
                                os.path.join(
                                    store_path,
                                    f"{scene_name}_frame_{frame_id}_person_{ps['id']}_{person}_?.jpg",
                                )
                            )
                        elif phase == "train":
                            if all_occ[ps["id"]] != 1 and all_occ[person] != 1:
                                cropped.save(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{ps['id']}_{person}_0.jpg",
                                    )
                                )
                            else:
                                cropped.save(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{ps['id']}_{person}_2.jpg",
                                    )
                                )

                    # Postive
                    if phase == "train":
                        for person in same_group:
                            if (
                                os.path.isfile(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{ps['id']}_{person}_?.jpg",
                                    )
                                )
                                or os.path.isfile(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{ps['id']}_{person}_1.jpg",
                                    )
                                )
                                or os.path.isfile(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{ps['id']}_{person}_2.jpg",
                                    )
                                )
                                or os.path.isfile(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{ps['id']}_{person}_0.jpg",
                                    )
                                )
                            ):
                                continue
                            if (
                                os.path.isfile(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{person}_{ps['id']}_?.jpg",
                                    )
                                )
                                or os.path.isfile(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{person}_{ps['id']}_1.jpg",
                                    )
                                )
                                or os.path.isfile(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{person}_{ps['id']}_2.jpg",
                                    )
                                )
                                or os.path.isfile(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{person}_{ps['id']}_0.jpg",
                                    )
                                )
                            ):
                                continue
                            if not person in all_pos:
                                continue
                            pair = [
                                self.id_dict[str(scene_id)][str(ps["id"])][0],
                                self.id_dict[str(scene_id)][str(person)][0],
                            ]
                            pair.sort()
                            if pair in cropped_pairs:
                                continue
                            else:
                                cropped_pairs.append(pair)

                            person_pos = all_pos[person]
                            x = (abs(person_pos[0] + person_pos[2]) / 2) / width
                            y = (abs(person_pos[1] + person_pos[3]) / 2) / height
                            distance = sqrt((target_x - x) ** 2 + (target_y - y) ** 2)
                            if distance > 0.2:
                                continue

                            if all_pos[ps["id"]] == all_pos[person]:
                                continue

                            img_mask = img_mask_all.copy()
                            for x in [all_pos[ps["id"]], all_pos[person]]:
                                img_mask = self.red_circle(x, img_mask, sin, cos,height,width)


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
                            crop_y1, crop_y2, crop_x1, crop_x2 = self.make_rectangule(
                                crop_x1, crop_x2, crop_y1, crop_y2, height, width
                            )

                            cropped = img_mask[crop_y1:crop_y2, crop_x1:crop_x2]
                            cropped = np.array(cropped)
                            cropped = cropped[:, :, ::-1]
                            cropped = Image.fromarray(cropped)
                            cropped = cropped.resize((336, 336), Image.BICUBIC)

                            if phase == "val":
                                cropped.save(
                                    os.path.join(
                                        store_path,
                                        f"{scene_name}_frame_{frame_id}_person_{ps['id']}_{person}_?.jpg",
                                    )
                                )
                            elif phase == "train":
                                if all_occ[ps["id"]] != 1 and all_occ[person] != 1:
                                    cropped.save(
                                        os.path.join(
                                            store_path,
                                            f"{scene_name}_frame_{frame_id}_person_{ps['id']}_{person}_1.jpg",
                                        )
                                    )
                                else:
                                    cropped.save(
                                        os.path.join(
                                            store_path,
                                            f"{scene_name}_frame_{frame_id}_person_{ps['id']}_{person}_2.jpg",
                                        )
                                    )


get_data = Make_data_panda(
    group_gt_path=GROUP_GT_PATH,
    img_path=img_path,
    ann_path=ann_path,
    ann_list=ann_list,
    save_path=save_path,
    id_list_path=id_list_path,
    height_width=height_width,
)
get_data.make_datast(phase="val")
