import json
import os
import dataset_config

GROUP_GT_PATH = os.path.join(
    dataset_config.panda_root_path,
    "PANDA_Video_groups_and_interactions/train/group_annotation/annotator_1",
)
imgs_path = os.path.join(dataset_config.panda_root_path, "video_train/")
ann_path = os.path.join(dataset_config.panda_root_path, "video_annos")
save_path = "./dataset/panda_annotation/video_annos"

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

# Collect trajectory annotation data

for scene in ann_list:
    tracks_4_clip = {}
    path = os.path.join(ann_path, scene, "tracks.json")
    img_path = os.path.join(imgs_path, scene)
    img_list = sorted(os.listdir(img_path))
    with open(path, "r") as f:
        data = json.load(f)
    for ps_info in data:
        for frames in ps_info["frames"]:
            frame_id = frames["frame id"]
            frame_name = img_list[frame_id - 1]
            if not frame_name in tracks_4_clip:
                tracks_4_clip[frame_name] = [
                    {
                        "id": ps_info["track id"],
                        "rect": frames["rect"],
                        "occlusin": frames["occlusion"],
                    }
                ]
            else:
                tracks_4_clip[frame_name].append(
                    {
                        "id": ps_info["track id"],
                        "rect": frames["rect"],
                        "occlusin": frames["occlusion"],
                    }
                )
    # tracks_4_clip = sorted(tracks_4_clip)
    if not os.path.isdir(os.path.join(save_path, scene)):
        os.makedirs(os.path.join(save_path, scene))
    with open(os.path.join(save_path, scene, "tracks_4_clip.json"), "w") as f:
        json.dump(tracks_4_clip, f, indent=2)

# Collect group annotations

save_path = "./dataset/panda_annotation/grouping_annotation_train"


def make_gt_group(gt_path, save_path):
    """
    Function to convert the existing ground truth (GT) JSON file into a processable format

    Parameters
    ----------
    gt_path : str
        Path to the directory containing the existing GT JSON files
    save_path : str
        Path to the directory where the converted JSON files will be stored

    Returns
    -------
    None
    """
    file_list = os.listdir(gt_path) 

    for file in file_list:
        result = []  
        data = json.load(
            open(os.path.join(gt_path, file), "r")
        )  
        for group_id, group in enumerate(data):
            group_info = {"group_id": group_id, "group_type": "useless", "person": []}
            for member in group["members"]:
                group_info["person"].append(
                    {"idx": member, "gender": "useless", "age": "useless"}
                )
            result.append(group_info)
        if not os.path.isdir(save_path):
            os.makedirs(save_path)
        json.dump(
            result, open(os.path.join(save_path, file), "w"), indent=2
        ) 


make_gt_group(GROUP_GT_PATH, save_path)

# Collect trajectory annotation data
save_path = "./dataset/panda_annotation/video_annos"


def make_gt_track(gt_path, save_path):
    """
    Function to convert the contents of an existing ground truth (GT) JSON file into a processable format.

    Parameters
    ----------
    gt_path : str
        Path to the directory containing the existing GT JSON files
    save_path : str
        Path to the directory where the converted JSON files will be stored

    Returns
    -------
    None
    """

    file_list = os.listdir(gt_path)  

    for file in file_list:
        result = []  
        if not os.path.isdir(os.path.join(save_path, file)):
            os.makedirs(os.path.join(save_path, file))
        data = json.load(
            open(os.path.join(gt_path, file, "tracks.json"), "r")
        ) 
        for ps in data:
            ps_info = {
                "track id": ps["track id"],
                "frames": [],
            }
            for frame in ps["frames"]:
                if frame["face orientation"] == "":
                    frame["face orientation"] = " "
                ps_info["frames"].append(frame)
            result.append(ps_info)
        json.dump(
            result,
            open(os.path.join(save_path, file, "tracks_new.json"), "w"),
            indent=2,
        )


make_gt_track(ann_path, save_path)

from einops import repeat
import os
import copy
from model.predata import jrdb_person_analysis, jrdb_group_analysis
import numpy as np
import tqdm as tqdm
import json
import torch.utils.data as data


# Verify the presence of the same individual with different IDs by matching trajectories
train_list = [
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
val_list = ["01_University_Canteen"]
READ_DATA_PATH_PERSON = "./dataset/panda_annotation/video_annos"
READ_DATA_PATH_GROUP = "./dataset/panda_annotation/grouping_annotation_train"
save_path = "./dataset/id_panda/"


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


get_traj = Get_preson_traj_group(READ_DATA_PATH_PERSON, READ_DATA_PATH_GROUP)
traj_set = get_traj(train_list, val_list)

if not os.path.isdir(save_path):
    os.makedirs(save_path)
for phase in ["train", "val"]:
    result = {}
    for scene_id in range(len(traj_set[phase])):
        result[scene_id] = {}
        for i in traj_set[phase][scene_id][0].keys():
            result[scene_id][i] = []
            for j in traj_set[phase][scene_id][0].keys():
                count = np.count_nonzero(
                    (
                        traj_set[phase][scene_id][0][i]["traj"]
                        == traj_set[phase][scene_id][0][j]["traj"]
                    )
                    == 0
                )
                if count == 0:
                    result[scene_id][i].append(j)
    if phase == "train":
        json.dump(
            result,
            open(os.path.join(save_path, "id_dict_train_panda.json"), "w"),
            indent=2,
        )
    elif phase == "val":
        json.dump(
            result,
            open(os.path.join(save_path, "id_dict_val_panda.json"), "w"),
            indent=2,
        )
