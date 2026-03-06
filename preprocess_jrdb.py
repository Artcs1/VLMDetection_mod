import numpy as np
import dataset_config
import json
import os
import tqdm

#label_path = os.path.join(dataset_config.jrdb_root_path, "labels/labels_2d_stitched/")
label_path = os.path.join(dataset_config.jrdb_root_path, "labels/labels_2d_social_test/")
img_path = os.path.join(dataset_config.jrdb_root_path, "images/image_stitched/")

# Although referred to as 'train_list' here, it will be split into 'train' and 'val' sets for training and evaluation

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
#    "clark-center-2019-02-28_1",
#    "gates-ai-lab-2019-02-08_0",
#    "huang-2-2019-01-25_0",
#    "meyer-green-2019-03-16_0",
#    "nvidia-aud-2019-04-18_0",
#    "tressider-2019-03-16_1",
#    "tressider-2019-04-26_2",
#]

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

# Collect keyframes from the JRDB dataset at every 15 frames
dir_name_train = "./dataset/JRDB/images/image_stitched_key/"
if not os.path.isdir(dir_name_train):
    os.makedirs(dir_name_train)
dir_name_key = "./dataset/JRDB/train_labels/labels_2d_stitched_key/"
if not os.path.isdir(dir_name_key):
    os.makedirs(dir_name_key)
for ith, f_train in enumerate(train_list):
    imgs_folder = img_path + f_train
    label_file = label_path + f_train + ".json"
    # read labels
    dir_name = dir_name_train + f_train
    if not os.path.isdir(dir_name):
        os.makedirs(dir_name)
    file_name = dir_name_key + f_train + ".json"
    new_ana = {"labels": {}}
    with open(label_file, "r") as f:
        data = json.load(f)
        ls = data["labels"]
        frames = len(ls)
        for k in ls:
            ls[k] = (k, ls[k])
        frame_sq = [ls[k] for k in ls]
        frame_sq.sort(key=lambda k: k[0])
        frame_sq = [frame_sq[i] for i in range(15, len(frame_sq), 15)]
        for i, t_img in enumerate(frame_sq):
            readimg = imgs_folder + "/" + t_img[0]
            strscene = "%02d" % int(ith + 1)
            strframe = "%03d" % (i + 1)
            os.system(f"cp {readimg} {dir_name}/SEQ_{strscene}_{strframe}.jpg")
            if t_img[0] not in new_ana["labels"].keys():
                tstr = strframe + ".jpg"
                new_ana["labels"][tstr] = t_img[1]
            json_data = json.dumps(new_ana)
            with open(f"{file_name}", "w") as f_six:
                f_six.write(json_data)

# Collect annotation data required for the model

label_path = "./dataset/JRDB/train_labels/labels_2d_stitched_key/"
img_path = "./dataset/JRDB/images/image_stitched_key/"

storepath = "./dataset/jrdb_annotation/video_annos/"
w = 3760.0
h = 480.0
for ith, imgfolder in enumerate(train_list):
    res = {}
    dir_name = storepath + imgfolder
    if not os.path.isdir(dir_name):
        os.makedirs(dir_name)
    t_anapath = label_path + imgfolder + ".json"
    with open(t_anapath, "r") as load_f:
        data = json.load(load_f)
        lbs = data["labels"]
        for frame in lbs:
            fmid = int(frame.split(".")[0])
            for ps in lbs[frame]:
                psid = int(ps["label_id"].split(":")[1])
                loclist = ps["box"]
                x1 = (loclist[0]) / w
                y1 = (loclist[1]) / h
                x2 = (loclist[0] + loclist[2]) / w
                y2 = (loclist[1] + loclist[3]) / h

                occ = ps["attributes"]["occlusion"]
                frame_info = {
                    "frame id": fmid,
                    "rect": {"tl": {"y": y1, "x": x1}, "br": {"y": y2, "x": x2}},
                    "face orientation": " ",
                    "occlusion": occ,
                }
                if psid not in res.keys():
                    res[psid] = {"track id": psid, "frames": [frame_info]}
                else:
                    res[psid]["frames"].append(frame_info)
    ress = []
    for _ in res:
        ress.append(res[_])
    json_data = json.dumps(ress)
    final_name = dir_name + "/tracks_new.json"
    with open(final_name, "w") as f_six:
        f_six.write(json_data)

# Collect annotation data required for the model

storepath = "./dataset/jrdb_annotation/grouping_annotation_train/"
if not os.path.exists(storepath):
    os.makedirs(storepath)
for ith, imgfolder in enumerate(train_list):
    res = {}
    t_anapath = label_path + imgfolder + ".json"
    with open(t_anapath, "r") as load_f:
        data = json.load(load_f)
        lbs = data["labels"]
        pslist = []
        for frame in lbs:
            fmid = int(frame.split(".")[0])
            for ps in lbs[frame]:
                psid = int(ps["label_id"].split(":")[1])
                groupid = ps["social_group"]["cluster_ID"]
                psinfo = {"idx": psid, "gender": "useless", "age": "useless"}
                if groupid not in res.keys():
                    res[groupid] = {
                        "group_id": groupid,
                        "group_type": "useless",
                        "person": [psinfo],
                    }
                    pslist.append(psid)
                elif psid not in pslist:
                    res[groupid]["person"].append(psinfo)
                    pslist.append(psid)
    ress = []
    for _ in res:
        ress.append(res[_])
    json_data = json.dumps(ress)
    final_name = storepath + imgfolder + ".json"
    with open(final_name, "w") as f_six:
        f_six.write(json_data)

# Collect annotation data required for the model

label_path = "./dataset/JRDB/train_labels/labels_2d_stitched_key/"
storepath = "./dataset/jrdb_annotation/video_annos/"
w = 3760.0
h = 480.0
for ith, imgfolder in tqdm.tqdm(enumerate(train_list)):
    res = {}
    dir_name = storepath + imgfolder
    if not os.path.isdir(dir_name):
        os.makedirs(dir_name)
    t_anapath = label_path + imgfolder + ".json"
    with open(t_anapath, "r") as load_f:
        data = json.load(load_f)
        lbs = data["labels"]
        for frame in lbs:
            fmid = int(frame.split(".")[0])  # frame number
            for ps in lbs[frame]:
                psid = int(ps["label_id"].split(":")[1])
                loclist = ps["box"]
                x1 = (loclist[0]) / w
                y1 = (loclist[1]) / h
                x2 = (loclist[0] + loclist[2]) / w
                y2 = (loclist[1] + loclist[3]) / h

                occ = ps["attributes"]["occlusion"]
                group_id = ps["social_group"]["cluster_ID"]
                frame_info = {
                    "id": psid,
                    "rect": {"tl": {"y": y1, "x": x1}, "br": {"y": y2, "x": x2}},
                    "cluster_ID": group_id,
                    "occlusion": occ,
                }
                if fmid not in res.keys():
                    res[fmid] = {"info": [frame_info]}
                else:
                    res[fmid]["info"].append(frame_info)
    ress = []
    for _ in res:
        ress.append(res[_])
    json_data = json.dumps(ress)
    final_name = dir_name + "/tracks_new_for_clip_occ.json"
    with open(final_name, "w") as f_six:
        f_six.write(json_data)


# Verify the presence of the same individual with different IDs by matching trajectories

from einops import repeat
import os
import copy
from model.predata import jrdb_person_analysis, jrdb_group_analysis
import numpy as np
import tqdm as tqdm
import json
import torch.utils.data as data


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

READ_DATA_PATH_PERSON = "./dataset/jrdb_annotation/video_annos/"
READ_DATA_PATH_GROUP = "./dataset/jrdb_annotation/grouping_annotation_train/"

if not os.path.isdir("./dataset/id_jrdb"):
    os.makedirs("./dataset/id_jrdb")


class Get_preson_traj_group:
    """
    Outputs the trajectory and group membership of each individual on a frame-by-frame basis.

    Attributes
    ----------
    person_json_path : str
        Path to the directory containing the trajectory information in JSON files for each scene
    group_json_path : str
        Path to the directory containing the group information in JSON files for each scene
    """

    def __init__(self, person_json_path, group_json_path):
        self.person_json_path = person_json_path
        self.group_json_path = group_json_path

    """
    Parameters
    ----------
    train_list : list
        List of scene names to be used for training
    val_list : list
        List of scene names to be used for validation

    Returns
    -------
    {"train" : train_set, "val" : val_set} : dict
        train_set : list
            List containing trajectory information, masks, and group information for each scene
        val_set : list
            List containing trajectory information, masks, and group information for each scene
    """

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
            result, open("./dataset/id_jrdb/id_dict_train_jrdb.json", "w"), indent=2
        )
    elif phase == "val":
        json.dump(
            result, open("./dataset/id_jrdb/id_dict_val_jrdb.json", "w"), indent=2
        )


# Collect frame-wise group annotations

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
    
storepath = "./dataset/jrdb_annotation/grouping_annotation_train_framewise/"
if not os.path.exists(storepath):
    os.makedirs(storepath)
for ith, imgfolder in enumerate(train_list):
    res = {}
    t_anapath = label_path + imgfolder + ".json"
    with open(t_anapath, "r") as load_f:
        data = json.load(load_f)
        lbs = data["labels"]
        pslist = []
        for frame in lbs:
            fmid = int(frame.split(".")[0])
            res[fmid] = {}
            pslist = []
            for ps in lbs[frame]:
                psid = int(ps["label_id"].split(":")[1])
                groupid = ps["social_group"]["cluster_ID"]
                psinfo = {
                    "idx": psid,
                }
                if groupid not in res[fmid].keys():
                    res[fmid][groupid] = {"person": [psinfo]}
                    pslist.append(psid)
                elif psid not in pslist:
                    res[fmid][groupid]["person"].append(psinfo)
                    pslist.append(psid)
    # print(res.keys())
    ress = []
    for _ in res:
        ress.append(res[_])
    json_data = json.dumps(ress)
    final_name = storepath + imgfolder + ".json"
    with open(final_name, "w") as f_six:
        f_six.write(json_data)
