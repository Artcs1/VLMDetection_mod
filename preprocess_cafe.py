import torch
import torch.utils.data as data
import os
import shutil
from tqdm import tqdm
import json
import pickle
import numpy as np
import random
import dataset_config as cfg

# set random seed
random.seed(777)
np.random.seed(777)
torch.manual_seed(777)
torch.cuda.manual_seed(777)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms = True
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

class CafeRebuilder(data.Dataset):

    def __init__(self, dataset_path, new_dataset_path):
        self.new_dataset_path = new_dataset_path
        self.dataset_path = dataset_path
        self.imgs = self.get_img_list(self.dataset_path)    
    
    def iou(self, box1, box2):
        x1, y1, x2, y2 = box1
        x1_p, y1_p, x2_p, y2_p = box2
        
        # Compute intersection
        inter_x1 = max(x1, x1_p)
        inter_y1 = max(y1, y1_p)
        inter_x2 = min(x2, x2_p)
        inter_y2 = min(y2, y2_p)
        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        
        # Compute union
        box1_area = (x2 - x1) * (y2 - y1)
        box2_area = (x2_p - x1_p) * (y2_p - y1_p)
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0

    """def match_ids_by_iou(self, list1, list2):
        
        matched_ids = set()
        matching_dict = dict()
        next_id = max(id1 for id1, *_ in list1) + 1
        
        for i, (id2, x1, y1, x2, y2) in enumerate(list2):
            best_iou = 0.0
            best_id = None
            best_index = None
            
            for j, (id1, x1_p, y1_p, x2_p, y2_p) in enumerate(list1):
                if id1 in matched_ids:
                    continue
                current_iou = self.iou((x1, y1, x2, y2), (x1_p, y1_p, x2_p, y2_p))
                if current_iou > best_iou and current_iou > 0.5:
                    best_iou = current_iou
                    best_id = id1
                    best_index = j
            
            if best_id is not None:
                matching_dict[id2] = best_id
                matched_ids.add(best_id)  # Mark this ID as matched
            else:
                matching_dict[id2] = next_id
                next_id += 1
        return matching_dict"""
    
    def match_ids_by_iou(self, list1, list2):
        matched_ids = set()
        matching_dict = dict()
        next_id = max(id1 for id1, *_ in list1) + 1
        
        for i, (id1, x1, y1, x2, y2) in enumerate(list1):
            best_iou = 0.0
            best_id = None
            best_index = None
            
            for j, (id2, x1_p, y1_p, x2_p, y2_p) in enumerate(list2):
                if id2 in matched_ids:
                    continue
                current_iou = self.iou((x1, y1, x2, y2), (x1_p, y1_p, x2_p, y2_p))
                if current_iou > best_iou:
                    best_iou = current_iou
                    best_id = id2
                    best_index = j
            
            if best_id is not None:
                matching_dict[best_id] = id1
                matched_ids.add(best_id)  # Mark this ID as matched
        for id2, x1_p, y1_p, x2_p, y2_p in list2:
            if not id2 in matched_ids:                
                matching_dict[id2] = next_id
                next_id += 1
        return matching_dict
    
    def get_group(self,keyframe_info):
        group_dict  = dict()
        max_group = 0
        for idx, fig in enumerate(keyframe_info["figures"]):
            id = fig["id"]
            group = fig["label"]
            if group == "individual":
                group = None
            else:
                group = int(group.strip("group"))
                if group > max_group:
                    max_group = group
            group_dict[idx+1] = group 
            
        for id, group in group_dict.items():
            if group == None:
                group_dict[id] = max_group+1
                max_group += 1
        
        return group_dict
            
    
    def get_img_list(self,root_path):
        result = []
        img_idx_18 = [i for i in range(0, 210, 18)]
        img_idx_20 = [i for i in range(0, 210, 20)]
        seq_list = os.listdir(root_path)
        gt_tracks = pickle.load(open(os.path.join(self.dataset_path,"gt_tracks.pkl"), "rb"))
        
        for seq in tqdm(seq_list):
            if seq ==  "gt_tracks.pkl":
                continue
            seq_path = os.path.join(root_path,seq)
            clip_list = os.listdir(seq_path)
            clip_list = sorted([int(i) for i in clip_list])
            last_frame = 0 
            matching_dict = {np.float64(i) : np.float64(i) for i in range(20)} 
            ann = dict () 
            
            for clip_i,clip in tqdm(enumerate(clip_list)):
                keyframe_info = json.load(open(os.path.join(seq_path,str(clip), "ann.json"), "r")) 
                frames_each = keyframe_info["framesEach"] 
                group_dict = self.get_group(keyframe_info) 
                new_group_dict = dict() 
                tracks = gt_tracks[(int(seq), clip)] 
                
                if frames_each == 10: 
                    img_idx = img_idx_20
                    idx = 20
                elif frames_each == 6:
                    img_idx = img_idx_18
                    idx = 18
                    
                clip_path = os.path.join(seq_path,str(clip),"images")
                img_list = os.listdir(clip_path)
                img_list = sorted([int(i.strip("frames_").strip(".jpg")) for i in img_list])
                
                if clip % 5 == 0:
                    last_frame = 0
                    matching_dict = {np.float64(i) : np.float64(i) for i in range(1,20)}
                    ann = dict ()                        
                else: 
                    matching_dict = self.match_ids_by_iou(last_coordinates, tracks[img_list[0]])
                    
                for key, values in group_dict.items(): 
                    if not  np.float64(key) in matching_dict:
                        continue
                    new_group_dict[int(matching_dict[np.float64(key)].item())] =values
                                    
                for frame, coordinates in tracks.items(): 
                    for i in range(len(coordinates)):
                        tracks[frame][i][0] = matching_dict[tracks[frame][i][0]]
                
                for img in img_list: 
                    if img in img_idx:
                        #print(f"img: {img}, idx: {idx}, lastframe: {last_frame} result: {img//idx + last_frame}")
                        ann[img//idx + last_frame] = {"sequence" : int(seq),
                                                        "clip" : clip,
                                                        "frame" : img,
                                                        "figures" :[]}
                        result.append({"seq" : seq,
                                        "clip" : clip,
                                        "origin frame" : img, 
                                        "frame" : img//idx + last_frame,})
                        for fig in tracks[img]: 
                            id = int(fig[0].item())
                            group = new_group_dict[id]
                            x1 = fig[1].item() * 1920
                            y1 = fig[2].item() * 1080
                            x2 = fig[3].item() * 1920
                            y2 = fig[4].item() * 1080
                            ann[img//idx + last_frame]["figures"].append({"id" : id,
                                                                          "label" : group,
                                                                          "coordinate" : [[x1,y1], [x2,y2]]})
                
                if clip != clip_list[-1]:
                    if clip+1 != clip_list[clip_i+1]:
                        os.makedirs(os.path.join(self.new_dataset_path, seq, str(clip//5)), exist_ok=True)
                        json.dump(ann, open(os.path.join(self.new_dataset_path, seq, str(clip//5), "tracks.json"), "w"), indent=2)
                        
                if clip %5 == 4: 
                    os.makedirs(os.path.join(self.new_dataset_path, seq, str(clip//5)), exist_ok=True)
                    json.dump(ann, open(os.path.join(self.new_dataset_path, seq, str(clip//5), "tracks.json"), "w"), indent=2)
                    last_frame = 0
                    matching_dict = {np.float64(i) : np.float64(i) for i in range(1,20)}
                    ann = dict ()
                                        
                last_frame += img_list[-1] // idx + 1 
                last_coordinates = tracks[img_list[-1]] 
            
            if clip %5 != 4: 
                    os.makedirs(os.path.join(self.new_dataset_path, seq, str(clip//5)), exist_ok=True)
                    json.dump(ann, open(os.path.join(self.new_dataset_path, seq, str(clip//5), "tracks.json"), "w"), indent=2)
                    last_frame = 0
                    matching_dict = {np.float64(i) : np.float64(i) for i in range(1,20)}
                    ann = dict ()
                    
        return result
                
    def __len__(self):
        return len(self.imgs)
    
    def __getitem__(self, index):
        img_info = self.imgs[index]
        seq = img_info["seq"]
        clip = img_info["clip"]
        frame = img_info["frame"]
        origin_frame = img_info["origin frame"]
        
        if not os.path.isdir(os.path.join(self.new_dataset_path, seq, str(int(clip)//5), "images")):
            os.makedirs(os.path.join(self.new_dataset_path, seq, str(int(clip)//5), "images"), exist_ok=True)
            
        #shutil.copy(os.path.join(self.dataset_path, seq, str(clip), "images", f"frames_{origin_frame}.jpg") ,os.path.join(self.new_dataset_path, seq, str(int(clip)//5), "images", f"frames_{frame}_{str(clip)}_{origin_frame}.jpg")) #確認用
        shutil.copy(os.path.join(self.dataset_path, seq, str(clip), "images", f"frames_{origin_frame}.jpg") ,os.path.join(self.new_dataset_path, seq, str(int(clip)//5), "images", f"frames_{frame}.jpg"))

        return "OK"
root_path = cfg.cafe_root_path
save_path = cfg.cafe_save_path
os.makedirs(save_path, exist_ok=True)
dataset = CafeRebuilder(root_path, save_path)
rebuilder = data.DataLoader(
    dataset, batch_size=128, shuffle=False, num_workers=32
)

for a in tqdm(rebuilder):
    pass
    