import os
import json
import dataset_config as cfg



def get_static_group(root_path):
    result = dict()
    seq_list = os.listdir(root_path)
    for seq in seq_list:
        if seq ==  "gt_tracks.pkl" or seq ==  "id_dict_cafe.json":
                continue
        seq_path = os.path.join(root_path,seq)
        clip_list = os.listdir(seq_path)
        clip_list = sorted([int(i) for i in clip_list])
        
        for clip in clip_list:
            clip_info = json.load(open(os.path.join(seq_path,str(clip),"tracks.json",), "r"))
            result[(int(seq), clip)] = []
            groups_list = []
            ps_list = []
            group_id = 0
            
            for frame, f_info in clip_info.items():
                groups = dict()
                                
                for fig in f_info["figures"]:
                    id = fig["id"]
                    group = fig["label"]
                    if not group in groups:
                        groups[group] = [id]
                    else:
                        groups[group].append(id)
                
                groups_list += list(groups.values())
            
            sorted_group_list = sorted(groups_list, key=len, reverse=True)
            for group in sorted_group_list:
                refine_group = []
                for fig in group:
                    if not fig in ps_list:
                        refine_group.append(fig)
                        ps_list.append(fig)
                if len(refine_group) > 1:
                    group_info = {"group_id" : group_id,
                                  "group_type" : "useless",
                                  "person" : []}
                    for fig in refine_group:
                        group_info["person"].append({"idx" : fig})
                    result[(int(seq), clip)].append(group_info)
                    group_id += 1
            
            json.dump(result[(int(seq), clip)], open(os.path.join(root_path,seq,str(clip), "static.json"),"w"), indent=2)
    return result

def get_dynamic_group(root_path):
    result = dict()
    seq_list = os.listdir(root_path)
    for seq in seq_list:
        if seq ==  "gt_tracks.pkl" or seq ==  "id_dict_cafe.json":
                continue
        seq_path = os.path.join(root_path,seq)
        clip_list = os.listdir(seq_path)
        clip_list = sorted([int(i) for i in clip_list])
        
        for clip in clip_list:
            clip_info = json.load(open(os.path.join(seq_path,str(clip),"tracks.json",), "r"))
            result[(int(seq), clip)] = dict()
            
            for frame, f_info in clip_info.items():
                result[(int(seq), clip)][frame] = dict()
                groups = dict()
                group_id = 0
                for fig in f_info["figures"]:
                    id = fig["id"]
                    group = fig["label"]
                    if not group in groups:
                        groups[group] = [id]
                    else:
                        groups[group].append(id)
                for group in list(groups.values()):
                    if len(group) > 1:
                        refine_group = {"person" : []}
                        for fig in group:
                            refine_group["person"].append({"idx" : fig})
                        result[(int(seq), clip)][frame][group_id] = refine_group
                        group_id += 1
            json.dump(result[(int(seq), clip)], open(os.path.join(root_path,seq,str(clip), "dynamic.json"),"w"), indent=2)
                            
                
    return result
                            
def get_id_dict(root_path):
    result = dict()
    seq_list = os.listdir(root_path)
    for seq in seq_list:
        if seq ==  "gt_tracks.pkl" or seq ==  "id_dict_cafe.json":
                continue
        seq_path = os.path.join(root_path,seq)
        clip_list = os.listdir(seq_path)
        clip_list = sorted([int(i) for i in clip_list])
        
        for clip in clip_list:
            clip_info = json.load(open(os.path.join(seq_path,str(clip),"tracks.json",), "r"))
            result[f"{seq}_{clip}"] = dict()
            
            for frame, f_info in clip_info.items():
                for fig in f_info["figures"]:
                    id = fig["id"]
                    result[f"{seq}_{clip}"][id] = [id]
    
    json.dump(result, open(os.path.join(root_path, "id_dict_cafe.json"), "w"), indent=2)
    return result

root_path = cfg.cafe_save_path
get_static_group(root_path)
get_dynamic_group(root_path)
get_id_dict(root_path)
        
                                            
                        
            
            
                        
                
            
        
        
        