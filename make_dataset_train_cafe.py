import json
import os
import random
import dataset_config as cfg

random.seed(777)



def get_center(coordinate):
    x_c = (coordinate[0]+coordinate[2]) // 2
    y_c = (coordinate[1]+coordinate[3]) // 2
    
    return x_c, y_c
    

def get_negative_samples(fig, groups, fig_coordinates, num_sample, person_same):
    result = []
    all_person = list(fig_coordinates.keys())
    all_person.remove(fig["id"])
    for person in person_same:
        all_person.remove(person)
    person_other = all_person 
    relative_distance = dict()
    
    for person in person_other: 
        target_xc, target_yc = get_center(fig_coordinates[fig["id"]])
        other_xc, other_yc = get_center(fig_coordinates[person])
        relative_distance[person] = (target_xc-other_xc)**2 + (target_yc-other_yc)**2
    
    sorted_dis = sorted(list(relative_distance.values()))
    for person, dis in relative_distance.items():
        idx = sorted_dis.index(dis)
        if idx < num_sample:
            result.append(person)
    
    return result
    
def select_frame(frames, num_frame = 5):
    sampled_frame = random.sample(frames, num_frame)
    
    return sampled_frame    
    
def main():
    data_path = cfg.cafe_save_path
    sequences = os.listdir(data_path)
    dataset = dict()
    dataset["root"] = data_path
    negative_num = 0
    positive_num = 0

    for seq in sequences:
        if seq ==  "gt_tracks.pkl" or seq ==  "id_dict_cafe.json":
            continue
        clips = os.listdir(os.path.join(data_path,seq))
        dataset[seq] = [] 
        
        for clip in clips: 
            if os.path.isfile(os.path.join(data_path,seq,clip,"tracks.json")):
                data = json.load(open(os.path.join(data_path,seq,clip,"tracks.json"), "r"))
            else:
                print("ERROR")
                print("file :",os.path.join(data_path,seq,clip,"tracks.json") )
            frames = list(data.keys())
            selected_frame = select_frame(frames)
            
            for frame in selected_frame:
                fig_coordinates = dict()
                groups = dict()
                selected_pair = []
                for fig in data[frame]["figures"]: 
                    id = fig["id"]
                    group = fig["label"]
                    x1 = int(fig["coordinate"][0][0])
                    y1 = int(fig["coordinate"][0][1])
                    x2 = int(fig["coordinate"][1][0])
                    y2 = int(fig["coordinate"][1][1])
                    fig_coordinates[id] = [x1,y1,x2,y2]
                                        
                    if not group in groups:
                        groups[group] = [id]
                    else:
                        groups[group].append(id)
                
                for fig in data[frame]["figures"]:
                    fig_id = fig["id"]
                    person_same = groups[fig["label"]]
                    person_same.remove(fig_id) 
                        
                    person_other = get_negative_samples(fig, groups, fig_coordinates, 1, person_same) 
                    
                    if len(person_same) != 0:
                        
                        for person in person_same:
                            pair = sorted([fig_id,person])
                            
                            if pair in selected_pair: 
                                continue
                            else:
                                selected_pair.append(pair)
                                
                            dataset[seq].append(f"{seq}_{clip}_{frame}_{fig_id}_{person}_{1}_{fig_coordinates[fig_id][0]}_{fig_coordinates[fig_id][1]}_{fig_coordinates[fig_id][2]}_{fig_coordinates[fig_id][3]}_{fig_coordinates[person][0]}_{fig_coordinates[person][1]}_{fig_coordinates[person][2]}_{fig_coordinates[person][3]}")
                            positive_num += 1
                            
                    if len(person_other) != 0:
                        
                        for person in person_other:
                            pair = sorted([fig_id,person])
                            
                            if pair in selected_pair: 
                                continue
                            else:
                                selected_pair.append(pair)
                                
                            dataset[seq].append(f"{seq}_{clip}_{frame}_{fig_id}_{person}_{0}_{fig_coordinates[fig_id][0]}_{fig_coordinates[fig_id][1]}_{fig_coordinates[fig_id][2]}_{fig_coordinates[fig_id][3]}_{fig_coordinates[person][0]}_{fig_coordinates[person][1]}_{fig_coordinates[person][2]}_{fig_coordinates[person][3]}")
                            negative_num += 1
                        
    os.makedirs("./dataset/cafe_imglist/train/", exist_ok=True)
    json.dump(dataset, open("./dataset/cafe_imglist/train/imag_path_twored.json", "w"), indent=2)
    print("Negative sample:", negative_num)
    print("Postive sample:", positive_num)
main()