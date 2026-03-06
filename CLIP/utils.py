import torch.utils.data as data
import json
from PIL import Image
import os
import numpy as np
import random
import copy
random.seed(123)


class GroupDataset(data.Dataset):

    def __init__(self, img_path, scene_list, preprocess, phase, size = None, occlusion = True):
        self.scene_list = scene_list
        self.preprocess = preprocess
        self.size = size
        self.phase = phase
        self.occlusion = occlusion
        self.file_list = []
        data = json.load(open(img_path, "r"))
        positive = 0
        negative = 0
        for scene in data:
            if scene in scene_list:
                pair_list = []
                for img_path in data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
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
        if self.occlusion:
            label = int(img_path[-5])

        return image, label
    
class GroupDataset_cafe(data.Dataset):

    def __init__(self, img_path, scene_list, preprocess, phase, size = None, vp = "two_circles", crop = "small"):
        self.scene_list = scene_list
        self.preprocess = preprocess
        self.vp = vp
        self.size = size
        self.degree = np.arange(0, 360, 0.1)
        self.cos = np.cos(np.radians(self.degree))
        self.sin = np.sin(np.radians(self.degree))
        self.crop = crop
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

        return img, label
    
class GroupDataset_cafe_zeroshot(data.Dataset):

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
        positive = 0
        negative = 0
        for scene in data:
            if scene in scene_list:
                for img_info in data[scene]:
                    label = int(img_info.split("_")[5])
                    if label == 0: #ラベルの均衡を保つ．
                        if negative > positive:
                            continue
                        else:
                            negative += 1
                    elif label == 1:
                        if positive > negative:
                            continue
                        else:
                            positive+=1    
                    self.file_list.append(img_info)
        if size != None:
            data_index = random.sample(range(0,len(self.file_list)-1), k=int(len(self.file_list)*(1-size)))
            for i in sorted(data_index,reverse=True):
                self.file_list.pop(i)
        print("Positive", positive)
        print("Negative", negative)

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
    
class GroupDataset_size(data.Dataset):

    def __init__(self, img_path, scene_list, preprocess, phase,size):
        self.scene_list = scene_list
        self.preprocess = preprocess
        self.phase = phase
        self.file_list = []
        self.size=size
        data = json.load(open(img_path, "r"))
        positive = 0
        negative = 0
        for scene in data:
            if scene in scene_list:
                pair_list = []
                for img_path in data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
                    label = int(img_name[-1])
                    pair = sorted((int(img_name[-3]), int(img_name[-2])))
                    pair_list.append(pair)
                    self.file_list.append(img_path)
        data_index = random.sample(range(0,len(self.file_list)-1), k=int(len(self.file_list)*(1-size)))
        for i in sorted(data_index,reverse=True):
            self.file_list.pop(i)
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
        label = int(
            img_path[-5]
        )  

        return image, label
    
class GroupDataset_jrdb_panda(data.Dataset):

    def __init__(self, jrdb_img_path,panda_img_path, jrdb_scene_list,panda_scene_list, preprocess, phase):
        self.jrdb_scene_list = jrdb_scene_list
        self.panda_scene_list = panda_scene_list
        self.preprocess = preprocess
        self.phase = phase
        self.file_list = []
        jrdb_data = json.load(open(jrdb_img_path, "r"))
        panda_data = json.load(open(panda_img_path,"r"))
        positive = 0
        negative = 0
        for scene in jrdb_data:
            if scene in jrdb_scene_list:
                pair_list = []
                for img_path in jrdb_data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
                    label = int(img_name[-1])
                    pair = sorted((int(img_name[-3]), int(img_name[-2])))
                    pair_list.append(pair)
                    self.file_list.append(img_path)
        for scene in panda_data:
            if scene in panda_scene_list:
                pair_list = []
                for img_path in panda_data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
                    label = int(img_name[-1])
                    pair = sorted((int(img_name[-3]), int(img_name[-2])))
                    pair_list.append(pair)
                    self.file_list.append(img_path)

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
        label = int(
            img_path[-5]
        )  

        return image, label

class GroupDataset_resolution(data.Dataset):

    def __init__(self, img_path, scene_list, preprocess, phase, scale):
        self.scene_list = scene_list
        self.preprocess = preprocess
        self.scale = scale
        self.phase = phase
        self.file_list = []
        data = json.load(open(img_path, "r"))
        positive = 0
        negative = 0
        for scene in data:
            if scene in scene_list:
                pair_list = []
                for img_path in data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
                    label = int(img_name[-1])
                    pair = sorted((int(img_name[-3]), int(img_name[-2])))
                    pair_list.append(pair)
                    self.file_list.append(img_path)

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
        image = Image.open(img_path)
        new_size = (int(image.width*self.scale), int(image.height*self.scale))
        image = image.resize(new_size, Image.Resampling.BILINEAR)
        image = self.preprocess(image)
        label = int(
            img_path[-5]
        )  

        return image, label

class GroupDataset_multilabel(data.Dataset):

    def __init__(self, img_path, scene_list, preprocess, phase):
        self.scene_list = scene_list
        self.preprocess = preprocess
        self.phase = phase
        self.file_list = []
        data = json.load(open(img_path, "r"))
        positive = 0
        negative = 0
        for scene in data:
            if scene in scene_list:
                pair_list = []
                for img_path in data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
                    label = int(img_name[-1])
                    pair = sorted((int(img_name[-3]), int(img_name[-2])))
                    pair_list.append(pair)
                    self.file_list.append(img_path)

    def __len__(self):

        return len(self.file_list)

    def __getitem__(self, index):

        img_path = self.file_list[index]
        label_group = int(img_path[-5])
        if not os.path.isfile(img_path):
            img_path = img_path.replace(f"{label_group}.jpg", "2.jpg")
        image = self.preprocess(Image.open(img_path))
        label_occ = int(
            img_path[-5]
        ) 
        if label_occ == 2:
            label_occ = 1
        else:
            label_occ = 0

        return image, label_group, label_occ


class GroupDataset_pre_exp(data.Dataset):

    def __init__(self, img_path, scene_list, preprocess, phase):
        self.scene_list = scene_list
        self.preprocess = preprocess
        self.phase = phase
        self.file_list = []
        data = json.load(open(img_path, "r"))
        positive = 0
        negative = 0
        for scene in data:
            if scene in scene_list:
                pair_list = []
                for img_path in data[scene]:
                    img_name = img_path.strip(".jpg").split("_")
                    if not os.path.isfile(
                        img_path
                    ):  
                        continue
                    label = int(img_name[-1])
                    if label == 0:  
                        if negative > positive:
                            continue
                        else:
                            negative += 1
                    elif label == 1:
                        if positive > negative:
                            continue
                        else:
                            positive += 1
                    pair = sorted((int(img_name[-3]), int(img_name[-2])))
                    pair_list.append(pair)
                    self.file_list.append(img_path)
        print(positive, negative)

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, index):

        img_path = self.file_list[index]
        label = int(img_path[-5])
        if not os.path.isfile(img_path):
            img_path = img_path.replace(f"{label}.jpg", "2.jpg")
        image = self.preprocess(Image.open(img_path))
        # label = int(img_path[-5]) #オクルージョンラベルなしバージョンはここをコメントアウト

        return image, label
