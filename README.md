# DVT_ICCV2025

This is the official repository for the following paper:

Dynamic Group Detection using VLM-augmented Temporal Groupness Graph, ICCV2025  

![Top page](overview_v2.png)

## Environment Setup
This project has been verified to work with the following environment:

Anaconda: anaconda3-2023.07-2

Python: Python 3.12.3

CUDA:11.8

### 1. Install Anaconda

### 2. Create a Virtual Environment
```
conda env create -f environment.yml
```
### 3. Activate the Virtual Environment
```
conda activate DVT
```

## Data preparation
### 1. Download dataset
You can download daatset from the following url.  
These dataset are required to place in data/ in the repository as follows:

* JRDB dataset
  
https://jrdb.erc.monash.edu/

* PANDA dataset
  
https://gigavision.cn/data/news/?nav=DataSet%20Panda&type=nav%2Findex.html

* Cafe dataset
  
https://dk-kim.github.io/CAFE/


For the PANDA dataset, please organize the folders as follows:
```
.(project_root/PANDA)
├── PANDA_Video_groups_and_interactions
│   ├── readme.md
│   └── train
├── video_annos
│   ├── 01_University_Canteen
│   ├── 02_OCT_Habour
│  ...
└── video_train
    ├── 01_University_Canteen
    ├── 02_OCT_Habour
    ...

```

### 2. Preprocess
Update the dataset path and save path in `dataset_config.py` to match the location of your dataset.

i.e. `jrdb_root_path = 'project_root/jrdb_2022/train_dataset_with_activity/'`

After updating the path, you can run the code with the following command:

```
#JRDB
python preprocess_jrdb.py
python make_dataset_jrdb_train.py
python make_dataset_jrdb_val.py

#Cafe
python preprocess_cafe.py
python make_annotation_cafe.py
python make_dataset_train_cafe.py
python make_dataset_val_cafe.py

#PANDA
python preprocess_panda.py
ython make_dataset_panda_train.py
python make_dataset_panda_val.py
```



## Training
* Trained models and outputs are published in here (https://drive.google.com/drive/folders/1klV_NPJk1kPnHrVacfl8Xk6vftoKrE3x?usp=drive_link).

### 1. Stage1
```
cd CLIP
#JRDB
python train_CLIP.py --dataset JRDB
#Cafe_V
python train_CLIP.py --dataset Cafe_V
#Cafe_P
python train_CLIP.py --dataset Cafe_P
#PANDA
python train_CLIP.py --dataset PANDA

```

### 2. Stage2
```
#JRDB
python Group_VLM_jrdb.py --ckpt stage1_ckpt_path --random_seed 0

#Cafe_V
python Group_VLM_cafe.py --dataset Cafe_V  --ckpt stage1_ckpt_path --random_seed 0

#Cafe_P
python Group_VLM_cafe.py --dataset Cafe_P --ckpt stage1_ckpt_path --random_seed 0

#PANDA
python Group_VLM_panda.py --ckpt stage1_ckpt_path --random_seed 0
```

## Evaluation

```
#JRDB
python Group_VLM_jrdb_evaluation.py --ckpt stage2_ckpt_path --random_seed 0

#Cafe_V
python Group_VLM_cafe_evaluation.py --dataset Cafe_P --ckpt stage2_ckpt_path --random_seed 0

#Cafe_P
python Group_VLM_cafe_evaluation.py --dataset Cafe_V --ckpt stage2_ckpt_path --random_seed 0

#PANDA
python Group_VLM_panda_evaluation.py --ckpt stage2_ckpt_path --random_seed 0
```

The output will be saved in ./result

You can also evaluate using the output pkl file.

```
#JRDB
python clustering_evaluation.py --result output_path --dataset JRDB

#Cafe_V
python clustering_evaluation.py --result output_path --dataset Cafe_V --TH 0.6 --SCORE_TH 0.6

#Cafe_P
python clustering_evaluation.py --result output_path --dataset Cafe_P --TH 0.6 --SCORE_TH 0.6

#PANDA
python clustering_evaluation.py --result output_path --dataset PANDA

```
