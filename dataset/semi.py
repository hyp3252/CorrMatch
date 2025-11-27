from dataset.transform import *

from copy import deepcopy
import math
import numpy as np
import os
import random

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class SemiDataset(Dataset):
    def __init__(self, name, root, mode, size=None, id_path=None, nsample=None):
        self.name = name
        self.root = root
        self.mode = mode
        self.size = size
        
        ignore_label = 255
        self.id_to_trainid = {-1: ignore_label, 0: ignore_label, 1: ignore_label, 2: ignore_label,
                              3: ignore_label, 4: ignore_label, 5: ignore_label, 6: ignore_label,
                              7: 0, 8: 1, 9: ignore_label, 10: ignore_label, 11: 2, 12: 3, 13: 4,
                              14: ignore_label, 15: ignore_label, 16: ignore_label, 17: 5,
                              18: ignore_label, 19: 6, 20: 7, 21: 8, 22: 9, 23: 10, 24: 11, 25: 12, 26: 13, 27: 14,
                              28: 15, 29: ignore_label, 30: ignore_label, 31: 16, 32: 17, 33: 18}

        if mode == 'train_l' or mode == 'train_u': # mode가 train_l이거나 train_u이면 self.mode로 써도 되지 않앗나?
            with open(id_path, 'r') as f:
                self.ids = f.read().splitlines() # 텍스트파일 한 줄(enter) 씩 리스트로 반환
            if mode == 'train_l' and nsample is not None: # train_l 모드이고 nsample이 있으면
                self.ids *= math.ceil(nsample / len(self.ids)) # nsample을 self.ids 길이로 나눈 값 반올림 한 값으로 반복
                random.shuffle(self.ids) # ids 랜덤 셔플링
                self.ids = self.ids[:nsample] # self.ids는 nsample 까지의 리스트로 재정의
        else:
            with open('/home/dev/CorrMatch/partitions/%s/val.txt' % name, 'r') as f:
                self.ids = f.read().splitlines()

    def __getitem__(self, item):
        id = self.ids[item]
        # ------------------- 데이터 읽기-------------------
        img = Image.open(os.path.join(self.root, 'leftImg8bit_trainvaltest',id.split(' ')[0])).convert('RGB') # id에서 띄어쓰기로 split하여 맨 처음 이름으로 가져온 파일을 rgb형태로 오픈
        mask = Image.open(os.path.join(self.root, 'gtFine_trainvaltest', id.split(' ')[1]))
        mask = np.array(mask)
        
        gt_copy = mask.copy()
        for key, value in self.id_to_trainid.items():
            gt_copy[mask == key] = value
        mask = Image.fromarray(gt_copy.astype(np.uint8))
        # mask = Image.fromarray(mask) # id에서 띄어쓰기로 split한 2번째 이름으로 가져온 파일은 그대로 오픈하여 np.array로 바꾸고 PIL Image 형태로 다시 변환
        
        if self.mode == 'val': # validation 모드일때
            img_ori = np.array(img) # img를 np.array형태로 변환하여
            img, mask = normalize(img, mask) # ToTensor, Normalize를 입힘
            return img, mask, id, img_ori # img, mask, id, img_original 반환
        # ---------------------------------------------------------
        
        # -------------------- Augmentation --------------------
        img, mask = resize(img, mask, (0.5, 2.0)) # 0.5와 2.0의 ratio를 적용한 랜덤 정수값으로 resize
        ignore_value = 254 if self.mode == 'train_u' else 255 # unlabeld 데이터셋일때는 ignore_value=254로 대입, else ignore_v=255
        img, mask = crop(img, mask, self.size, ignore_value) # 801-w, 801-h 를 하여 패딩설정후, 좌우를 0으로 채움
        img, mask = hflip(img, mask, p=0.5)

        if self.mode == 'train_l': # labeling 된 데이터면
            return normalize(img, mask) # img, mask normalize
        
        # weak aug img, strong aug img, origin img deep copy 3개
        img_w, img_s1, img_ori = deepcopy(img), deepcopy(img), deepcopy(img)
        img_ori = np.array(img_ori)

        if random.random() < 0.8:
            img_s1 = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(img_s1) # 색변환 80%확률 strong aug에 적용
        img_s1 = transforms.RandomGrayscale(p=0.2)(img_s1) # 회색조 20% 확률로 추가
        img_s1 = blur(img_s1, p=0.5) # 블러처리 50%확률
        cutmix_box1 = obtain_cutmix_box(img_s1.size[0], p=0.5) # 


        ignore_mask = Image.fromarray(np.zeros((mask.size[1], mask.size[0]))) # mask사이즈의 0으로 된 array를 Pil image로 재구성

        img_s1, ignore_mask = normalize(img_s1, ignore_mask) # img는 Tensor와 normalize, mask는 numpy to tensor형태로 변환

        mask = torch.from_numpy(np.array(mask)).long()
        ignore_mask[mask == 254] = 255 # ignore_mask는 mask에서 254픽셀부분을 255로 변환

        # ------------------------------------------------------------
        
        return normalize(img_w), img_s1, img_ori, ignore_mask, cutmix_box1, id

    def __len__(self):
        return len(self.ids)
