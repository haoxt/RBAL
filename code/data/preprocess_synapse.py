import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import glob
import numpy as np
from tqdm import tqdm
import torch
import torch.nn.functional as F
from utils import read_nifti
from utils.config import Config

config = Config('synapse')


def write_txt(data, path):
    with open(path, 'w') as f:
        for val in data:
            f.writelines(val + '\n')


def process_npy():
    if not os.path.exists(os.path.join(config.save_dir, 'npy')):
        os.makedirs(os.path.join(config.save_dir, 'npy'))
    for tag in ['Tr']:
        img_ids = []
        for path in tqdm(glob.glob(os.path.join(config.base_dir, f'images{tag}', '*.nii.gz'))):
            print(path)
            img_id = path.split('/')[-1].split('.')[0]
            print(img_id)
            img_ids.append(img_id)
            label_id = 'label' + img_id[3:]

            image_path = os.path.join(config.base_dir, f'images{tag}', f'{img_id}.nii.gz')
            label_path = os.path.join(config.base_dir, f'labels{tag}', f'{label_id}.nii.gz')

            resize_shape = (config.patch_size[0] + config.patch_size[0] // 4,
                            config.patch_size[1] + config.patch_size[1] // 4,
                            config.patch_size[2] + config.patch_size[2] // 4)
            image = read_nifti(image_path)
            label = read_nifti(label_path)
            image = image.astype(np.float32)
            label = label.astype(np.int8)

            image = torch.FloatTensor(image).unsqueeze(0).unsqueeze(0)
            label = torch.FloatTensor(label).unsqueeze(0).unsqueeze(0)

            image = F.interpolate(image, size=resize_shape, mode='trilinear', align_corners=False)
            label = F.interpolate(label, size=resize_shape, mode='nearest')
            image = image.squeeze().numpy()
            label = label.squeeze().numpy()

            np.save(
                os.path.join(config.save_dir, 'npy', f'{img_id[3:]}_image.npy'),
                image
            )
            np.save(
                os.path.join(config.save_dir, 'npy', f'{img_id[3:]}_label.npy'),
                label
            )


if __name__ == '__main__':
    process_npy()
