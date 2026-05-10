import numpy as np
from tqdm import tqdm
from torch.utils.data import Dataset

from utils import read_list, read_data, softmax


class SynapseDatasest(Dataset):
    def __init__(self, split='train', repeat=None, transform=None, unlabeled=False, is_val=False,
                 task="synapse", num_cls=14):
        self.ids_list = read_list(split, task=task)
        print(self.ids_list)
        self.task = task
        self.num_cls = num_cls

        self.repeat = repeat
        if self.repeat is None:
            self.repeat = len(self.ids_list)
        print('total {} datas'.format(self.repeat))

        self.transform = transform
        self.unlabeled = unlabeled
        self._weight = None

        self.is_val = is_val
        if self.is_val:
            self.data_list = {}
            for data_id in tqdm(self.ids_list):  # <-- load data to memory
                self.data_list[data_id] = read_data(data_id, task=task, normalize=True)

    def __len__(self):
        return self.repeat

    def _get_data(self, data_id):
        if self.is_val:
            data_combine = self.data_list[data_id]
        else:
            data_combine = read_data(data_id, task=self.task, normalize=True)
        return data_id, data_combine

    def __getitem__(self, index):
        index = index % len(self.ids_list)
        data_id = self.ids_list[index]

        _, data_combine = self._get_data(data_id)
        image, label = data_combine
        if self.unlabeled:  # <-- for safety
            label[:] = 0

        sample = {'image': image, 'label': label}

        if self.transform:
            sample = self.transform(sample)

        return sample
