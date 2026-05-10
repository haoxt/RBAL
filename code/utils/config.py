class Config:
    def __init__(self, task):
        self.base_dir = './dataset_synapse'
        self.save_dir = './dataset_synapse'
        self.patch_size = (64, 128, 128)
        self.num_cls = 14
        self.num_channels = 1
        self.n_filters = 32
