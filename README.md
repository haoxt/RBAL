## Representation Bias-Aware Learning for Class-Imbalanced Semi-Supervised Medical Image Segmentation

### 1. Data Preparation

The scans in the Synapse dataset are available at `https://www.synapse.org/#!Synapse:syn3193805/wiki/`.
Please sign up and download the dataset. 

Put the data in the `./dataset_synapse` folder.

Run `python ./code/data/preprocess_synapse.py` to convert `.nii.gz` files into `.npy` for faster loading. 

After preprocessing, the `./dataset_synapse` folder should be organized as follows:

```shell
./synapse_data/
├── imagesTr
│   ├── img<id>.nii.gz
├── labelsTr
│   ├── label<id>.nii.gz
├── npy
│   ├── <id>_image.npy
│   ├── <id>_label.npy
├── splits
│   ├── labeled_20p.txt
│   ├── unlabeled_20p.txt
│   ├── train.txt
│   ├── eval.txt
│   ├── test.txt
```


### 2. Training & Testing & Evaluating

Run the following commands for training, testing and evaluating.

```shell
bash train3times_seeds_20p.sh -c 0 -t synapse -m rbal_mt -e ''
```

`20p` denotes training with 20% labeled data, you can change this to `10p`, `40p` for 10%, 40% labeled data.

`-c`: use which gpu to train
