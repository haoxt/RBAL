#!/bin/bash


while getopts 'm:e:c:t:l:' OPT; do
    case $OPT in
        m) method=$OPTARG;;
        e) exp=$OPTARG;;
        c) cuda=$OPTARG;;
		t) task=$OPTARG;;
		# l) lr=$OPTARG;;
    esac
done
echo $method
echo $cuda

epoch=300
echo $epoch

labeled_data="labeled_20p"
unlabeled_data="unlabeled_20p"
folder="Task_"${task}"_20p/"
model_type="VNet"

echo $folder
now=$(date +"%Y%m%d_%H%M%S")

python code/train_${method}.py --task ${task} --exp ${folder}${method}${exp}_${now}/fold1 --seed 0 -g ${cuda} -ep ${epoch} -sl ${labeled_data} -su ${unlabeled_data} --model_type ${model_type}
python code/test.py --task ${task} --exp ${folder}${method}${exp}_${now}/fold1 -g ${cuda} --model_type ${model_type}
python code/evaluate_Ntimes.py --task ${task} --exp ${folder}${method}${exp}_${now} --folds 1

# python code/train_${method}.py --task ${task} --exp ${folder}${method}${exp}_${now}/fold2 --seed 1 -g ${cuda} -ep ${epoch} -sl ${labeled_data} -su ${unlabeled_data} --model_type ${model_type}
# python code/test.py --task ${task} --exp ${folder}${method}${exp}_${now}/fold2 -g ${cuda} --model_type ${model_type}
# python code/evaluate_Ntimes.py --task ${task} --exp ${folder}${method}${exp}_${now} --folds 2

# python code/train_${method}.py --task ${task} --exp ${folder}${method}${exp}_${now}/fold3 --seed 666 -g ${cuda} -ep ${epoch} -sl ${labeled_data} -su ${unlabeled_data} --model_type ${model_type}
# python code/test.py --task ${task} --exp ${folder}${method}${exp}_${now}/fold3 -g ${cuda} --model_type ${model_type}
# python code/evaluate_Ntimes.py --task ${task} --exp ${folder}${method}${exp}_${now} --folds 3
