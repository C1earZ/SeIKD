#!/bin/bash
# python PATH
# export PYTHONPATH="${PYTHONPATH}:${HOME}/github"

cd /home/sunshine/PyProject/ELOT_nmi/DeepDA/office

s_dset_path="./data/visda-2017/train_list.txt"
t_dset_path="./data/visda-2017/validation_list.txt"

# change eta1
output_dir_base="VisDA_ijcv_tanh_eta1"
#eta2=1.8
eta2=2.4
epsilon=0.1
#values=(0.001 0.002 0.004 0.006 0.008 0.010 0.012 0.014 0.016 0.018 0.020)
values=(0.008 0.010 0.012 0.014)
for eta1 in ${values[*]}
do
    output_dir="${output_dir_base}-${eta1}_eta2-${eta2}"
    echo ${output_dir}
    echo "Begin in ${output_dir}"
    # train the model
    python train.py --net ResNet50 \
                    --dset visda \
                    --s_dset_path ${s_dset_path} \
                    --t_dset_path ${t_dset_path} \
                    --output_dir ${output_dir}  \
                    --eta1 ${eta1}  \
                    --eta2 ${eta2}  \
                    --epsilon ${epsilon}  \
                    --batch_size 72
    echo "Finish in ${output_dir}"
done

echo "Training Finished!!!"