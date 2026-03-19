#!/bin/bash
# python PATH
# export PYTHONPATH="${PYTHONPATH}:${HOME}/github"

cd /home/sunshine/PyProject/ELOT_nmi/DeepDA/office

s_dset_path="./data/visda-2017/train_list.txt"
t_dset_path="./data/visda-2017/validation_list.txt"

# change eta2
#output_dir_base="VisDA_aot_eta2"
#epsilon=0.1
#values=(1.3 1.4 2.5)
##values=(1.5 1.8 2.0 2.1 2.2 2.3 2.4 2.5)
##values=(2.6 2.7 2.8 2.9 3.0)
#for eta2 in ${values[*]}
#do
#    output_dir="${output_dir_base}-${eta2}_epsilon-${epsilon}"
#    echo ${output_dir}
#    echo "Begin in ${output_dir}"
#    # train the model
#    python train.py --net ResNet50 \
#                    --dset visda \
#                    --s_dset_path ${s_dset_path} \
#                    --t_dset_path ${t_dset_path} \
#                    --output_dir ${output_dir}  \
#                    --eta1 0.01 \
#                    --eta2 ${eta2}  \
#                    --epsilon ${epsilon}  \
#                    --batch_size 72
#    echo "Finish in ${output_dir}"
#done

# change eta1
#output_dir_base="VisDA_repot_tanh_eta1"
#values=(0.001 0.006 0.008 0.010 0.012 0.014 0.016 0.018 0.020)
#for eta1 in ${values[*]}
#do
#    output_dir="${output_dir_base}-${eta1}_R1"
#    echo ${output_dir}
#    echo "Begin in ${output_dir}"
#    # train the model
#    python train_visda.py --net ResNet50 \
#                    --dset visda \
#                    --s_dset_path ${s_dset_path} \
#                    --t_dset_path ${t_dset_path} \
#                    --output_dir ${output_dir}  \
#                    --eta1 ${eta1}
#    echo "Finish in ${output_dir}"
#done


# change epsilon
output_dir_base="VisDA_aot_eta2"
eta2=1.8
values=(0 0.01 0.05 0.25 0.5)
#values=(0 0.005 0.01 0.05 0.1 0.25 0.5 1)
for epsilon in ${values[*]}
do
    output_dir="${output_dir_base}-${eta2}_epsilon-${epsilon}"
    echo ${output_dir}
    echo "Begin in ${output_dir}"
    # train the model
    python train.py --net ResNet50 \
                    --dset visda \
                    --s_dset_path ${s_dset_path} \
                    --t_dset_path ${t_dset_path} \
                    --output_dir ${output_dir}  \
                    --eta1 0.01 \
                    --eta2 ${eta2}  \
                    --epsilon ${epsilon}  \
                    --batch_size 72
    echo "Finish in ${output_dir}"
done


echo "Training Finished!!!"