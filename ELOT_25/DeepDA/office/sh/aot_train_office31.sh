#!/bin/bash
# python PATH
# export PYTHONPATH="${PYTHONPATH}:${HOME}/github"

cd /home/sunshine/PyProject/ELOT_nmi/DeepDA/office


for num in 01 02 03 04 05 06
#for num in 04 05 06
do
    case ${num} in
        01 )
            s_dset_path="./data/office/amazon_list.txt"
            t_dset_path="./data/office/webcam_list.txt"
            output_dir="A2W"
            ;;
        02 )
            s_dset_path="./data/office/dslr_list.txt"
            t_dset_path="./data/office/webcam_list.txt"
            output_dir="D2W"
            ;;
        03 )
            s_dset_path="./data/office/webcam_list.txt"
            t_dset_path="./data/office/dslr_list.txt"
            output_dir="W2D"
            ;;
        04 )
            s_dset_path="./data/office/amazon_list.txt"
            t_dset_path="./data/office/dslr_list.txt"
            output_dir="A2D"
            ;;
        05 )
            s_dset_path="./data/office/dslr_list.txt"
            t_dset_path="./data/office/amazon_list.txt"
            output_dir="D2A"
            ;;
        06 )
            s_dset_path="./data/office/webcam_list.txt"
            t_dset_path="./data/office/amazon_list.txt"
            output_dir="W2A"
            ;;
    esac

    DES="office31_${output_dir}_aot_eta2-4.5"

    for i in {10..10}
    do
        output_dir="${DES}"
        echo "Begin in ${output_dir}"
        # train the model
        python train.py --net ResNet50 \
                        --dset office \
                        --s_dset_path ${s_dset_path} \
                        --t_dset_path ${t_dset_path} \
                        --output_dir ${output_dir}  \
                        --eta1 0.01 \
                        --eta2 4.5  \
                        --epsilon 1 \
                        --batch_size 62
        echo "Finish in ${output_dir}"
    done
done

echo "Training Finished!!!"