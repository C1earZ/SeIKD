#!/bin/bash
# python PATH
# export PYTHONPATH="${PYTHONPATH}:${HOME}/github"

cd /home/sunshine/PyProject/ELOT_nmi/DeepDA/office


#for num in 01 02 03 04 05 06 07 08 09 10 11 12
for num in 09 10 11 12
do
    case ${num} in
        01 )
            s_dset_path="./data/office-home/Art.txt"
            t_dset_path="./data/office-home/Clipart.txt"
            output_dir="A2C"
            ;;
        02 )
            s_dset_path="./data/office-home/Art.txt"
            t_dset_path="./data/office-home/Product.txt"
            output_dir="A2P"
            ;;
        03 )
            s_dset_path="./data/office-home/Art.txt"
            t_dset_path="./data/office-home/Real_World.txt"
            output_dir="A2R"
            ;;
        04 )
            s_dset_path="./data/office-home/Clipart.txt"
            t_dset_path="./data/office-home/Art.txt"
            output_dir="C2A"
            ;;
        05 )
            s_dset_path="./data/office-home/Clipart.txt"
            t_dset_path="./data/office-home/Product.txt"
            output_dir="C2P"
            ;;
        06 )
            s_dset_path="./data/office-home/Clipart.txt"
            t_dset_path="./data/office-home/Real_World.txt"
            output_dir="C2R"
            ;;
        07 )
            s_dset_path="./data/office-home/Product.txt"
            t_dset_path="./data/office-home/Art.txt"
            output_dir="P2A"
            ;;
        08 )
            s_dset_path="./data/office-home/Product.txt"
            t_dset_path="./data/office-home/Clipart.txt"
            output_dir="P2C"
            ;;
        09 )
            s_dset_path="./data/office-home/Product.txt"
            t_dset_path="./data/office-home/Real_World.txt"
            output_dir="P2R"
            ;;
        10 )
            s_dset_path="./data/office-home/Real_World.txt"
            t_dset_path="./data/office-home/Art.txt"
            output_dir="R2A"
            ;;
        11 )
            s_dset_path="./data/office-home/Real_World.txt"
            t_dset_path="./data/office-home/Clipart.txt"
            output_dir="R2C"
            ;;
        12 )
            s_dset_path="./data/office-home/Real_World.txt"
            t_dset_path="./data/office-home/Product.txt"
            output_dir="R2P"
            ;;
    esac

    DES="home_${output_dir}_aot_eta2-5"

    for i in {10..10}
    do
        output_dir="${DES}"
        echo "Begin in ${output_dir}"
        # train the model
        python train.py --net ResNet50 \
                        --dset office-home \
                        --s_dset_path ${s_dset_path} \
                        --t_dset_path ${t_dset_path} \
                        --output_dir ${output_dir}  \
                        --eta1 0.01 \
                        --eta2 5  \
                        --epsilon 1 \
                        --batch_size 130
        echo "Finish in ${output_dir}"
    done
done

echo "Training Finished!!!"