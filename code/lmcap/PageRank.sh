#!/bin/bash
#SBATCH --job-name=pagerank_reranking
#SBATCH --output=%x-%j.out
#SBATCH -n 1
#SBATCH --cpus-per-task 1
#SBATCH --mem=100000
#SBATCH --time=0
#SBATCH --gres=gpu:nvidia_a100-sxm4-40gb:1

eval "$(conda shell.bash hook)"
conda activate remote-sensing-env

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="1"

cd ${HOME}/remote-sensing-project/code

export PYTHONPATH=${HOME}/remote-sensing-project:${HOME}/remote-sensing-project/Datasets:${PYTHONPATH}

get_dataset_path() {
    if [[ "$1" == "NWPU" ]]
    then
        echo "/cfs/home/u035904/remote-sensing-project/Datasets/NWPU-Captions"
    elif [[ "$1" == 'RSICD_ORIGINAL' ]]
    then
        echo "/cfs/home/u035904/remote-sensing-project/Datasets/RSICD_optimal"
    elif [[ "$1" == 'UCM_ORIGINAL' ]]
    then
        echo "/cfs/home/u035904/remote-sensing-project/Datasets/UCM_Captions"
    elif [[ "$1" == 'Sydney_ORIGINAL' ]]
    then
        echo "/cfs/home/u035904/remote-sensing-project/Datasets/Sydney_Captions"
    elif [[ "$1" == 'RSICD' ]]
    then
        echo "/cfs/home/u035904/remote-sensing-project/Datasets/RSICD_optimal"
    elif [[ "$1" == 'UCM' ]]
    then
        echo "/cfs/home/u035904/remote-sensing-project/Datasets/UCM_Captions"
    elif [[ "$1" == 'Sydney' ]]
    then
        echo "/cfs/home/u035904/remote-sensing-project/Datasets/Sydney_Captions"
    else
        echo "dataset name $1 not implemented"
        exit 1
    fi
}

dataset='Sydney_ORIGINAL'
path=$( get_dataset_path $dataset)
thresh_few_shot=0

# Inputs
few_shot_input="${path}/few_shot_prompts/${dataset}_test_retrieved_SigLIP_FT_p${thresh_few_shot}_k10_datastore_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json"
coverage_descriptions="/cfs/home/u035904/remote-sensing-project/classification/land_coverage.json"
usage_descriptions="/cfs/home/u035904/remote-sensing-project/classification/land_usage.json"
datastore_json="/cfs/home/u035904/remote-sensing-project/rslmcap/retrieved_p0_k10_datastore_SigLIP_FT_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json"
output_path_dir="${path}"

visual_model="google/siglip2-large-patch16-256"

for dataset in RSICD_ORIGINAL UCM_ORIGINAL Sydney_ORIGINAL NWPU; do

    path=$( get_dataset_path $dataset)

    few_shot_input="${path}/few_shot_prompts/${dataset}_test_retrieved_SigLIP_FT_p${thresh_few_shot}_k10_datastore_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json"
    output_path_dir="${path}"

    time python lmcap/PageRank.py \
        --few_shot_input "$few_shot_input" \
        --coverage_descriptions "$coverage_descriptions" \
        --usage_descriptions "$usage_descriptions" \
        --datastore_json "$datastore_json" \
        --output_path_dir "$output_path_dir" \
        --dataset "$dataset" \
        --batch-size=128 \
        --thresh_few_shot "$thresh_few_shot" \
        --visual-model=$visual_model
        #--use_classification 
    date
done
