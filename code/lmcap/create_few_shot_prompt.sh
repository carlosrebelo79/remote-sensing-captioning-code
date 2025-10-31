#!/bin/bash
#SBATCH --job-name=fromage_script_retrieval_metrics
# The line below writes to a logs dir inside the one where sbatch was called
# %x will be replaced by the job name, and %j by the job id
#SBATCH --output=%x-%j.out
#SBATCH -n 1 # Number of tasks
#SBATCH --cpus-per-task 1  # number cpus per task

#SBATCH --mem=100000 # Memory - Use up to 2GB per requested CPU as a rule of thumb
#SBATCH --time=0 # No time limit
# The line below is asking for for three 20 GBs GPUs 
#SBATCH --gres=gpu:nvidia_a100-sxm4-40gb:1          #gres=gpu:nvidia_a100-pcie-40gb:1 #gres:gpu:nvidia_a100-sxm4-40gb:1 #--gres=gpu:3g.20gb:1 # GPU Options gpu:3g.20gb:<1-12> OR gpu:7g.40gb:<1-2> # shard:5 

eval "$(conda shell.bash hook)"
conda activate remote-sensing-env

# Choose the correct GPU
# Set CUDA device order to PCI_BUS_ID
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="1"

# change dir to where we want to run scripts
cd ${HOME}/remote-sensing-project/code

# pythonpath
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

DATASETS=(
"RSICD_ORIGINAL"
"UCM_ORIGINAL"
"Sydney_ORIGINAL"
"NWPU"
)

datastore="NWPU,RSICD_ORIGINAL,UCM_ORIGINAL,Sydney_ORIGINAL"
visual_model="google/siglip2-large-patch16-256"

min_val=0
q1=0.447697177529335

K=10
threshold_img_txt=$min_val
threshold_img_img=$min_val
threshold=0
# --scores_path="/user/home/j.silva/runs/fromage_exp_871/scores.pth" \

# New arguments for land coverage and land usage classification
land_coverage_json="/cfs/home/u035904/remote-sensing-project/classification/land_coverage.json"
land_usage_json="/cfs/home/u035904/remote-sensing-project/classification/land_usage.json"
k_coverage=10  
k_usage=10

for dataset in "${DATASETS[@]}"; do

    path=$( get_dataset_path $dataset)
    echo "ds path $dataset $path"
    echo "thresh $threshold $threshold_img_txt $threshold_img_img"

    date

    python lmcap/create_few_shot_prompt.py --visual-model=$visual_model \
        --exp_name='fromage_exp' --log-base-dir=${HOME}/runs --start_exp_number=1  --batch-size=128 \
        --precision='fp32' --dataset=$dataset --val-dataset=$dataset \
        --load_only_clip --max-len=77 \
        --datastore_multiple_datasets=$datastore \
        --k=$K \
        --threshold_img_txt=$threshold_img_txt --threshold_img_img=$threshold_img_img --threshold=$threshold \
        --ds_dir=$path \
        --land_coverage_json=$land_coverage_json \
        --land_usage_json=$land_usage_json \
        --k_coverage=$k_coverage \
	    --k_usage=$k_usage

date	

done

date
