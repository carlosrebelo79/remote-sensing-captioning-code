#!/bin/bash
#SBATCH --job-name=fromage_script_retrieval_metrics
# The line below writes to a logs dir inside the one where sbatch was called
# %x will be replaced by the job name, and %j by the job id
#SBATCH --output=%x-%j.out
#SBATCH -n 1 # Number of tasks
#SBATCH --cpus-per-task 1  # number cpus per task

#SBATCH --mem=200000 # Memory - Use up to 2GB per requested CPU as a rule of thumb
#SBATCH --time=0 # No time limit
# The line below is asking for for three 20 GBs GPUs 
#SBATCH --gres=gpu:nvidia_a100-sxm4-40gb:1          #gres=gpu:nvidia_a100-pcie-40gb:1 #gres:gpu:nvidia_a100-sxm4-40gb:1 #--gres=gpu:3g.20gb:1 # GPU Options gpu:3g.20gb:<1-12> OR gpu:7g.40gb:<1-2> # shard:5 

# Activate Conda environment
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

#  wandb disabled

# run name 'vqamed-mlm-realformer-effnetv2-ASLSingleLabel-1'
# run program
dataset='RSICD_ORIGINAL'
datastore="NWPU,RSICD_ORIGINAL,UCM_ORIGINAL,Sydney_ORIGINAL"
save_path="/cfs/home/u035904/remote-sensing-project/rslmcap/"
threshold=0
img_threshold=0

land_coverage_json="/cfs/home/u035904/remote-sensing-project/classification/land_coverage.json"
land_usage_json="/cfs/home/u035904/remote-sensing-project/classification/land_usage.json"
k_coverage=5  
k_usage=5  

date

echo "DATASTORE"

time python lmcap/create_datastore.py --visual-model='google/siglip2-large-patch16-256' \
    --exp_name='fromage_exp' --log-base-dir=${HOME}/runs --start_exp_number=1  --batch-size=64  --val-batch-size=32 \
    --precision='fp32' --dataset=$dataset --val-dataset=$dataset \
    --load_only_clip --max-len=77 \
    --datastore_multiple_datasets=$datastore \
    --k=10 --threshold=$threshold --img_threshold=$img_threshold \
    --save_dir=$save_path \
    --land_coverage_json=$land_coverage_json \
    --land_usage_json=$land_usage_json \
    --k_coverage=$k_coverage \
    --k_usage=$k_usage    
    #--scores_path='/user/home/j.silva/runs/fromage_exp_820/scores.pth' \


date

# load_only_clip means that it will use CLIP only for inference, i.e. won't do any fine tuning or new training, it is going to use it as it is
