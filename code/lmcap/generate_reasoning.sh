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

# eval "$(conda shell.bash hook)"

# activate desired environment
# source ~/rs_env_2/env/bin/activate
eval "$(conda shell.bash hook)"
conda activate remote-sensing-env

# Choose the correct GPU
# Set CUDA device order to PCI_BUS_ID
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="4"

# change dir to where we want to run scripts
cd ${HOME}/remote-sensing-project/code

# pythonpath
export PYTHONPATH=${HOME}/remote-sensing-project:${HOME}/remote-sensing-project/Datasets:${PYTHONPATH}

get_dataset_path() {
    if [[ "$1" == "NWPU" ]]
    then
        echo "/cfs/home/u035904/remote-sensing-project/Datasets/NWPU-Captions/"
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
"Sydney_ORIGINAL"
"RSICD_ORIGINAL"
"NWPU"
"UCM_ORIGINAL"
)

#LANGUAGES=("caption_Portuguese" "caption_Spanish" "caption_French" "caption_German" "caption_Dutch" "caption_Italian" "caption_Korean" "caption_Chinese" "caption_Russian")
#LANGUAGES=("caption_Portuguese" "caption_Spanish" "caption_French" "caption_German" "caption_Italian")

log_base_dir="/cfs/home/u035904/remote-sensing-project/runs/reasoning"

land_coverage_json_path="/cfs/home/u035904/remote-sensing-project/classification/land_coverage.json"
land_usage_json_path="/cfs/home/u035904/remote-sensing-project/classification/land_usage.json"

datastore="NWPU,RSICD_ORIGINAL,UCM_ORIGINAL,Sydney_ORIGINAL"
visual_model='google/siglip2-large-patch16-256'
# vm_weights_dir_base="/user/home/j.silva/dino/bs128-half-lr-one-translation-v7/xlm-roberta-base-ViT-B-32-laion5b_s13b_b90k-UCM_RSICD_RSITMD.pth.tar"
#vm_weights_dir="/data/j.silva/dino/bs128-half-lr-one-translation-v5/xlm-roberta-base-ViT-B-32-laion5b_s13b_b90k-NWPU_UCM_Sydney_RSICD_RSITMD.pth.tar"
#llm="Unbabel/TowerInstruct-7B-v0.2"
#llm="meta-llama/Llama-3.3-70B-Instruct"
llm="utter-project/EuroLLM-9B-Instruct"
#llm="google/gemma-3-12b-it"
#llm="Qwen/Qwen3-32B"
#lm="meta-llama/Meta-Llama-3.1-8B-Instruct"

batch_size_llm=6
K=3
N=3
K_coverage=2
K_usage=2
# threshold_img_txt=0
# threshold_img_img=0
threshold=0
thresh=0
datastore_path="/cfs/home/u035904/remote-sensing-project/rslmcap/retrieved_p0_k10_datastore_SigLIP_FT_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json" # '/user/home/j.silva/Remote_Sensing_Datasets/modified/RSICD/retrieved.json'
max_caption_len=1500

#use_class=True
use_class=False

pagerank=true
#pagerank=false

vllm=false

if [ "$vllm" = true ]; then
    path_vllm="vllm/"
else
    path_vllm=""
fi


echo "path_vllm ${path_vllm}"
# --scores_path="/user/home/j.silva/runs/fromage_exp_871/scores.pth" \

for dataset in "${DATASETS[@]}"; do

    path=$( get_dataset_path $dataset)
    echo "ds path $dataset $path"

    date
    if [ "$pagerank" = true ]; then
        path_retrieved="${path}/reranked_few_shot_prompts/${dataset}_reranked_test_retrieved_p${thresh}_k10_SigLIP_FT_Class${use_class}_datastore_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json"
        pagerank_flag="--pagerank"
        reranked_few_shot_info="${path}/reranked_few_shot_prompts/${dataset}_reranked_SigLIP_FT_Class${use_class}_k10_gold_caption_orders.json"
        pagerank_reasoning="True"
    else
        path_retrieved="${path}/few_shot_prompts/${dataset}_test_retrieved_p${threshold}_k10_datastore_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json"
        pagerank_flag=""
        reranked_few_shot_info=""
    fi

    python lmcap/${path_vllm}generate_reasoning.py --visual-model=$visual_model \
        --llm_name=$llm --batch_size_lm=$batch_size_llm \
        --exp_name='fromage_exp' --log-base-dir=$log_base_dir --start_exp_number=1  --batch-size=64  --val-batch-size=32 \
        --precision='fp16' --dataset=$dataset --val-dataset=$dataset \
        --load_only_clip --max-len=77 \
        --k=$K --N=$N --in_context --fixed_topk \
        --k_coverage=$K_coverage --k_usage=$K_usage \
        --support_caps=$datastore_path \
        --retrieved_info=$path_retrieved \
        --use_chat_template $pagerank_flag --reranked_few_shot_info=$reranked_few_shot_info \
        --datastore_multiple_datasets=$datastore \
        --use_CoT --generate_reasoning \
        --threshold=$threshold \
        --ds_dir=$path \
        --max_caption_len=$max_caption_len \
        --support_land_coverage=$land_coverage_json_path \
        --support_land_usage=$land_usage_json_path \
        --beam_size=1 


    for language in "${LANGUAGES[@]}"; do
        python lmcap/${path_vllm}generate_reasoning.py --visual-model=$visual_model \
        --llm_name=$llm --batch_size_lm=$batch_size_llm \
        --exp_name='fromage_exp' --log-base-dir=$log_base_dir --start_exp_number=1  --batch-size=64  --val-batch-size=32 \
        --precision='fp16' --dataset=$dataset --val-dataset=$dataset \
        --load_only_clip --max-len=77 \
        --k=$K --N=$N --in_context --fixed_topk \
        --k_coverage=$K_coverage --k_usage=$K_usage \
        --support_caps=$datastore_path \
        --retrieved_info=$path_retrieved \
        --use_chat_template $pagerank_flag --reranked_few_shot_info=$reranked_few_shot_info \
        --datastore_multiple_datasets=$datastore \
        --use_CoT --generate_reasoning \
        --threshold=$threshold \
        --ds_dir=$path \
        --max_caption_len=$max_caption_len \
        --support_land_coverage=$land_coverage_json_path \
        --support_land_usage=$land_usage_json_path \
        --beam_size=1 \
        --language=$language \
        --translate 
    done
done

date