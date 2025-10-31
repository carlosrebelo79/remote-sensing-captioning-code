#!/bin/bash
#SBATCH --job-name=lmcap_eval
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
# source ~/unsloth/bin/activate
#source ~/venvs/remote-sensing-env/bin/activate
# Activate Conda environment
eval "$(conda shell.bash hook)"
conda activate remote-sensing-env

# Choose the correct GPU
# Set CUDA device order to PCI_BUS_ID
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="6"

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

# DATASETS=("RSICD_ORIGINAL" "UCM_ORIGINAL" "Sydney_ORIGINAL" "NWPU")
LANGUAGES=("caption_Portuguese" "caption_Spanish" "caption_French" "caption_German" "caption_Dutch" "caption_Italian" "caption_Korean" "caption_Chinese" "caption_Russian")
#LANGUAGES=("caption_Portuguese" "caption_Spanish" "caption_French" "caption_German")
#LANGUAGES=("caption_Dutch" "caption_Italian" "caption_Korean" "caption_Chinese" "caption_Russian")
#LANGUAGES=("caption_Portuguese" "caption_Dutch" "caption_Russian")

datastore_path="/cfs/home/u035904/remote-sensing-project/rslmcap/retrieved_p0_k10_datastore_SigLIP_FT_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json" # '/user/home/j.silva/Remote_Sensing_Datasets/modified/RSICD/retrieved.json'
datastore="RSICD_ORIGINAL,UCM_ORIGINAL,Sydney_ORIGINAL,NWPU"
#visual_model='hf-hub:joaodaniel/RS-M-CLIP'
visual_model='google/siglip2-large-patch16-256'
#visual_model='openai/clip-vit-large-patch14'
#llm="shuyuej/aya-23-35B-GPTQ"
#llm="shuyuej/aya-23-8B-GPTQ"
#llm="TheBloke/TowerInstruct-7B-v0.1-GPTQ"
#llm="meta-llama/Llama-3.3-70B-Instruct"
#llm="meta-llama/Meta-Llama-3.1-8B-Instruct"
#llm="Unbabel/TowerInstruct-7B-v0.2" # "Unbabel/TowerInstruct-7B-v0.1" #"Unbabel/TowerInstruct-Mistral-7B-v0.2" # 'Unbabel/TowerInstruct-7B-v0.1' # 'mistralai/Mistral-7B-Instruct-v0.2'
#llm="utter-project/EuroLLM-9B-Instruct"
#llm="utter-project/EuroLLM-22B-Instruct-Preview"
llm="google/gemma-3-12b-it"
#llm="Qwen/Qwen3-32B"
#llm='Qwen/Qwen3-8B'
#llm='Unbabel/Tower-Plus-72B'
#llm='Qwen/Qwen3-32B-AWQ'
#llm="Unbabel/TowerInstruct-13B-v0.1"
#llm="meta-llama/Llama-4-Scout-17B-16E-Instruct"
#CohereForAI/aya-101 CohereForAI/aya-23-8B
land_coverage_json_path="/cfs/home/u035904/remote-sensing-project/classification/land_coverage.json"
land_usage_json_path="/cfs/home/u035904/remote-sensing-project/classification/land_usage.json"

# if both false runs in EN for all datasets
run_solo=false
run_all_languages=true
run_en=true

#dataset='NWPU' # RSICD_ORIGINAL #UCM_ORIGINAL # Sydney_ORIGINAL NWPU
#dataset='RSICD_ORIGINAL'
dataset='Sydney_ORIGINAL'
#dataset='UCM_ORIGINAL'
#language='caption_Spanish'
language='English'

# log_base_dir=${HOME}/runs_tower_all/ # ${HOME}/runs runs_tower #runs_tower_all
if [ "$run_all_languages" = true ]; then
    log_base_dir="/cfs/home/u035904/remote-sensing-project/runs/gemma_12B_LLM_Nk5"
else
    log_base_dir="/cfs/home/u035904/remote-sensing-project/runs/gemma_12B_LLM_Nk5"
fi

echo "log_base_dir ${log_base_dir}"

# openai-community/gpt2-medium
# Unbabel/TowerInstruct-7B-v0.1
# facebook/xglm-564M
batch_size_llm=5
K=5
N=5
K_coverage=3
K_usage=3
# threshold of "quality" used, if 0 just returns every captions within K
thresh=0
vllm=false
#use_class=True
use_class=False

#pagerank=false
pagerank=true

# Better for inference
if [ "$vllm" = true ]; then
    path_vllm="vllm/"
else
    path_vllm=""
fi

path=$( get_dataset_path $dataset)

if [ "$pagerank" = true ]; then
    path_retrieved="${path}/reranked_few_shot_prompts/${dataset}_reranked_test_retrieved_p${thresh}_k10_SigLIP_FT_Class${use_class}_datastore_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json"
    pagerank_flag="--pagerank"
    reranked_few_shot_info="${path}/reranked_few_shot_prompts/${dataset}_reranked_SigLIP_FT_Class${use_class}_k10_gold_caption_orders.json"
    pagerank_reasoning="True"
else
    path_retrieved="${path}/few_shot_prompts/${dataset}_test_retrieved_p${thresh}_k10_datastore_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json"
    pagerank_flag=""
    reranked_few_shot_info=""
    pagerank_reasoning="False"
fi

echo "path_vllm ${path_vllm}"

if [ "$run_solo" = true ]; then
    echo "solo run"

    echo "ds path $dataset $path"

    path=$( get_dataset_path $dataset)
    echo "looping en ${dataset}, path=$path"

    echo "script: dataset ${dataset} language: ${language} path: ${path} ..."
        time python lmcap/${path_vllm}eval.py --visual-model=$visual_model \
        --llm_name=$llm --batch_size_lm=$batch_size_llm \
        --exp_name='fromage_exp' --log-base-dir=$log_base_dir --start_exp_number=1  --batch-size=64  --val-batch-size=32 \
        --precision='fp16' --dataset=$dataset --val-dataset=$dataset \
        --load_only_clip --max-len=77 \
        --k=$K --N=$N --k_coverage=$K_coverage --k_usage=$K_usage \
        --support_caps=$datastore_path \
        --retrieved_info=$path_retrieved \
        --use_chat_template $pagerank_flag --reranked_few_shot_info=$reranked_few_shot_info \
        --datastore_multiple_datasets=$datastore \
        --fixed_topk \
        --in_context \
        --beam_size=3 \
        --support_land_coverage=$land_coverage_json_path \
        --support_land_usage=$land_usage_json_path \
        --reasoning_info="${path}/reasoning/${dataset}_test_reasoning_Gemma_12B_LM_p${thresh}_fixed_topkTrue_k${K}_${language}_Classif${use_class}_PageRank${pagerank_reasoning}_datastore_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json" \
        --use_CoT 
        #--language=$language \
        #--translate \

else
    echo "looping"
    if [ "$run_all_languages" = true ]; then
        for dataset in RSICD_ORIGINAL UCM_ORIGINAL Sydney_ORIGINAL NWPU ; do # RSICD_ORIGINAL UCM_ORIGINAL Sydney_ORIGINAL NWPU
            path=$( get_dataset_path $dataset)
            if [ "$pagerank" = true ]; then
                path_retrieved="${path}/reranked_few_shot_prompts/${dataset}_reranked_test_retrieved_p${thresh}_k10_SigLIP_FT_Class${use_class}_datastore_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json"
                pagerank_flag="--pagerank"
                reranked_few_shot_info="${path}/reranked_few_shot_prompts/${dataset}_reranked_SigLIP_FT_Class${use_class}_k10_gold_caption_orders.json"
                pagerank_reasoning="True"
            else
                path_retrieved="${path}/few_shot_prompts/${dataset}_test_retrieved_SigLIP_FT_p${thresh}_k10_datastore_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json"
                pagerank_flag=""
                reranked_few_shot_info=""
                pagerank_reasoning="False"
            fi
            
            if [ "$run_en" = true ]; then
                if [ "$dataset" == "NWPU" ]; then
                    echo "script: dataset ${dataset} language: English path: ${path} ..."
                        time python lmcap/${path_vllm}eval.py --visual-model=$visual_model \
                        --llm_name=$llm --batch_size_lm=$batch_size_llm \
                        --exp_name='fromage_exp' --log-base-dir=$log_base_dir --start_exp_number=1  --batch-size=64  --val-batch-size=32 \
                        --precision='fp16' --dataset=$dataset --val-dataset=$dataset \
                        --load_only_clip --max-len=77 \
                        --k=$K --N=$N --k_coverage=$K_coverage --k_usage=$K_usage \
                        --support_caps=$datastore_path \
                        --retrieved_info=$path_retrieved \
                        --use_chat_template $pagerank_flag --reranked_few_shot_info=$reranked_few_shot_info \
                        --datastore_multiple_datasets=$datastore \
                        --fixed_topk \
                        --in_context \
                        --beam_size=3 \
                        --support_land_coverage=$land_coverage_json_path \
                        --support_land_usage=$land_usage_json_path \
                        #--reasoning_info="${path}/reasoning/${dataset}_test_reasoning_Gemma_12B_LM_p${thresh}_fixed_topkTrue_k${K}_caption_Classif${use_class}_PageRank${pagerank_reasoning}_datastore_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json" \
                        #--use_CoT
                else
                    echo "script: dataset ${dataset} language: English path: ${path} ..."
                        time python lmcap/${path_vllm}eval.py --visual-model=$visual_model \
                        --llm_name=$llm --batch_size_lm=$batch_size_llm \
                        --exp_name='fromage_exp' --log-base-dir=$log_base_dir --start_exp_number=1  --batch-size=64  --val-batch-size=32 \
                        --precision='fp16' --dataset=$dataset --val-dataset=$dataset \
                        --load_only_clip --max-len=77 \
                        --k=$K --N=$N --k_coverage=$K_coverage --k_usage=$K_usage \
                        --support_caps=$datastore_path \
                        --retrieved_info=$path_retrieved \
                        --use_chat_template $pagerank_flag --reranked_few_shot_info=$reranked_few_shot_info \
                        --datastore_multiple_datasets=$datastore \
                        --fixed_topk \
                        --in_context \
                        --beam_size=3 \
                        --support_land_coverage=$land_coverage_json_path \
                        --support_land_usage=$land_usage_json_path \
                        #--reasoning_info="${path}/reasoning/${dataset}_test_reasoning_Gemma_12B_LM_p${thresh}_fixed_topkTrue_k${K}_English_Classif${use_class}_PageRank${pagerank_reasoning}_datastore_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json" \
                        #--use_CoT
                fi
            fi

            for language in "${LANGUAGES[@]}"; do
                echo "script: dataset ${dataset} language: ${language} path: ${path} ..."
                time python lmcap/${path_vllm}eval.py --visual-model=$visual_model \
                --llm_name=$llm --batch_size_lm=$batch_size_llm \
                --exp_name='fromage_exp' --log-base-dir=$log_base_dir --start_exp_number=1  --batch-size=64  --val-batch-size=32 \
                --precision='fp16' --dataset=$dataset --val-dataset=$dataset \
                --load_only_clip --max-len=77 \
                --k=$K --N=$N --k_coverage=$K_coverage --k_usage=$K_usage \
                --support_caps=$datastore_path \
                --retrieved_info=$path_retrieved \
                --use_chat_template $pagerank_flag --reranked_few_shot_info=$reranked_few_shot_info \
                --datastore_multiple_datasets=$datastore \
                --fixed_topk \
                --in_context \
                --beam_size=3 \
                --support_land_coverage=$land_coverage_json_path \
                --support_land_usage=$land_usage_json_path \
                --language=$language \
                --translate \
                #--reasoning_info="${path}/reasoning/${dataset}_test_reasoning_EuroLLM_9B_v1_p${thresh}_fixed_topkTrue_k${K}_${language}_Classif${use_class}_PageRank${pagerank_reasoning}_datastore_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json" \
                #--use_CoT 
                #--use_classification \
                
            done
        done
    else
        # EN only
        for dataset in RSICD_ORIGINAL UCM_ORIGINAL Sydney_ORIGINAL NWPU; do # RSICD_ORIGINAL UCM_ORIGINAL Sydney_ORIGINAL NWPU
            path=$( get_dataset_path $dataset)
            echo "looping en ${dataset}, path=$path"
            if [ "$pagerank" = true ]; then
                path_retrieved="${path}/reranked_few_shot_prompts/${dataset}_reranked_test_retrieved_p${thresh}_k10_SigLIP_FT_Class${use_class}_datastore_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json"
                pagerank_flag="--pagerank"
                reranked_few_shot_info="${path}/reranked_few_shot_prompts/${dataset}_reranked_SigLIP_FT_Class${use_class}_k10_gold_caption_orders.json"
                pagerank_reasoning="True"
            else
                path_retrieved="${path}/few_shot_prompts/${dataset}_test_retrieved_SigLIP_FT_p${thresh}_k10_datastore_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json"
                pagerank_flag=""
                reranked_few_shot_info=""
                pagerank_reasoning="False"
            fi
            
            if [ "$run_en" = true ]; then
                if [ "$dataset" == "NWPU" ]; then
                    echo "script: dataset ${dataset} language: English path: ${path} ..."
                        time python lmcap/${path_vllm}eval.py --visual-model=$visual_model \
                        --llm_name=$llm --batch_size_lm=$batch_size_llm \
                        --exp_name='fromage_exp' --log-base-dir=$log_base_dir --start_exp_number=1  --batch-size=64  --val-batch-size=32 \
                        --precision='fp16' --dataset=$dataset --val-dataset=$dataset \
                        --load_only_clip --max-len=77 \
                        --k=$K --N=$N --k_coverage=$K_coverage --k_usage=$K_usage \
                        --support_caps=$datastore_path \
                        --retrieved_info=$path_retrieved \
                        --use_chat_template $pagerank_flag --reranked_few_shot_info=$reranked_few_shot_info \
                        --datastore_multiple_datasets=$datastore \
                        --fixed_topk \
                        --in_context \
                        --beam_size=3 \
                        --support_land_coverage=$land_coverage_json_path \
                        --support_land_usage=$land_usage_json_path \
                        --reasoning_info="${path}/reasoning/${dataset}_test_reasoning_Gemma_12B_LM_p${thresh}_fixed_topkTrue_k${K}_caption_Classif${use_class}_PageRank${pagerank_reasoning}_datastore_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json" \
                        --use_CoT
                else
                    echo "script: dataset ${dataset} language: English path: ${path} ..."
                        time python lmcap/${path_vllm}eval.py --visual-model=$visual_model \
                        --llm_name=$llm --batch_size_lm=$batch_size_llm \
                        --exp_name='fromage_exp' --log-base-dir=$log_base_dir --start_exp_number=1  --batch-size=64  --val-batch-size=32 \
                        --precision='fp16' --dataset=$dataset --val-dataset=$dataset \
                        --load_only_clip --max-len=77 \
                        --k=$K --N=$N --k_coverage=$K_coverage --k_usage=$K_usage \
                        --support_caps=$datastore_path \
                        --retrieved_info=$path_retrieved \
                        --use_chat_template $pagerank_flag --reranked_few_shot_info=$reranked_few_shot_info \
                        --datastore_multiple_datasets=$datastore \
                        --fixed_topk \
                        --in_context \
                        --beam_size=3 \
                        --support_land_coverage=$land_coverage_json_path \
                        --support_land_usage=$land_usage_json_path \
                        --reasoning_info="${path}/reasoning/${dataset}_test_reasoning_Gemma_12B_LM_p${thresh}_fixed_topkTrue_k${K}_English_Classif${use_class}_PageRank${pagerank_reasoning}_datastore_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json" \
                        --use_CoT
                fi
            fi

        done
    fi
fi
# --use_chat_template
# --translate
# --language='caption_Portuguese' 

# Ainda não está implementado
# --everything_in_tgt_language

date
