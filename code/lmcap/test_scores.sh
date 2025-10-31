#!/bin/bash
#SBATCH --job-name=fromage_script_test_scores
# The line below writes to a logs dir inside the one where sbatch was called
# %x will be replaced by the job name, and %j by the job id
#SBATCH --output=%x-%j.out
#SBATCH -n 1 # Number of tasks
#SBATCH --cpus-per-task 1  # number cpus per task

#SBATCH --mem=20000 # Memory - Use up to 2GB per requested CPU as a rule of thumb
#SBATCH --time=0 # No time limit
#SBATCH --nodelist=nscluster
# The line below is asking for for three 20 GBs GPUs 

# Activate Conda environment
eval "$(conda shell.bash hook)"
conda activate remote-sensing-env

# Choose the correct GPU
# Set CUDA device order to PCI_BUS_ID
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="5"

# change dir to where we want to run scripts
cd ${HOME}/remote-sensing-project/code


# pythonpath
export PYTHONPATH=${HOME}/remote-sensing-project:${HOME}/remote-sensing-project/Datasets:${PYTHONPATH}

# === CSV summary setup ===
summary_csv="${HOME}/remote-sensing-project/runs/metrics_summary.csv"
# Ensure CSV header
if [ ! -f "$summary_csv" ]; then
  echo "timestamp,exp,dataset,language,k,in_context,beam,BLEU1,BLEU4,CIDEr,log_dir" > "$summary_csv"
fi

# Helper: append metrics parsed from a log file to the CSV
append_metrics_to_csv () {
  local log_file="$1"; local exp_id="$2"; local dataset="$3"; local language="$4"; local k_val="$5"; local inctx="$6"; local log_dir="$7"
  python - "$summary_csv" "$log_file" "$exp_id" "$dataset" "$language" "$k_val" "$inctx" "$log_dir" <<'PY'
import sys, re, datetime
csv_path, log_path, exp, dataset, language, k, in_context, log_dir = sys.argv[1:]
text = open(log_path, 'r', encoding='utf-8', errors='ignore').read()

def grab(patterns):
    for p in patterns:
        m = re.search(p, text, flags=re.I)
        if m:
            return m.group(1)
    return ""

# Try to be robust to different print styles
bleu1 = grab([r'Bleu[_\-\s]?1[:=\s]+([0-9.]+)', r'BLEU[_\-\s]?1[:=\s]+([0-9.]+)'])
bleu4 = grab([r'Bleu[_\-\s]?4[:=\s]+([0-9.]+)', r'BLEU[_\-\s]?4[:=\s]+([0-9.]+)'])
cider = grab([r'CIDEr[:=\s]+([0-9.]+)', r'Cider[:=\s]+([0-9.]+)'])

ts = datetime.datetime.now().isoformat(timespec='seconds')
beam = "3"
row = [ts, exp, dataset, language, k, in_context, beam, bleu1, bleu4, cider, log_dir]
with open(csv_path, 'a') as f:
    f.write(",".join(map(str,row)) + "\n")
print(f"[CSV] {dataset},{language},exp={exp},k={k},in_context={in_context},log_dir={log_dir} -> BLEU1={bleu1}, BLEU4={bleu4}, CIDEr={cider}")
PY
}


# run name "vqamed-mlm-realformer-effnetv2-ASLSingleLabel-1"
# run program


get_dataset_path() {
    if [[ "$1" == "NWPU" ]]
    then
        echo "/cfs/home/u035904/remote-sensing-project/Datasets/NWPU-Captions/"
    elif [[ "$1" == 'RSICD_ORIGINAL' ]]
    then
        echo "/cfs/home/u035904/remote-sensing-project/Datasets/RSICD_optimal/"
    elif [[ "$1" == 'UCM_ORIGINAL' ]]
    then
        echo "/cfs/home/u035904/remote-sensing-project/Datasets/UCM_Captions/"
    elif [[ "$1" == 'Sydney_ORIGINAL' ]]
    then
        echo "/cfs/home/u035904/remote-sensing-project/Datasets/Sydney_Captions/"
    elif [[ "$1" == 'RSICD' ]]
    then
        echo "/cfs/home/u035904/remote-sensing-project/Datasets/RSICD_optimal/"
    elif [[ "$1" == 'UCM' ]]
    then
        echo "/cfs/home/u035904/remote-sensing-project/Datasets/UCM_Captions/"
    elif [[ "$1" == 'Sydney' ]]
    then
        echo "/cfs/home/u035904/remote-sensing-project/Datasets/Sydney_Captions/"
    else
        echo "dataset name $1 not implemented"
        exit 1
    fi
}

extract_lang() {
    local input_string=$1
    local lang=${input_string#caption_}
    echo $lang
}

# global args
exp='0'
# log_dir="runs_tower/runs_tower_all" #"runs_tower" "runs_tower/runs_tower_all"
log_dir="remote-sensing-project/runs/gemma_VL_12B" # runs_rslmcap runs_rslmcap/multilang
base_dir="/cfs/home/u035904/${log_dir}/fromage_exp_${exp}/outputs/"
#base_dir="/cfs/home/u035904/${log_dir}/fromage_exp/outputs/"

k=3 #4
in_context="True"

################
run_en=false
run_solo=false
sequential_runs=false
run_all_lang=true
################
translated=true
# args for single run
#dataset_name='NWPU'
dataset_name='RSICD_ORIGINAL'
#dataset_name='UCM_ORIGINAL'
#dataset_name='Sydney_ORIGINAL'
lang='Portuguese'
exp_list=(193 194 195 197 199 200 202 204 206)

dataset=$( get_dataset_path $dataset_name)

# args for looping non sequential runs
# only for EN, otherwise is too much
declare -A EXPERIMENT_MAP=(
    ["RSICD_ORIGINAL"]=285
    ["UCM_ORIGINAL"]=286
    ["Sydney_ORIGINAL"]=287
    ["NWPU"]=288
)

if [ "$run_solo" = true ]; then
    if [ "$run_en" = true ]; then
        echo "solo en"
        lang_display="English"
        log_file="${base_dir}score_${dataset_name}_EN_k${k}_ctx${in_context}_exp${exp}.log"
        set -o pipefail
        python lmcap/score.py --results_fn="${base_dir}${dataset_name}_${k}_in_context${in_context}_test.beam_3.json" \
            --annotations_path="${dataset}coco_test.json" \
            --output_dir=${base_dir} \
            --small_eval \
            --sacrebleu_tokenizers 2>&1 | tee "$log_file"
        append_metrics_to_csv "$log_file" "$exp" "$dataset_name" "$lang_display" "$k" "$in_context" "$log_dir"
    else
        if [ "$translated" = true ]; then
            results_fn="${base_dir}${dataset_name}_${k}_in_context${in_context}_test.beam_3.translated_${lang}.json"
        else
            results_fn="${base_dir}${dataset_name}_${k}_in_context${in_context}_test.beam_3.json"
        fi
        echo "processing lang ${lang}... on dataset ${dataset_name}"
        lang_display="${lang}"
        log_file="${base_dir}score_${dataset_name}_${lang_display}_k${k}_ctx${in_context}_exp${exp}.log"
        set -o pipefail
        python lmcap/score.py --results_fn=$results_fn \
                --annotations_path="${dataset}/coco_multilingual/coco_test_${lang}.json" \
                --output_dir=${base_dir} \
                --small_eval \
                --sacrebleu_tokenizers 2>&1 | tee "$log_file"
        append_metrics_to_csv "$log_file" "$exp" "$dataset_name" "$lang_display" "$k" "$in_context" "$log_dir"
    fi
else
    echo "looping"
    LANGUAGES=("caption_Portuguese" "caption_Spanish" "caption_French" "caption_German" "caption_Dutch" "caption_Italian" "caption_Korean" "caption_Chinese" "caption_Russian")
    #LANGUAGES=("caption_Portuguese" "caption_Dutch" "caption_Russian")
    #LANGUAGES=()
    #LANGUAGES=("caption_Dutch" "caption_Portuguese" "caption_Italian" "caption_Spanish" "caption_Korean" "caption_French" "caption_German" "caption_Chinese" "caption_Russian")

    for dataset_name in RSICD_ORIGINAL UCM_ORIGINAL Sydney_ORIGINAL NWPU ; do # RSICD_ORIGINAL UCM_ORIGINAL Sydney_ORIGINAL NWPU
        if [ "$run_en" = true ]; then
            base_dir="/cfs/home/u035904/${log_dir}/fromage_exp_${exp}/outputs/"
            dataset=$( get_dataset_path $dataset_name)
            echo "scoring on ${dataset}"

            if [ "$dataset_name" == "RSICD_ORIGINAL" ]; then
                if [ "$sequential_runs" = false ]; then
                    base_dir="/cfs/home/u035904/${log_dir}/fromage_exp/outputs/"
                    echo "not sequential dirs $exp, dir $base_dir"
                fi
            fi
        
            lang_display="English"
            log_file="${base_dir}score_${dataset_name}_EN_k${k}_ctx${in_context}_exp${exp}.log"
            set -o pipefail
            python lmcap/score.py --results_fn="${base_dir}${dataset_name}_${k}_in_context${in_context}_test.beam_3.json" \
                --annotations_path="${dataset}coco_test.json" \
                --output_dir=${base_dir} \
                --small_eval \
                --sacrebleu_tokenizers 2>&1 | tee "$log_file"
            append_metrics_to_csv "$log_file" "$exp" "$dataset_name" "$lang_display" "$k" "$in_context" "$log_dir"

            if [ "$dataset_name" != "RSICD_ORIGINAL" ]; then
                exp=$((exp + 1))
            fi
        fi

        if [ "$run_all_lang" = true ]; then
            if [ "$translated" = true ]; then
                exp=$((exp + 1))
            fi
            for i in "${!LANGUAGES[@]}"; do
                language="${LANGUAGES[$i]}"
                # exp="${exp_list[$i]}"
                dataset=$( get_dataset_path $dataset_name)
                lang=$(extract_lang $language)
                base_dir="/cfs/home/u035904/${log_dir}/fromage_exp_${exp}/outputs/"
                echo "script: dataset ${dataset} language ${language} ${lang} ${exp} with basedir ${base_dir}"
                lang_display="${lang}"
                log_file="${base_dir}score_${dataset_name}_${lang_display}_k${k}_ctx${in_context}_exp${exp}.log"
                set -o pipefail
                if [ "$translated" = true ]; then
                    results_fn="${base_dir}${dataset_name}_${k}_in_context${in_context}_test.beam_3.translated_${lang}.json"
                else
                    results_fn="${base_dir}${dataset_name}_${k}_in_context${in_context}_test.beam_3.json"
                fi
                python lmcap/score.py --results_fn=$results_fn \
                --annotations_path="${dataset}/coco_multilingual/coco_test_${lang}.json" \
                --output_dir=${base_dir} \
                --small_eval \
                --sacrebleu_tokenizers 2>&1 | tee "$log_file"
                append_metrics_to_csv "$log_file" "$exp" "$dataset_name" "$lang_display" "$k" "$in_context" "$log_dir"
                exp=$((exp + 1))
            done
        fi
        
    done
fi

date


# python lmcap/score.py --results_fn="/user/home/j.silva/runs_tower/fromage_exp_623/outputs/rerank_RSICD_ORIGINAL_4_in_contextTrue_test.beam_3.top_3.json" \
#             --annotations_path="/user/home/j.silva/Remote_Sensing_Datasets/RSICD_optimal/coco_test.json" \
#             --output_dir="/user/home/j.silva/runs_tower/fromage_exp_623/outputs/" \
#             --small_eval \
