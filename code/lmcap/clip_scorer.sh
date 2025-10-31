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

# === CSV summary setup (CLIP score only, with language) ===
summary_csv="${HOME}/remote-sensing-project/runs/clipscore_summary_translated.csv"
# Create CSV with header if it does not exist
if [ ! -f "$summary_csv" ]; then
  echo "timestamp,exp,dataset,language,clipscore,log_dir" > "$summary_csv"
fi

append_clip_to_csv () {
  local log_file="$1"; local exp_id="$2"; local dataset_name_col="$3"; local language_col="$4"; local log_dir="$5"
  python - "$summary_csv" "$log_file" "$exp_id" "$dataset_name_col" "$language_col" "$log_dir" <<'PY'
import sys, re, datetime
csv_path, log_path, exp, dataset, language, log_dir = sys.argv[1:]
text = open(log_path, 'r', encoding='utf-8', errors='ignore').read()

# Helper to extract the last plausible numeric value from a line
num_pattern = re.compile(r"(?:tensor\()?(?P<num>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)(?:\))?")

def extract_number(line):
    candidates = [m.group('num') for m in num_pattern.finditer(line)]
    # Keep only values in a plausible range [0, 100]
    def ok(v):
        try:
            x = float(v)
            return 0.0 <= x <= 100.0
        except Exception:
            return False
    vals = [v for v in candidates if ok(v)]
    return vals[-1] if vals else ""

lines = text.splitlines()
# 1) Prefer lines that mention clip & score AND final/average/mean
priority_idxs = [i for i,ln in enumerate(lines)
                 if ('clip' in ln.lower() and 'score' in ln.lower() and any(w in ln.lower() for w in ('final','average','mean')))]
# 2) Otherwise, any line that has clip & score
fallback_idxs = [i for i,ln in enumerate(lines) if ('clip' in ln.lower() and 'score' in ln.lower())]

score = ""
for idxs in (priority_idxs, fallback_idxs):
    for i in reversed(idxs):  # take the last occurrence
        val = extract_number(lines[i])
        if val:
            score = val
            break
    if score:
        break

# If still nothing, leave empty; the CSV append still occurs so we can debug later

ts = datetime.datetime.now().isoformat(timespec='seconds')
row = [ts, exp, dataset, language, score, log_dir]
with open(csv_path, 'a') as f:
    f.write(",".join(map(str, row)) + "\n")
print(f"[CSV] {dataset}, lang={language}, exp={exp}, log_dir={log_dir} -> CLIPScore={score}")
PY
}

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

extract_lang() {
    local input_string=$1
    local lang=${input_string#caption_}
    echo $lang
}

DATASETS=(
"RSICD_ORIGINAL"
)

datastore="NWPU,RSICD_ORIGINAL,UCM_ORIGINAL,Sydney_ORIGINAL"
visual_model="google/siglip2-large-patch16-256" 
translated=true
#exp='1'
#exp_ingles='0'
LOG_DIR=("remote-sensing-project/runs/gemma_VL_12B") # runs_rslmcap runs_rslmcap/multilang
#results_fn="${base_dir}/RSICD_ORIGINAL_3_in_contextTrue_test.beam_3.json"
#LANGUAGES=("caption_Portuguese" "caption_Spanish" "caption_French" "caption_German" "caption_Dutch" "caption_Italian" "caption_Korean" "caption_Chinese" "caption_Russian")
LANGUAGES=("caption_Dutch")

for log_dir in "${LOG_DIR[@]}"; do
    
    if [ "$log_dir" == "remote-sensing-project/runs/gemma_VL_12B" ]; then
        exp_ingles='0'
        exp='5'        
    fi

    for dataset in "${DATASETS[@]}"; do
        if [ "$translated" == "false" ]; then
            lang="English"
            path=$( get_dataset_path $dataset)
            echo "ds path $dataset $path"
            base_dir="/cfs/home/u035904/${log_dir}/fromage_exp_${exp_ingles}/outputs/"
            
            if [ "$dataset" == "RSICD_ORIGINAL" ]; then
                base_dir="/cfs/home/u035904/${log_dir}/fromage_exp/outputs/"
                echo "not sequential dirs $exp, dir $base_dir"
            fi
            if [ [ "$dataset" == "RSICD_ORIGINAL" ] && [ "$log_dir" == "remote-sensing-project/runs/EuroLLM_22B" ] ]; then
                base_dir="/cfs/home/u035904/${log_dir}/fromage_exp_4/outputs/"
                echo "not sequential dirs $exp, dir $base_dir"                
            fi

            results_fn="${base_dir}/${dataset}_3_in_contextTrue_test.beam_3.json"

            # Log file for this dataset/experiment (English)
            log_file="${base_dir}/clipscore_${dataset}_English_exp${exp}.log"
            mkdir -p "$(dirname "$log_file")"

            date

            set -o pipefail
            python lmcap/clip_scorer.py --visual-model=$visual_model \
                --exp_name='fromage_exp' --log-base-dir=${HOME}/runs --start_exp_number=1  --batch-size=128 \
                --references_json="${path}/coco_test.json" \
                --precision='fp32' --dataset=$dataset \
                --load_only_clip --max-len=77 \
                --ds_dir=$path \
                --results_fn=$results_fn \
                2>&1 | tee "$log_file"

            # Append CLIP score to CSV summary (English)
            append_clip_to_csv "$log_file" "$exp_ingles" "$dataset" "English" "$log_dir"

        fi
        
        for i in "${!LANGUAGES[@]}"; do
            language="${LANGUAGES[$i]}"
            lang=$(extract_lang $language)
            path=$( get_dataset_path $dataset)
            echo "ds path $dataset $path"
            base_dir="/cfs/home/u035904/${log_dir}/fromage_exp_${exp}/outputs/"
            if [ "$exp" == "0" ]; then
                base_dir="/cfs/home/u035904/${log_dir}/fromage_exp/outputs/"
            fi

            results_fn="${base_dir}/${dataset}_3_in_contextTrue_test.beam_3.json"

            # Log file per dataset/language/experiment
            log_file="${base_dir}/clipscore_${dataset}_${lang}_exp${exp}.log"
            mkdir -p "$(dirname "$log_file")"

            date

            set -o pipefail
            python lmcap/clip_scorer.py --visual-model=$visual_model \
                --exp_name='fromage_exp' --log-base-dir=${HOME}/runs --start_exp_number=1  --batch-size=128 \
                --references_json="${path}/coco_test.json" \
                --precision='fp32' --dataset=$dataset \
                --load_only_clip --max-len=77 \
                --ds_dir=$path \
                --results_fn=$results_fn \
                2>&1 | tee "$log_file"

            # Append CLIP score to CSV summary for this language
            append_clip_to_csv "$log_file" "$exp" "$dataset" "$lang" "$log_dir"
            
            exp=$((exp + 1))

        done

        if [ "$log_dir" == "remote-sensing-project/runs/EuroVLM_9B" ]; then
            exp=$((exp + 1))       
        fi
        if [ "$log_dir" == "remote-sensing-project/runs/gemma_VL_12B" ]; then
            exp=$((exp + 1))        
        fi
        


    date	

    done

done
date
