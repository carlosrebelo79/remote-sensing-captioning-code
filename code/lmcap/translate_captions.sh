# --- Activate Conda environment ---
eval "$(conda shell.bash hook)"
conda activate remote-sensing-env

# --- Choose the correct GPU ---
# Set CUDA device order to PCI_BUS_ID
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="6"

# --- Change dir to where we want to run scripts ---
cd "${HOME}/remote-sensing-project/code/lmcap"

# --- PYTHONPATH ---
export PYTHONPATH=${HOME}/remote-sensing-project:${HOME}/remote-sensing-project/Datasets:${PYTHONPATH}

############################################
# Helper functions
############################################

# Extract 'Portuguese' from 'caption_Portuguese', etc.
extract_lang() {
    local input_string=$1
    local lang=${input_string#caption_}
    echo $lang
}

# Lowercase and remove spaces for safe filenames (e.g., "Portuguese (PT)" -> "portuguese(pt)")
safe_lang_token() {
    local s="$1"
    s=$(echo "$s" | tr '[:upper:]' '[:lower:]')
    s=${s// /}
    echo "$s"
}

############################################
# Global args (edit as needed or override before sourcing)
############################################

# Experiment indexing
exp='5'
exp_ingles='0'

# Where to log and read/write outputs
log_dir="remote-sensing-project/runs/EuroLLM_22B"
# Per-experiment base dir (mirrors prior structure)
base_dir="/cfs/home/u035904/${log_dir}/fromage_exp_${exp}/outputs/"
#base_dir="/cfs/home/u035904/${log_dir}/fromage_exp/outputs/"

base_dir_ingles="/cfs/home/u035904/${log_dir}/fromage_exp/outputs/"
#base_dir_ingles="/cfs/home/u035904/${log_dir}/fromage_exp_${exp_ingles}/outputs/"

# Run switches
run_en=true           # the source captions are in English (we always translate FROM English)
run_solo=false         # run only one (dataset, lang)
sequential_runs=false # mimic prior behavior of switching base_dir for RSICD_ORIGINAL if false
run_all_lang=true    # if true, loop over LANGUAGES

# Dataset/language selection for single run
# dataset_name='NWPU'
dataset_name='RSICD_ORIGINAL'
# dataset_name='UCM_ORIGINAL'
# dataset_name='Sydney_ORIGINAL'
lang='caption_Portuguese'        # target language for translation

# Model / script config
model_name_or_path="Unbabel/TowerInstruct-13B-v0.1"  
translator_py="translate_captions.py"    # path (relative to CWD) to the Python translator
batch_lm=8
max_new_tokens=128
trust_remote_code="--trust_remote_code"  # set to "" to disable

# Filename pattern pieces used to locate input and write output
# These mirror your scoring script naming; adjust if your generator used different names.
k=3
in_context="True"
beam=3

############################################
# Language arrays for bulk runs
############################################
LANGUAGES=("caption_Portuguese" "caption_Spanish" "caption_French" "caption_German" "caption_Dutch" "caption_Italian" "caption_Korean" "caption_Chinese" "caption_Russian")
# LANGUAGES=("caption_Dutch" "caption_Portuguese" "caption_Italian")

############################################
# Helpers to build filenames and run the translator
############################################

build_input_json() {
    local dataset_name="$1"
    local base_dir_in="$2"
    local k="$3"
    local in_context="$4"
    local beam="$5"
    # This is the ENGLISH captions JSON produced by your captioner
    # Example: RSICD_ORIGINAL_0_in_context0_test.beam_3.json
    echo "${base_dir_in}${dataset_name}_${k}_in_context${in_context}_test.beam_${beam}.json"
}

build_output_json() {
    local dataset_name="$1"
    local base_dir_out="$2"
    local k="$3"
    local in_context="$4"
    local beam="$5"
    local lang_display="$6"

    # Example: RSICD_ORIGINAL_0_in_context0_test.beam_3.translated_chinese.json
    echo "${base_dir_out}${dataset_name}_${k}_in_context${in_context}_test.beam_${beam}.translated_${lang_display}.json"
}

run_translate() {
    local dataset_name="$1"
    local base_dir_curr="$2"
    local lang_display="$3"
    local base_dir_curr_ingles="$4"

    local input_json
    input_json=$(build_input_json "$dataset_name" "$base_dir_curr_ingles" "$k" "$in_context" "$beam")

    local output_json
    output_json=$(build_output_json "$dataset_name" "$base_dir_curr" "$k" "$in_context" "$beam" "$lang_display")

    local log_file="${base_dir_curr}translate_${dataset_name}_${lang_display}_k${k}_ctx${in_context}_beam${beam}_exp${exp}.log"

    echo "[INFO] Translating dataset=${dataset_name} → lang=${lang_display}"
    echo "       input:  ${input_json}"
    echo "       output: ${output_json}"
    echo "       log:    ${log_file}"

    mkdir -p "$(dirname "$output_json")"
    set -o pipefail
    python "$translator_py" \
        --model_name_or_path "$model_name_or_path" \
        --input_json "$input_json" \
        --output_json "$output_json" \
        --lang "$lang_display" \
        --batch_lm "$batch_lm" \
        --max_new_tokens "$max_new_tokens" \
        $trust_remote_code 2>&1 | tee "$log_file"
}

############################################
# Main control flow
############################################

if [ "$run_solo" = true ]; then
    # Single (dataset, lang)
    run_translate "$dataset_name" "$base_dir" "$lang" "$base_dir_ingles"

else
    echo "[INFO] Bulk loop over datasets and/or languages"

    # Choose which datasets to loop
    DATASETS=(RSICD_ORIGINAL UCM_ORIGINAL Sydney_ORIGINAL NWPU) # add RSICD_ORIGINAL if needed

    for dataset_name in "${DATASETS[@]}"; do
        base_dir="/cfs/home/u035904/${log_dir}/fromage_exp_${exp}/outputs/"
        base_dir_ingles="/cfs/home/u035904/${log_dir}/fromage_exp_${exp_ingles}/outputs/"

        if [ "$dataset_name" == "RSICD_ORIGINAL" ] && [ "$sequential_runs" = false ]; then
            base_dir_ingles="/cfs/home/u035904/${log_dir}/fromage_exp_4/outputs/"
            echo "[INFO] RSICD_ORIGINAL with sequential_runs=false → base_dir adjusted to: $base_dir"
        fi

        if [ "$run_all_lang" = true ]; then
            for i in "${!LANGUAGES[@]}"; do
                language="${LANGUAGES[$i]}"
                lang_display="$(extract_lang "$language")"
                base_dir="/cfs/home/u035904/${log_dir}/fromage_exp_${exp}/outputs/"
                echo "[LOOP] dataset=${dataset_name} language=${language} → ${lang_display} | exp=${exp} | base_dir=${base_dir}"
                run_translate "$dataset_name" "$base_dir" "$lang_display" "$base_dir_ingles"
                exp=$((exp + 1))
            done
            #exp=$((exp + 1))
            exp_ingles=$((exp_ingles + 1))
        else
            # If not running all languages, at least run the single 'lang' for each dataset
            run_translate "$dataset_name" "$base_dir" "$lang" "$base_dir_ingles"
            exp=$((exp + 1))
            exp_ingles=$((exp_ingles + 1))
        fi
    done
fi

date