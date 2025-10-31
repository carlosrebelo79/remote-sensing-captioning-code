# code to conveniently convert to csv all the code

import os
import pandas as pd

def convert_dict_to_df_multicolumn(d):
    data = []
    for outer_key, inner_dict in d.items():
        row = {'Dataset': outer_key}
        for lang, metrics in inner_dict.items():
            for metric, value in metrics.items():
                row[(lang, metric)] = value
        data.append(row)

    # Create the DataFrame
    df = pd.DataFrame(data)

    # Set the 'Index' column as the index
    df.set_index('Dataset', inplace=True)

    # Create multi-level columns
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df

LANGUAGES = (
            "caption_Portuguese",
            "caption_Spanish",
            "caption_French",
            "caption_German",
            "caption_Dutch",
            "caption_Italian",
            "caption_Korean",
            "caption_Chinese",
            "caption_Russian"
            )

DATASETS = (
            "RSICD_ORIGINAL",
            "UCM_ORIGINAL",
            "Sydney_ORIGINAL",
            "NWPU",
            )

METRICS = (
    "Bleu_1",
    "Bleu_4",
    "CIDEr"
)

DS_PLACE_HOLDER='DATASETNAME'

EXP = 256
LOG_DIR = "runs_rslmcap/multilang/cot" #  "runs_rslmcap/multilang" "runs_tower/runs_tower_all" # 'runs_tower/runs_tower_all'
in_context = True
K=5
SEQUENTIAL = True
EXP_LIST=(289, 290, 291, 292)
EN = False
VERSION = "" # "_v3"

COCO_RESULTS_FILENAME_STRUCTURE = f'coco.beam_3.top_3.rerank_{DS_PLACE_HOLDER}_{K}_in_context{in_context}_test{VERSION}'
if EN:
    LANGUAGES=('en',)

print('len languages', len(LANGUAGES), LANGUAGES)
exp = EXP
data = {}

keys = []
VAL_ERROR = '9999'

counter = 0
if not SEQUENTIAL:
    exp = EXP_LIST[counter]

for dataset_name in DATASETS:
    data[dataset_name] = {}
    fn = COCO_RESULTS_FILENAME_STRUCTURE.replace(DS_PLACE_HOLDER, dataset_name)
    
    for language in LANGUAGES:
        base_dir = f"/user/home/j.silva/{LOG_DIR}/fromage_exp_{exp}/outputs/"
        print('base_dir', base_dir)
        file_path = os.path.join(base_dir, fn)

        try:
            with open(file_path, 'r') as file:
                lines = file.readlines()


            # Parse the contents into a dictionary
            data_dict = {}
            for line in lines:
                key, value = line.strip().split(': ')
                data_dict[key] = round(float(value), 3)
        except Exception as e:
            print(f"error on {language}, {dataset_name}")
            print(e)
            data_dict = {k:VAL_ERROR for k in keys}
            print('data_dict', data_dict)

        r = {k:v for k,v in data_dict.items() if k in METRICS}

        if len(language.split('_')) == 1:
            lang = language
        else:
            lang = language.split('_')[1]
        data[dataset_name][lang] = r
        if SEQUENTIAL:
            exp += 1
        else:
            counter+=1
            if counter == len(EXP_LIST):
                break
            exp = EXP_LIST[counter]

df = convert_dict_to_df_multicolumn(data)
# d = {'R': {'pt':{'B':1, 'C':2}, 'es': {'B':3, 'C':4}},
#      'U': {'pt':{'B':5, 'C':6}, 'es': {'B':7, 'C':8}}
#     }
print(df)

if not SEQUENTIAL:
    EXP = EXP_LIST[0]
i = 0
output_path = os.path.join(f"/user/home/j.silva/{LOG_DIR}/fromage_exp_{EXP}/outputs/", "all_results.csv")
while os.path.isfile(output_path):
    i += 1
    output_path = os.path.join(f"/user/home/j.silva/{LOG_DIR}/fromage_exp_{EXP}/outputs/", f"all_results_{i}.csv")
print('output_path', output_path)
df.to_csv(output_path)