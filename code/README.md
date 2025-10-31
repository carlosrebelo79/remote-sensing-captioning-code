# Data

Each dataset folder has its original .json file and the corresponding images. The translated captions are in the 'dataset\_\<datasetname\>\_translation\_augmentated\_\<split\>'. It's a huggingface datasets object that can be loaded like so (e.g. for NWPU), and where 'caption' is the original caption in English:

```python
import datasets

>>> data = datasets.load_from_disk('dataset_nwpu_translation_augmentated_train')
>>> list(data.features.keys())
['filename', 'imgid', 'sentids', 'caption_Portuguese', 'caption_Spanish', 'caption_French', 'caption_German', 'caption_Dutch', 'caption_Italian', 'caption_Korean', 'caption_Chinese', 'caption_Russian', 'caption']
```

coco_test.json is the file that contains the references for the evaluation for coco eval.
There translated test captions processed for coco eval are in the folder coco_multilingual.

en_to_langs_train.pickle contains a python dictionary that can be used to obtain a translated caption given a caption in EN. There is also another for the test split.

# How to load the Remote Sensing CLIP model

I use a CLIP proposed by me finetuned for the Remote Sensing domain to perform the retrieval. In my own code I used to load the pretraining weights from a file but here I have tried to change the code to use the model from the huggingface hub. You can load it as following using the open_clip library:

```python
import torch
import open_clip

model, preprocess, preprocess_val = open_clip.create_model_and_transforms('hf-hub:joaodaniel/RS-M-CLIP')
tokenizer = open_clip.get_tokenizer('hf-hub:joaodaniel/RS-M-CLIP')
```
# Code

## Data loading


In the folder lmcap are the files regarding the specific experiments for lmcap. In the fromage folder are the data.py and utils.py files (the name comes from a previous project).

In data.py there are two main classes to load the data.

The 'retrieval_eval' class loads the data from the .json file. It iterates returning the image path and its corresponding image tensor. To access the text I check the attribute .text from the class. Check the evaluation function in eval.py for an example. The original idea for this class was to perform retrieval.

The other class is 'HF_Dataset_Translations', which loads the datasets that were translated. In the iterations, it returns the image path, and the image tensor with the caption. An image is associated with 5 captions here, so each image has 5 "rows", for each caption and translated to the different languages.

I usually create the datasets by calling the function 'get_retrieval_dataset' which accepts a variable 'args'. To load data in multilingual form do:
```
args.multilingual = True
args.language = <lang>
```

If I'm aggregating datasets from multiple datasets I typically just do multilingual=True and language = 'caption' to load with the 'HF_Dataset_Translations' class in english and aggregate that.

 The classes load the vision processor to open the images so they need an argument with the name of the visual encoder, args.visual_name and args.is_open_clip_model as well. This processor is loaded with utils.get_feature_extractor_for_model and the features are obtained with utils.get_pixel_values_for_model.

If you want to check my dataset class that implements the approach described in the paper is 'LMCapRetrievalDataset'. I usually call the function 'get_lm_cap_dataset' to create this dataset as well.

## Pipeline

You'll probably want to use your own code base but as a reference, a short description of the pipeline files follows. Keep in mind that this approach was considered in the context of creating retrieval examples from thresholds of similarity.

- The create_datastore.py associates every image in the train database with corresponding texts and ground truths and save this info in a .json:
- The create_few_shot_prompt.py associates every image in the test split with N-examples to a .json.
- generate_reasoning.py would load all this information and generate a reasoning description to a .json.
- eval.py generates a new caption, either in zero-shot, few-shot with top-k similar examples, threshold similarity strategy, CoT;
- the vllm folder has examples on how to do eval.py and generate_reasoning.py with the vllm library for faster generation. The default files have a flag also to use unsloth or not.
- score.py calls the coco eval library to evaluate the results, in particular passing the language so that coco eval knows whoch tokenizer to use (also check Rita coco eval changes: https://github.com/RitaRamo/paella/blob/main/coco-caption/pycocoevalcap/eval.py).
- scores_to_csv.py formats the results into a single .csv file for multilingual results that can be more easily aggregated. 

thanks!1