"""Modified from https://github.com/mlfoundations/open_clip"""

from typing import Optional, Tuple

import sys
import collections
import logging
import os
import numpy as np
import pandas as pd
import torch
import torchvision.datasets as datasets
import datasets as hf_datasets
from torchvision import transforms as T
from PIL import Image, ImageFont
from torch.utils.data import Dataset

from fromage import utils
IMAGE_TOKEN_INDEX = utils.IMAGE_TOKEN_INDEX

from enum import Enum
# import h5py
import random
import json
import pickle
 
# Set paths to dataset here

CONFIG_DATASETS_PATH = '/cfs/home/u035904/remote-sensing-project/code/config_datasets.json'

with open(CONFIG_DATASETS_PATH, 'r') as f:
  DATASET_INFO = json.load(f)

def get_dirs_of_dataset(dataset_name):
  if dataset_name in DATASET_INFO:
    return {'dataset_dir': DATASET_INFO[dataset_name]['dataset_dir'],
            'image_dir': DATASET_INFO[dataset_name]['image_dir']}
  elif dataset_name in VQA_DATASETS_INFO:
    return {'dataset_dir': VQA_DATASETS_INFO[dataset_name]['dataset_dir'],
            'image_dir': VQA_DATASETS_INFO[dataset_name]['image_dir']}
  else:
    raise ValueError(f"Unknown dataset {dataset_name}, should be one of: {list(DATASET_INFO.keys())} or {list(VQA_DATASETS_INFO.keys())}")

def get_image_paths_of_datasets(args):
  # args necessary to create ds
  args.image_size = 224
  args.max_len = 77
  args.retrieval_token_idx = -1
  args.image_features_dir = None
  args.dataset_dir = None
  args.visual_model = 'clip'
  args.precision = 'fp32'
  args.is_open_clip_model = False
  ####
  requested_datasets_names = args.dataset
  ds_img_paths = {}
  for dataset_name in requested_datasets_names:
    args.dataset = [dataset_name]
    ds = get_dataset(args, 'train', tokenizer=None)
    image_paths = []
    for idx in range(len(ds)):
      if ds.isNWPU:
        p = os.path.join(ds.base_image_dir, ds.classes[idx], str(ds.images[idx]))
      else:
        p = os.path.join(ds.base_image_dir, str(ds.images[idx]))
      image_paths.append(p)
    ds_img_paths[dataset_name] = image_paths
  print(f"Total number of paths: {sum([len(l) for l in ds_img_paths.values()])}")
  args.dataset = requested_datasets_names
  return ds_img_paths

def choose_epoch_aug(dataset):
  if isinstance(dataset, HF_Dataset_Translations):
    dataset.choose_epoch_aug()
  elif isinstance(dataset, torch.utils.data.dataset.ConcatDataset):
    for d in dataset.datasets:
      d.choose_epoch_aug()
  else:
    raise ValueError(f'Expected dataset of type HF_Dataset_Translations or torch.utils.data.dataset.ConcatDataset but got {type(dataset)}')
  
def reload_translations(dataset):
  if isinstance(dataset, HF_Dataset_Translations):
    dataset.reload_translations()
  elif isinstance(dataset, torch.utils.data.dataset.ConcatDataset):
    for d in dataset.datasets:
      d.reload_translations()
  else:
    raise ValueError(f'Expected dataset of type HF_Dataset_Translations or torch.utils.data.dataset.ConcatDataset but got {type(dataset)}')

def set_transforms(dataset, transforms):
  if isinstance(dataset, CLIPDataset):
    dataset.set_transforms(transforms)
  elif isinstance(dataset, torch.utils.data.dataset.ConcatDataset):
    for d in dataset.datasets:
      d.set_transforms(transforms)
  else:
    raise ValueError(f'Expected dataset of type CLIPDataset or torch.utils.data.dataset.ConcatDataset but got {type(dataset)}')

def apply_transforms_all(dataset):
  if isinstance(dataset, HF_Dataset_Translations):
    dataset.apply_transforms_all()
  elif isinstance(dataset, torch.utils.data.dataset.ConcatDataset):
    for d in dataset.datasets:
      d.apply_transforms_all()
  else:
    raise ValueError(f'Expected dataset of type HF_Dataset_Translations or torch.utils.data.dataset.ConcatDataset but got {type(dataset)}')

class HF_Dataset_Translations(Dataset):

    def __init__(
            self,
            path = "data/rsicd",
            split = "train",
            image_dir = None,
            tokenizer = None,
            feature_extractor_model = None,
            is_open_clip_model = False,
            dataset_name = None,
            dino_augs_file = None,
            translations_per_image = None,
            epochs_of_aug = 1,
    ):
        self.split = split
        self.path = path
        self.languages = ['', '_Portuguese', '_Spanish', '_French', '_German', '_Dutch', '_Italian', '_Korean', '_Chinese', '_Russian']
        self.translations_per_image = translations_per_image if translations_per_image is not None else len(self.languages)
        self.captions = self.load_dataset_with_translations(path) # it's suppsoed to be train only
        print('len captions', len(self.captions))
        print('Example of caption', self.captions[0])
        self.image_dir = image_dir
        self.isNWPU = False
        if 'NWPU' in self.path:
          self.isNWPU = True
          with open(os.path.join(os.path.dirname(path), 'filename2class.pickle'), 'rb') as handle:
            self.filename2class = pickle.load(handle)
          
        self.tokenizer = tokenizer
        self.is_open_clip_model = is_open_clip_model
        self.feature_extractor_model = feature_extractor_model
        self.feature_extractor = utils.get_feature_extractor_for_model(feature_extractor_model, is_open_clip_model=is_open_clip_model)
        self.dataset_name = dataset_name
        self.dino_augs_file = dino_augs_file
        self.feature_augs = None
        if self.dino_augs_file:
          pass


    def load_dataset_with_translations(self, path):
        data = hf_datasets.load_from_disk(path)
        # flatten structure
        all = []
        for info in data:
          # choose how many translations to load
          if self.translations_per_image == len(self.languages):
            languages = self.languages
            self.need_to_update_translations = False
          # if not all translations, choose randomly #languages wanted
          else:
            languages = random.sample(self.languages, self.translations_per_image)
            self.need_to_update_translations = True # after each epoch get new translations for this pair
          for lang in languages:
            flattened_dict = {}
            flattened_dict['imgid'] = info['imgid']
            flattened_dict['sentid'] = info['sentid'] if 'sentid' in info else info['sentids']
            flattened_dict['filename'] = info['filename']
            flattened_dict['caption'] = info[f'caption{lang}'] if f'scores{lang}' in info else info['caption']
            flattened_dict['scores'] = info[f'scores{lang}'] if f'scores{lang}' in info else 1.0
            flattened_dict['language'] = lang[1:] if lang != '' else 'English'
            
            all.append(flattened_dict)
        return all
    
    def reload_translations(self):
      if self.need_to_update_translations:
        self.captions = self.load_dataset_with_translations(self.path)
    
    def set_transforms(self, transforms):
        self.transforms = transforms

    def apply_transforms_all(self):
      self.transformed_images = {}
      for filename, x in self.images.items():
        if self.split == 'train' and self.transforms is not None:
          x = self.transforms(x)
        else:
          x = utils.get_pixel_values_for_model(self.feature_extractor, x, is_open_clip_model=self.is_open_clip_model)
        self.transformed_images[filename] = x
      self.applied_transforms = True

    def choose_epoch_aug(self):
      self.current_epoch = random.randrange(self.epochs_of_aug)

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        while True:
          info = self.captions[idx]
          caption = info['caption']
          if self.dino_augs_file:
            pass
          
          if self.isNWPU:
            image_path = os.path.join(self.image_dir, self.filename2class[info["filename"]], info["filename"])
          else:
            image_path = os.path.join(self.image_dir, info["filename"])
          try:
            if self.feature_augs:
              pass
            else:
              x = Image.open(image_path).convert("RGB")
              if self.split == 'train' and self.transforms is not None:
                x = self.transforms(x)
              else:
                x = utils.get_pixel_values_for_model(self.feature_extractor, x, is_open_clip_model=self.is_open_clip_model)
            if self.is_open_clip_model:
              inputs = {}
              inputs['input_ids'] = self.tokenizer(caption).squeeze()
            
            else:
              inputs = self.tokenizer(
                  caption,
                  return_tensors="pt",
                  padding='max_length',
                  truncation=True,
                  max_length=self.max_len)
              inputs['input_ids'] = inputs['input_ids'].squeeze()
              inputs['attention_mask'] = inputs['attention_mask'].squeeze()
            
            inputs['pixel_values'] = x

            return image_path, inputs

          except Exception as e:
            print(f'Error reading {image_path} with caption {caption}: {e}')
            # Pick a new example at random.
            idx = np.random.randint(0, len(self)-1)

# --- At the end, gives a structured object retrieved_eval, which is structured for retrieval, dict linking images with text (img2txt and txt2img)
def get_retrieval_dataset(args, split: str = 'test', process_cap = True):
  # Enables special formatting for chat-based models
  use_chat_template = args.use_chat_template if hasattr(args, 'use_chat_template') else False
  if not use_chat_template:
    use_chat_template = True if 'instruct' in args.opt_version.lower() else use_chat_template
  args.use_chat_template = use_chat_template
  print('use_chat_template', use_chat_template, args.use_chat_template)

  # Checks if only one dataset was passed
  assert len(args.dataset) == 1, len(args.dataset)
  dataset_name = args.dataset[0]

  # If in args, it is marked that exists pre computed image features, that are passed on this if function
  dataset_to_features_dir = {d:None for d in args.dataset}
  if args.image_features_dir is not None:
    print('DATA: reading pre computed image features')
    assert len(args.dataset) == len(args.image_features_dir) # one dataset for each path; this also implies if one path needs pre computed weights, all the paths need it as well
    dataset_to_features_dir = dict(zip(args.dataset, args.image_features_dir))

  # Default configs for datasets.
  print('ARGS DATASET', args.dataset)

  jsons = {'RSICD_ORIGINAL': 'dataset_rsicd.json', 
           'UCM_ORIGINAL': 'dataset.json',
           'RSITMD': 'dataset_RSITMD.json',
           'UCM':'dataset_ucm_modified.json',
           'RSICD': 'dataset_rsicd.json',
           'Sydney_ORIGINAL': 'dataset.json'}
  
  
  if dataset_name in jsons or dataset_name in DATASET_INFO:
    
    # Handles if dataset is multilingual or not - only used on NWPU
    multilingual = args.multilingual if hasattr(args, 'multilingual') else False
    if multilingual:
      filename = DATASET_INFO[dataset_name]['hf_dataset_with_translations'] + f'_{split}'      
      hf_datasets_path = os.path.join(DATASET_INFO[dataset_name]['dataset_dir'], filename)
      language = args.language 
      json_path = None
    else:
      # Gets paths for json
      json_fn = jsons[dataset_name]
      hf_datasets_path = None
      language = None
      json_path = os.path.join(DATASET_INFO[dataset_name]['dataset_dir'], json_fn)
   
    image_root = DATASET_INFO[dataset_name]['image_dir']
    print(f'Dataset {dataset_name} features from {dataset_to_features_dir[dataset_name]}')
    image_features_dir = dataset_to_features_dir[dataset_name]
    print('Retrieval data info:', json_path, image_root,image_features_dir)
    return retrieval_eval(args.visual_model, json_path, image_root, image_features_dir, split, 
                          args.is_open_clip_model, hf_datasets_path=hf_datasets_path, language=language, process_cap=process_cap, vl_model=args.vl_model)
  else:
    raise NotImplementedError(dataset_name)
  

def get_possible_languages(args):
  assert len(args.dataset) == 1, len(args.dataset)
  dataset_name = args.dataset[0]
  filename = DATASET_INFO[dataset_name]['hf_dataset_with_translations'] + '_test'
        
  path = os.path.join(DATASET_INFO[dataset_name]['dataset_dir'], filename)
  data = hf_datasets.load_from_disk(path)
  keys = list(data.features.keys())
  langs = [c for c in keys if 'caption' in c]

  out = langs
  print('Languages:',out)
  return out

class retrieval_eval(torch.utils.data.Dataset):

    def __init__(
            self,
            feature_extractor_model: str,
            json_path: str,
            image_root: str,
            image_features_dir: str,
            split: str = "test",
            is_open_clip_model: bool = False,
            hf_datasets_path: str = None,
            language: str = None,
            process_cap=True,
            vl_model: bool = False
     ):
        self.process_cap = process_cap
        self.split = split
        self.is_open_clip_model = is_open_clip_model
        print('self is open clip model', self.is_open_clip_model)
        self.feature_extractor = utils.get_feature_extractor_for_model(feature_extractor_model, is_open_clip_model=self.is_open_clip_model)
        self.language = language
        print('Language:', language)
        self.vl_model = vl_model
        path = json_path if hf_datasets_path is None else hf_datasets_path
        self.isNWPU = False
        if 'NWPU' in path:
          self.isNWPU = True
          with open(os.path.join(os.path.dirname(path), 'filename2class.pickle'), 'rb') as handle:
            self.filename2class = pickle.load(handle)
        print(self.isNWPU)
        self.captions = self.load_captions(json_path, split, hf_datasets_path, self.isNWPU)
        print('len self captions:', len(self.captions))
        self.image_root = image_root

        json_input = True if json_path is not None else False
        self.build_data(json_input=json_input)

        self.image_features_dir = image_features_dir
        self.features = None
        if self.image_features_dir is not None:
          print('Image embeddings pre computed')

    # Faz load das captions do dataset json
    @staticmethod
    def load_captions(path: str, split: str, hf_datasets_path: str, isNWPU=False):
        if hf_datasets_path:
          print('Retrieval: Loading hf dataset from:', hf_datasets_path, split)
          d = hf_datasets.load_from_disk(hf_datasets_path)
          if isNWPU:
            print('it is nwpu ret aa')
            return d.filter(lambda example: example['filename'] != 'airplane_111.jpg')
          return d
        print('Retrieval: Loading json dataset from:', path, split)
        with open(path) as f:
            captions = json.load(f)["images"]
        return [c for c in captions if c["split"] == split]
    
    # Does the mapping between each image and each caption - ensures that each caption and image are linked correctly, it structures for retrieval
    def build_data(self, json_input=True):
      if json_input:
        self.text = []
        self.image = []
        self.txt2img = {}
        self.img2txt = {}
        self.imgid = []

        txt_id = 0
        for img_id, ann in enumerate(self.captions):
            self.image.append(ann['filename'])
            self.imgid.append(ann['imgid'])
            self.img2txt[img_id] = []
            for i, caption in enumerate(ann['sentences']):
                self.text.append(pre_caption(caption["raw"], process_cap=self.process_cap))
                self.img2txt[img_id].append(txt_id)
                self.txt2img[txt_id] = img_id
                txt_id += 1
      
      else:
        self.text = []
        self.image = []
        self.txt2img = {}
        self.img2txt = {}
        self.imgid = []

        txt_id = 0
        img_id = 0
        self.img2txt[img_id] = []
        img_name = self.captions[0]['filename']
        self.image.append(img_name)
        self.imgid.append(self.captions[0]['imgid'])

        for d in self.captions:
          self.text.append(pre_caption(d[self.language], process_cap=self.process_cap))
          if img_name != d['filename']:
            img_name = d['filename']
            img_id += 1
            self.img2txt[img_id] = []
            self.image.append(img_name)
            self.imgid.append(d['imgid'])
          self.img2txt[img_id].append(txt_id)
          self.txt2img[txt_id] = img_id
          txt_id += 1
      
      print('json_input', json_input)

      print('self.txt2img',len(self.txt2img))
      print('self.img2txt',len(self.img2txt))
      print(len(self.image))
      print(len(self.text))
      print('text', self.text[0])
      # print('self.txt2img',self.txt2img)
      # print('self.img2txt',self.img2txt)

     
    def __len__(self) -> int:
        return len(self.image)# len(self.captions)

    def __getitem__(self, idx: int):
        if self.image_features_dir is not None and self.features is None:
          pass

        if self.image_features_dir:
          pass
        else:
          if self.isNWPU:
            path = os.path.join(self.image_root, self.filename2class[self.image[idx]], self.image[idx])
          else: 
            path = os.path.join(self.image_root, self.image[idx]) #captions["filename"]
          x = Image.open(path)
          if "siglip" in self.feature_extractor.__class__.__name__.lower():
              pass  # x já está em PIL, e será processado depois
          elif self.feature_extractor is None:
              pass
          elif self.vl_model is True:
              pass
          else:
              x = utils.get_pixel_values_for_model(self.feature_extractor, x, is_open_clip_model=self.is_open_clip_model)
        return x, idx


def get_lm_cap_dataset(tokenizer, image_paths, image_ids, split_datastore, split_curr_dataset, args):
  # no retrieved_text arg
  assert len(args.dataset) == 1, len(args.dataset)
  dataset_name = args.dataset[0]
  translate_captions_files_datastore= None
  translate_captions_file_curr_ds = None
  if args.language != 'English':
    translate_captions_files_datastore = [os.path.join(DATASET_INFO[n]['dataset_dir'], f'en_to_langs_{split_datastore}.pickle') for n in args.datastore_multiple_datasets]
    print('getting datastore translations from', translate_captions_files_datastore)
    translate_captions_file_curr_ds = os.path.join(DATASET_INFO[dataset_name]['dataset_dir'], f'en_to_langs_{split_curr_dataset}.pickle')

  return LMCapRetrievalDataset(tokenizer, image_paths, image_ids, translate_captions_files_datastore, translate_captions_file_curr_ds, args)

def load_translation_data(args, split):
  # dataset_name = args.dataset[0]
  dir = os.path.dirname(args.support_caps)
  dataset_name = None
  for ds_name in DATASET_INFO:
    if dir == DATASET_INFO[ds_name]['dataset_dir']:
      dataset_name = ds_name
      break
  if dataset_name is None:
    raise ValueError(f'not found {dir}')
  filename = DATASET_INFO[dataset_name]['hf_dataset_with_translations'] + f'_{split}'      
  hf_datasets_path = os.path.join(DATASET_INFO[dataset_name]['dataset_dir'], filename)
  return hf_datasets.load_from_disk(hf_datasets_path)

from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

class LMCapRetrievalDataset(torch.utils.data.Dataset):
    
    RETRIEVAL_PROMPT = '''I am an intelligent image captioning bot describing remote sensing images. Similar images have the following captions: '''
    # CHAT_PROMPT = 'You are an intelligent image captioning bot describing remote sensing images. Similar images have the following captions: '
    CHAT_PROMPT_EN_EXAMPLES = """You are an intelligent image captioning bot tasked with describing aerial images with short and concise captions in the {<language>} language. To generate a short one-sentence caption that accurately describes an input image in {<language>}, you should analyze the information present in a set of English captions associated to other images that are similar to the input, attending to common features in these descriptions and avoiding spurious information resulting from errors in the process of retrieving similar examples.\n"""
    CHAT_PROMPT_TRANSLATE_EXAMPLES = """You are an intelligent image captioning bot tasked with describing aerial images with short and concise captions in the {<language>} language. To generate a short one-sentence caption that accurately describes an input image in {<language>}, you should analyze the information present in a set of {<language>} captions associated to other images that are similar to the input, attending to common features in these descriptions and avoiding spurious information resulting from errors in the process of retrieving similar examples.\n"""

    def __init__(self, tokenizer, image_paths, image_ids, translate_captions_files_datastore, translate_captions_file_curr_ds, args=None):

        self.tokenizer = tokenizer
        self.k=args.k
        self.N=args.N
        self.k_coverage = args.k_coverage        
        self.k_usage = args.k_usage        
        self.min_examples = 2 # hard coded
        self.fixed_topk = args.fixed_topk
        self.in_context=args.in_context
        self.use_CoT = args.use_CoT
        self.generate_reasoning = args.generate_reasoning
        self.max_len = args.max_len
        print('self.in_context', self.in_context, "N,k",args.N, args.k, "self.fixed_topk", self.fixed_topk, "self.use_CoT", self.use_CoT, "self.generate_reasoning", self.generate_reasoning, "max_len", self.max_len)
        self.prefix=""
        self.image_paths = image_paths
        self.image_ids = image_ids
        self.use_classification = args.use_classification
        
        self.prompt = self.RETRIEVAL_PROMPT
        self.request = "A creative short caption I can generate to describe this image is: "

        self.retrieved_info = json.load(open(args.retrieved_info)) # this is the file with few shot prompt info
        self.support_caps = json.load(open(args.support_caps)) # this is the text (and images) for every image
        self.reasoning_info = json.load(open(args.reasoning_info)) if args.reasoning_info is not None else None # file with reasoning information
        self.support_land_coverage = json.load(open(args.support_land_coverage))  # mapping from label name to description
        self.support_land_usage = json.load(open(args.support_land_usage))  # mapping from label name to description
        #self.reranked_few_shot_info = json.load(open(args.reranked_few_shot_info)) if args.pagerank # mapping of few shot information after pagerank
        self.prompt_plan = json.load(open(args.prompt_plan))

        self.support_examples_ids=args.ids.split(",") if args.ids is not None else None
        print("self.support_examples_ids",self.support_examples_ids)

        self.separator = self.tokenizer.eos_token # ' .'
        self.use_chat_template = args.use_chat_template
        
        if args.language != "English" and args.language != 'caption':
          lang = args.language.split('caption_')[1].lower()
        else:
          lang = "English"
    
        self.lang = lang
        # self.translation_dataset = load_translation_data(args, split='train') if args.translate else None
        
        self.translate = args.translate
        self.language = args.language
        # Open the translation pickle files en_to_langs
        if self.lang != 'English':
          self.translate_captions_datastore = {}
          for path in translate_captions_files_datastore:
            with open(path, 'rb') as f:
              self.translate_captions_datastore.update(pickle.load(f))
          print('len(translate_captions_datastore)', len(self.translate_captions_datastore))

          with open(translate_captions_file_curr_ds, 'rb') as f:
            self.translate_captions_curr = pickle.load(f)
            

        LMCAP_PROMPTS = {
          'original': {
            'prompt': self.RETRIEVAL_PROMPT,
            'request': "A creative short caption I can generate to describe this image is: "
          },
          'original_translate': {
            'prompt': self.RETRIEVAL_PROMPT,
            'request': f"A creative short caption that can  describe this image in {lang} is: "
          },
          'chat': {
            'prompt': self.CHAT_PROMPT_EN_EXAMPLES,
            'request': "A creative short caption that can describe this image is: "
          },
          'translate': {
            'prompt': self.CHAT_PROMPT_EN_EXAMPLES,
            'request': f"A creative short caption that can describe this image in {lang} is: "
          },
          'new_translate': {
            'prompt': self.CHAT_PROMPT_EN_EXAMPLES,
            'prompt_translate': self.CHAT_PROMPT_TRANSLATE_EXAMPLES,
            'introduction_in_context': """To illustrate how the captioning task should be performed, consider that an aerial image that is highly similar to the input that you need to process is associated to the following set of different descriptions: """,
            'between_examples': """In another example illustrating how the captioning task should be performed, consider that the aerial image is associated to the following set of descriptions: """,
            'request': f"A short and concise caption that can be used describe this image in {lang} would be: <ground_truth>",
            'current_image_request': '\nFor the input that you need to process, consider that similar images are associated to the following captions:\n',
            'reasoning_request': f"""\nAttend to all the information in the previous captions, plus the examples illustrating how the task should be performed for the {lang} language.\nDescribe what are the features that should definitely be present in the caption that is to be generated, and what are the features that should probably be avoided, as they likely correspond to spurious information. Both types of features can be derived from the similar captions, or from the {lang} captions associated to the task demonstrations, although in this latter case there is likely a weaker relation towards the input image. Be particularly careful when describing object properties such as color or size, or when mentioning objects that are seldom encountered on aerial images, given that this information is more likely to correspond to mistakes derived from incorrect similarity assessments.""",
            'get_reasoning': f"""\nReason over the information in the previous captions, plus the examples illustrating how the task should be performed, gathering clues about the contents of the caption that should be generated for the input image. After reflecting upon the available information, generate a short and concise caption that describes the input image in the {lang} language.""",
            'final_request': f"""\nNotice that you should generate a description specifically in {lang} and not in any other language, from the complete instructions that are being provided to you. The caption that is to be generated should be direct and concise, consisting of a single sentence and featuring only accurate information about the input. Be particularly careful when describing object properties such as color or size, or when mentioning objects that are seldom encountered on aerial images, given that this information is more likely to correspond to mistakes derived from incorrect similarity assessments.\n\nReflecting upon all the previous information, a short and concise caption that can describe the input image in {lang} is:""",
            'land_coverage': """The image also likely contains elements such as {}.""",
            'land_usage': """The image may also contain the following land use categories: {}.""",
            'reasoning_final_request': f"""Reflecting upon all the previous information, a short and concise single-sentence caption that can describe the input image in {lang} is: """
          }
        }
        self.LMCAP_PROMPTS = LMCAP_PROMPTS

        # O que é que faz? Ainda não está implementado, seria para ter a prompt inteira na tgt language
        if args.everything_in_tgt_language:
          # self.translate_prompt(args, lang)
          self.load_prompt(args.language, args.translate)
          
        
        if self.in_context and 'xglm' in args.llm_name:
            template = 'original_translate' if args.translate else 'original'
            self.prompt = LMCAP_PROMPTS[template]['prompt']
            self.request = LMCAP_PROMPTS[template]['request']

            for current_example in self.support_examples_ids:
                ground_truth = self.support_caps[current_example]['gt']
                ground_truth = self.translate_caption(ground_truth, args.language)

                self.prefix += self.prompt
                for i in range(self.k):
                    self.prefix += "{}" + self.separator + " "
                self.prefix += self.request + ground_truth + self.separator + " "
                captions = self.support_caps[current_example]['retrieved'][:self.k]
                self.prefix = self.prefix.format(*captions)

    def __getitem__(self, i):

        path = self.image_paths[i]
        coco_id = self.image_ids[i]

        ####
        args = self.tokenizer.args if hasattr(self.tokenizer, 'args') else None
        if args is None:
            import inspect
            for frame in inspect.stack():
                local_args = frame.frame.f_locals.get('args')
                if local_args is not None:
                    args = local_args
                    break
            if args is None:
                raise RuntimeError("Could not find 'args' in local context for LMCapRetrievalDataset.__getitem__")

        if self.use_chat_template:
            template = 'new_translate'  # 'translate' if args.translate else 'chat'
            self.prompt = self.LMCAP_PROMPTS[template]['prompt'] if not self.translate else self.LMCAP_PROMPTS[template]['prompt_translate']
            self.request = self.LMCAP_PROMPTS[template]['request']

            self.separator = ' .'

            prefix = ''
            prefix += self.prompt + '\n'
            prefix = prefix.replace('{<language>}', self.lang)

            #examples_from = 'top_10' if self.fixed_topk else 'retrieved'
            if self.in_context:
                '''
                if self.support_examples_ids:
                    support_examples_ids = self.support_examples_ids  # if explicitly ids are passed just use these
                else:
                    support_examples_ids = self.retrieved_info[path]['images'][examples_from][:self.N]
                    if len(support_examples_ids) == 0:
                        support_examples_ids = self.retrieved_info[path]['images']['top_10'][:self.min_examples]
                '''

                prefix += self.LMCAP_PROMPTS[template]['introduction_in_context'] + '\n'

                # Iterate directly over prompt_plan[path]["similar_images"]
                for j, entry in enumerate(self.prompt_plan[path]["similar_images"]):
                    if j != 0:
                        prefix += self.LMCAP_PROMPTS[template]['between_examples'] + '\n'
                    # Use ground_truth directly from entry["gold"]
                    ground_truth = entry["gold"]
                    ground_truth = self.translate_caption(ground_truth, self.language, datastore=True)

                    captions = entry["retrieved"]
                    c = []
                    for cap in captions:
                        #cap = self.translate_caption(cap, self.language, datastore=True) if self.translate else cap
                        c.append(cap)
                    captions = c

                    cap_num = min(self.k, len(captions))
                    for idx in range(cap_num):
                        prefix += "{}" + " " + "\n"
                    prefix = prefix.format(*captions)

                    '''
                    if self.use_classification:
                        if self.k_coverage != 0:
                            coverage_labels = self.support_caps[current_example].get('top_coverage_labels', [])[:self.k_coverage]
                            if coverage_labels:
                                coverage_str = ", ".join(coverage_labels[:-1])
                                if len(coverage_labels) > 1:
                                    coverage_str += f", and {coverage_labels[-1]}"
                                else:
                                    coverage_str = coverage_labels[0]
                                prefix += self.LMCAP_PROMPTS[template]['land_coverage'].format(coverage_str) + "\n"
                        if self.k_usage != 0:
                            usage_labels = self.support_caps[current_example].get('top_usage_labels', [])[:self.k_usage]
                            if usage_labels:
                                usage_str = ", ".join(usage_labels[:-1])
                                if len(usage_labels) > 1:
                                    usage_str += f", and {usage_labels[-1]}"
                                else:
                                    usage_str = usage_labels[0]
                                prefix += self.LMCAP_PROMPTS[template]['land_usage'].format(usage_str) + "\n"
                    '''
                    prefix += self.LMCAP_PROMPTS[template]['request'].replace('<ground_truth>', ground_truth) + '\n'
            #     messages.append(prefix)
            # self.messages = messages
        #############


        if self.use_chat_template:
          prefix += self.LMCAP_PROMPTS[template]['current_image_request'] #+ '\n'
          captions=self.prompt_plan[path]['input_retrieved']
          c = []
          for cap in captions:
            # cap = cap + ' .' if cap[-1] != "." else cap
            # if 'The brown square palace with a circular courtyard is surrounded by some other buildings and trees' in cap:
            #   print(cap)
            #   print(captions)
            #   print(path)
            #   import sys; sys.exit(0)
            #cap = self.translate_caption(cap, self.language, datastore=True) if self.translate else cap
            c.append(cap)
          captions = c
          # captions=[self.translate_caption(cap, self.language, self.translate, datastore=False) for cap in captions]
          cap_num = min(self.k, len(captions))
          for i in range(cap_num):
            # prefix+="{}" + self.separator + "\n"
            prefix+="{}" + " " + "\n"
          prefix= prefix.format(*captions)
          '''
          if self.use_classification:
            if self.k_coverage != 0:
              coverage_labels = self.retrieved_info[str(path)]['classification'].get('top_coverage_labels', [])[:self.k_coverage]
              if coverage_labels:
                coverage_str = ", ".join(coverage_labels[:-1])
                if len(coverage_labels) > 1:
                    coverage_str += f", and {coverage_labels[-1]}"
                else:
                    coverage_str = coverage_labels[0]
                prefix += self.LMCAP_PROMPTS[template]['land_coverage'].format(coverage_str) + "\n"
            if self.k_usage != 0:
              usage_labels = self.retrieved_info[str(path)]['classification'].get('top_usage_labels', [])[:self.k_usage]
              if usage_labels:
                usage_str = ", ".join(usage_labels[:-1])
                if len(usage_labels) > 1:
                    usage_str += f", and {usage_labels[-1]}"
                else:
                    usage_str = usage_labels[0]
                prefix += self.LMCAP_PROMPTS[template]['land_usage'].format(usage_str) + "\n"
          '''

          single_prompt = True
          if self.use_CoT:
            if self.generate_reasoning:
              prefix += self.LMCAP_PROMPTS[template]['reasoning_request'] + '\n'
            else:
              reasoning_prefix = self.LMCAP_PROMPTS[template]['get_reasoning'] + '\n'
              prefix += reasoning_prefix

              # 2. Add reasoning_block
              reason = self.reasoning_info[str(path)]['reasoning']
              reasoning_block = reason + "\n"

              
              # 3. Add final_request
              reasoning_final = self.LMCAP_PROMPTS[template]['reasoning_final_request'] 
              #reasoning_block += reasoning_final
              

              messages = [
                  {"role": "user", "content": prefix},
                  {"role": "assistant", "content": reasoning_block}
              ]

              if "google/gemma-3-12b-it" in args.llm_name:
                '''
                messages = [
                  {"role": "user", "content": [{"type": "text", "text": prefix}]},
                  {"role": "assistant", "content": [{"type": "text", "text": reasoning_block}]}
                ]
                '''
                messages = [
                  {"role": "user", "content": [{"type": "text", "text": prefix}]},
                  {"role": "assistant", "content": [{"type": "text", "text": reasoning_block}]},
                  {"role": "user", "content": [{"type": "text", "text": reasoning_final}]}
                ]

              #templated = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, continue_final_message=True)
              templated = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
              return templated, coco_id
          else:
            if self.generate_reasoning:
              raise ValueError('cant have self.generate_reasoning to True and self.CoT to False')
            # generate directly:
            else:
              if self.use_classification:
                if self.k_coverage != 0:
                  coverage_labels = self.prompt_plan[path]['top_land_coverage']
                  if coverage_labels:
                    coverage_str = ", ".join(coverage_labels[:-1])
                    if len(coverage_labels) > 1:
                        coverage_str += f", and {coverage_labels[-1]}"
                    else:
                        coverage_str = coverage_labels[0]
                    prefix += self.LMCAP_PROMPTS[template]['land_coverage'].format(coverage_str) + "\n"
                if self.k_usage != 0:
                  usage_labels = self.prompt_plan[path]['top_land_usage']
                  if usage_labels:
                    usage_str = ", ".join(usage_labels[:-1])
                    if len(usage_labels) > 1:
                        usage_str += f", and {usage_labels[-1]}"
                    else:
                        usage_str = usage_labels[0]
                    prefix += self.LMCAP_PROMPTS[template]['land_usage'].format(usage_str) + "\n"
              req = 'final_request' # 'request' 'final_request
              prefix += self.LMCAP_PROMPTS[template][req].replace('<ground_truth>', '') + '\n'

          if single_prompt:
            messages = [{"role": "user", "content": prefix}]

          if "google/gemma-3-12b-it" in args.llm_name:
            messages = [{"role": "user", "content": [{"type": "text", "text": prefix}]}]

          if "qwen" in args.llm_name.lower():
              templated = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
          else:
              templated = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
          # print('coco_id', coco_id, path)
          # print('templated', templated)
          return templated, coco_id

        prefix = self.prefix + self.prompt
        for i in range(self.k):
          # prefix+="{}" + self.separator + " "
          prefix+="{}" + " "
        prefix += self.request
        captions=self.retrieved_info[str(path)][:self.k]
        prefix= prefix.format(*captions)

        return prefix, coco_id

    def __len__(self):
        return len(self.image_paths)
    
    def translate_caption(self, cap, lang, datastore):
      if lang == 'English' or lang == 'caption':
        return cap

      if datastore:
        if cap not in self.translate_captions_datastore:
          cap = cap.capitalize()
        return self.translate_captions_datastore[cap][lang]
      return self.translate_captions_curr[cap][lang]

    def load_prompt(self, lang, translate):
      self.LMCAP_PROMPTS[template]['prompt'] = None # ?
      self.LMCAP_PROMPTS[template]['request'] = None # ?
      raise NotImplementedError('have to implement load_prompt translate')
    
    def translate_prompt(self, args, lang):
      translation_model = M2M100ForConditionalGeneration.from_pretrained("facebook/m2m100_418M")
      translation_tokenizer = M2M100Tokenizer.from_pretrained("facebook/m2m100_418M")

      if self.use_chat_template:
        template = 'translate' if args.translate else 'chat'
      else:
        template = 'original_translate' if args.translate else 'original'
        
      prompt = self.LMCAP_PROMPTS[template]['prompt']
      request = self.LMCAP_PROMPTS[template]['request']

      target_language = {'portuguese':'pt',
                         'spanish': 'es',
                         'french': 'fr',
                         'german': 'de',
                         'dutch': 'nl',
                         'italian': 'it',
                         'korean': 'ko',
                         'chinese': 'zh',
                         'russian': 'ru'}[lang]

      res = []
      for p in [prompt, request]:
        translation_tokenizer.src_lang = "en"
        encoded_en = translation_tokenizer(p, return_tensors="pt")
        generated_tokens = translation_model.generate(**encoded_en, forced_bos_token_id=translation_tokenizer.get_lang_id(target_language))
        translated_res=translation_tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
        res.append(translated_res)

      if self.use_chat_template:
        template = 'translate' if args.translate else 'chat'
      else:
        template = 'original_translate' if args.translate else 'original'
      self.LMCAP_PROMPTS[template]['prompt'] = res[0]
      self.LMCAP_PROMPTS[template]['request'] = res[1]
      print('translating prompt results:', res)


class ClipMultilingualDataset():

    def __init__(self, image_features, tokenizer, data):
        super().__init__()
        self.tokenizer = tokenizer
        self.captions_text = data
        self.image_features = image_features

    
    def __getitem__(self, i):
        coco_id = self.captions_text[i]["image_id"]
        image_features = self.image_features[i]
        raw_captions = self.captions_text[i]["captions"]
        text_features = self.tokenizer(raw_captions)
        return coco_id, image_features, text_features, raw_captions

    def __len__(self):
        return len(self.captions_text)
    
import re
def pre_caption(caption,max_words=100, process_cap=True):
    # print('pre_caption', process_cap, caption)
    if not process_cap:
      # print('insideee', process_cap, caption)
      # import sys; sys.exit(0)
      return caption
    # import sys; sys.exit(0)

    caption = re.sub(
        r"([.!\"()*#:;~])",
        ' ',
        caption.lower(),
    )
    caption = re.sub(
        r"\s{2,}",
        ' ',
        caption,
    )
    caption = caption.rstrip('\n')
    caption = caption.strip(' ')

    #truncate caption
    caption_words = caption.split(' ')
    if len(caption_words)>max_words:
        caption = ' '.join(caption_words[:max_words])

    return caption

def get_vlm_dataset(processor, image_paths, image_ids, split_datastore, split_curr_dataset, all_train_dataset, test_dataset, args):
  # no retrieved_text arg
  assert len(args.dataset) == 1, len(args.dataset)
  dataset_name = args.dataset[0]
  translate_captions_files_datastore= None
  translate_captions_file_curr_ds = None
  if args.language != 'English':
    translate_captions_files_datastore = [os.path.join(DATASET_INFO[n]['dataset_dir'], f'en_to_langs_{split_datastore}.pickle') for n in args.datastore_multiple_datasets]
    print('getting datastore translations from', translate_captions_files_datastore)
    translate_captions_file_curr_ds = os.path.join(DATASET_INFO[dataset_name]['dataset_dir'], f'en_to_langs_{split_curr_dataset}.pickle')

  return VLMCapDataset(processor, image_paths, image_ids, translate_captions_files_datastore, translate_captions_file_curr_ds, all_train_dataset, test_dataset, args)

class VLMCapDataset(torch.utils.data.Dataset):
  CHAT_PROMPT_EN_EXAMPLES = """You are an intelligent image captioning bot tasked with describing aerial images with short and concise captions in the {<language>} language. To generate a short one-sentence caption that accurately describes an input image in {<language>}, you should analyze the input image, plus the information present in a set of English caption associated to other images that are similar to the input, attending to common features in these descriptions and avoiding spurious information resulting from errors in the process of retrieving similar examples.\n"""
  CHAT_PROMPT_EN_EXAMPLES_SIMPLE = """You are an intelligent image captioning bot tasked with describing aerial images with short and concise captions in the {<language>} language."""

  def __init__(self, processor, image_paths, image_ids, translate_captions_files_datastore, translate_captions_file_curr_ds, all_train_dataset, test_dataset, args=None):

    self.processor = processor
    self.k=args.k
    self.N=args.N
    self.k_coverage = args.k_coverage        
    self.k_usage = args.k_usage        
    self.min_examples = 2 # hard coded
    self.fixed_topk = args.fixed_topk
    self.in_context=args.in_context
    self.use_CoT = args.use_CoT
    self.generate_reasoning = args.generate_reasoning
    self.max_len = args.max_len
    print('self.in_context', self.in_context, "N,k",args.N, args.k, "self.fixed_topk", self.fixed_topk, "self.use_CoT", self.use_CoT, "self.generate_reasoning", self.generate_reasoning, "max_len", self.max_len)
    self.prefix=""
    self.image_paths = image_paths
    self.image_ids = image_ids
    self.use_classification = args.use_classification
    self.llm_name = args.llm_name
    self.retrieved_info = json.load(open(args.retrieved_info)) # this is the file with few shot prompt info
    self.support_caps = json.load(open(args.support_caps)) # this is the text (and images) for every image
    self.reasoning_info = json.load(open(args.reasoning_info)) if args.reasoning_info is not None else None # file with reasoning information
    #self.reranked_few_shot_info = json.load(open(args.reranked_few_shot_info)) if args.pagerank # mapping of few shot information after pagerank
    self.prompt_plan = json.load(open(args.prompt_plan))
    self.simple_prompt = args.simple_prompt

    self.support_examples_ids=args.ids.split(",") if args.ids is not None else None
    print("self.support_examples_ids",self.support_examples_ids)

    self.separator = self.processor.tokenizer.eos_token

    self.use_chat_template = args.use_chat_template
    
    self.dataset_name_to_idx = args.dataset_name_to_idx

    if args.language != "English" and args.language != 'caption':
      lang = args.language.split('caption_')[1].lower()
    else:
      lang = "English"

    self.lang = lang
    # self.translation_dataset = load_translation_data(args, split='train') if args.translate else None
    
    self.translate = args.translate
    self.language = args.language
    # Open the translation pickle files en_to_langs
    if self.lang != 'English':
      self.translate_captions_datastore = {}
      for path in translate_captions_files_datastore:
        with open(path, 'rb') as f:
          self.translate_captions_datastore.update(pickle.load(f))
      print('len(translate_captions_datastore)', len(self.translate_captions_datastore))

      with open(translate_captions_file_curr_ds, 'rb') as f:
        self.translate_captions_curr = pickle.load(f)
    
    self.all_train_dataset = all_train_dataset
    self.test_dataset = test_dataset

    LMCAP_PROMPTS = {
      'new_translate_VL': {
        'prompt': self.CHAT_PROMPT_EN_EXAMPLES,
        'introduction_in_context': """To illustrate how the captioning task should be performed, consider that an aerial image that is highly similar to the input that you need to process is associated to the following set of different descriptions: """,
        'between_examples': """In another example illustrating how the captioning task should be performed, consider that the aerial image is associated to the following set of descriptions: """,
        'request': f"A short and concise caption that can be used describe this image in {lang} would be: <ground_truth>",
        'current_image_request': '\nFor the input that you need to process, consider that similar images are associated to the following captions:\n',
        'reasoning_request': f"""\nAttend to the input image and to all the information in the previous captions, plus the examples illustrating how the task should be performed for the {lang} language.\nDescribe what are the features that should definitely be present in the caption that is to be generated, and what are the features that should probably be avoided, as they likely correspond to spurious information. Both types of features can be derived from the input image, the similar captions, or from the {lang} captions associated to the task demonstrations, although in this latter case there is likely a weaker relation towards the input image.\nBriefly explain your reasoning and focus only on the most important topics.""",
        'get_reasoning': """\nA careful analysis of the information in input image and in the previous captions, plus the examples illustrating how the task should be performed, has lead to some clues about the contents of the caption that should be generated for the input image: <reason>""",
        'final_request': f"""\nNotice that you should generate a description specifically in {lang} and not in any other language, from the complete instructions that are being provided to you. The caption that is to be generated should be direct and concise, consisting of a single sentence and featuring only accurate information about the input. Be particularly careful when describing object properties such as color or size, or when mentioning objects that are seldom encountered on aerial images, given that this information is more likely to correspond to mistakes derived from incorrect similarity assessments.\n\nReflecting upon all the previous information, a short and concise caption that can describe the input image in {lang} is:"""
      },
      'simple_VL':{
        'prompt': self.CHAT_PROMPT_EN_EXAMPLES_SIMPLE,
        'final_request': f"""\nNotice that you should generate a description specifically in {lang} and not in any other language. The caption that is to be generated should be direct and concise, consisting of a single sentence and featuring only accurate information about the input. \n\nReflecting upon all the previous information, a short and concise caption that can describe the input image in {lang} is:"""
      }
    }
    self.LMCAP_PROMPTS = LMCAP_PROMPTS
  
  def __getitem__(self, idx_tgt_image):
    #print("idx: ", idx_tgt_image)
    target_path = self.image_paths[idx_tgt_image]
    #print('target path image', target_path)
    coco_id = self.image_ids[idx_tgt_image]
    
    # Case without any retrieved information
    if self.simple_prompt:
      template = 'simple_VL'
      self.prompt = self.LMCAP_PROMPTS[template]['prompt']
      prefix = ''
      prefix += self.prompt
      prefix = prefix.replace('{<language>}', self.lang)

      if 'google/gemma-3-12b-it' in self.llm_name:
        prefix += '\n<start_of_image>\n'
      else:
        prefix += '\n<image>\n'

      support_images = []

      # Load image via test_dataset and reconstruct the actual absolute path it used
      img, idx_test = self.test_dataset[idx_tgt_image]
      support_images.append(img)

      prefix += self.LMCAP_PROMPTS[template]['final_request'] + '\n'

      messages = [{"role": "user", "content": []}]

      if 'google/gemma-3-12b-it' in self.llm_name:
        parts = prefix.split("<start_of_image>")
      else:
        parts = prefix.split("<image>")

      num_images_expected = len(parts) - 1  # haverá uma imagem entre cada dois blocos de texto

      for i, part in enumerate(parts):
          if part:
              messages[0]["content"].append({"type": "text", "text": part})
          if i < num_images_expected:
              messages[0]["content"].append({"type": "image"})
      #print(messages[0])
      #print(self.processor.tokenizer.chat_template)
      templated_prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

      return {"images": support_images, "prompt": templated_prompt, "coco_id": coco_id}


    # Case with retrieved information
    if self.use_chat_template:
      template = 'new_translate_VL'  # 'translate' if args.translate else 'chat'
      self.prompt = self.LMCAP_PROMPTS[template]['prompt']
      self.request = self.LMCAP_PROMPTS[template]['request']

      self.separator = ' .'

      prefix = ''
      prefix += self.prompt + '\n'
      prefix = prefix.replace('{<language>}', self.lang)

      support_images = []

      #examples_from = 'top_10' if self.fixed_topk else 'retrieved'
      if self.in_context:

        prefix += self.LMCAP_PROMPTS[template]['introduction_in_context']
        #prefix += self.LMCAP_PROMPTS[template]['introduction_in_context']

        # Iterate directly over prompt_plan[path]["similar_images"]
        for j, entry in enumerate(self.prompt_plan[target_path]["similar_images"]):
          if j != 0:
            prefix += self.LMCAP_PROMPTS[template]['between_examples']
            #prefix += self.LMCAP_PROMPTS[template]['between_examples']
          
          '''
          full_image_name = entry["id"]  # Ex: RSICD_ORIGINAL_airplane_035.jpg ou NWPU_runway_014.jpg
          parts = full_image_name.split("_")
          found = False

          # Tenta encontrar o dataset_name mais longo possível presente no dict
          for i in range(len(parts), 0, -1):
            candidate = "_".join(parts[:i])
            if candidate in self.dataset_name_to_idx:
              dataset_name = candidate
              filename = "_".join(parts[i:])
              found = True
              break
          if not found:
            raise ValueError(f"Could not determine dataset for image name: {full_image_name}")
          
          dataset_idx = self.dataset_name_to_idx[dataset_name]
          retrieval_dataset = self.all_train_dataset.datasets[dataset_idx]

          try:
            local_idx = retrieval_dataset.image.index(filename)
          except ValueError:
            raise ValueError(f"Filename '{filename}' not found in dataset '{dataset_name}'")
          
          absolute_idx = sum(len(d) for d in self.all_train_dataset.datasets[:dataset_idx]) + local_idx
          img, _ = self.all_train_dataset[absolute_idx]

          support_images.append(img)
          '''

          # Use ground_truth directly from entry["gold"]
          ground_truth = entry["gold"]
          ground_truth = self.translate_caption(ground_truth, self.language, datastore=True)

          captions = entry["retrieved"]
          c = []
          for cap in captions:
            c.append(cap)
          captions = c

          cap_num = min(self.k, len(captions))
          for idx in range(cap_num):
            prefix += "{}" + " " + "\n"
          prefix = prefix.format(*captions)

          prefix += self.LMCAP_PROMPTS[template]['request'].replace('<ground_truth>', ground_truth) + '\n'
      
      if 'google/gemma-3-12b-it' in self.llm_name:
        prefix += self.LMCAP_PROMPTS[template]['current_image_request'] +'\n<start_of_image>\n'
      else:
        prefix += self.LMCAP_PROMPTS[template]['current_image_request'] +'\n<image>\n'
      #prefix += self.LMCAP_PROMPTS[template]['current_image_request']
      captions=self.prompt_plan[target_path]['input_retrieved']
      c = []
      for cap in captions:
        c.append(cap)
      captions = c
      cap_num = min(self.k, len(captions))
      for i in range(cap_num):
        prefix+="{}" + " " + "\n"
      prefix= prefix.format(*captions)

      # Load image via test_dataset and reconstruct the actual absolute path it used
      img, idx_test = self.test_dataset[idx_tgt_image]
      support_images.append(img)

      single_prompt = True
      if self.use_CoT:
        if self.generate_reasoning:
          prefix += self.LMCAP_PROMPTS[template]['reasoning_request'] + '\n'
        else:
          # 1. Add land_coverage and land_usage to prefix (via f_req)
          f_req = ''
          reasoning_prefix = self.LMCAP_PROMPTS[template]['get_reasoning'].split('<reason>')[0] + '\n'
          prefix += reasoning_prefix
          prefix += f_req
          # 2. Add reasoning_block
          reason = self.reasoning_info[str(target_path)]['reasoning']
          reasoning_block = reason + "\n"
          prefix += reasoning_block
          # 3. Add final_request
          prefix += self.LMCAP_PROMPTS[template]['final_request'].replace('<ground_truth>', '') + '\n'
          messages = [{"role": "user", "content": prefix}]
      else:
        if self.generate_reasoning:
          raise ValueError('cant have self.generate_reasoning to True and self.CoT to False')
        # generate directly:
        else:
          req = 'final_request' # 'request' 'final_request
          prefix += self.LMCAP_PROMPTS[template][req].replace('<ground_truth>', '') + '\n'

      
      messages = [{"role": "user", "content": []}]
      if 'google/gemma-3-12b-it' in self.llm_name:
        parts = prefix.split("<start_of_image>")
      else:
        parts = prefix.split("<image>")

      num_images_expected = len(parts) - 1  # haverá uma imagem entre cada dois blocos de texto

      for i, part in enumerate(parts):
          if part:
              messages[0]["content"].append({"type": "text", "text": part})
          if i < num_images_expected:
              messages[0]["content"].append({"type": "image"})
      #print(messages[0])
      #print(self.processor.tokenizer.chat_template)
      templated_prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
      #messages.append({"role": "assistant", "content": [{"type": "text", "text": ""}]})
      #templated_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=False)
      #print(templated_prompt) 
    return {"images": support_images, "prompt": templated_prompt, "coco_id": coco_id}

  def translate_caption(self, cap, lang, datastore):
    if lang == 'English' or lang == 'caption':
      return cap

    if datastore:
      if cap not in self.translate_captions_datastore:
        cap = cap.capitalize()
      return self.translate_captions_datastore[cap][lang]
    return self.translate_captions_curr[cap][lang]
  
  def __len__(self):
    return len(self.image_paths)