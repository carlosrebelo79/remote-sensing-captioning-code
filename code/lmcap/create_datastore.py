"""Training example.

Modified from https://github.com/pytorch/examples/blob/main/imagenet/main.py.
"""

"""
create_datastore.py

This script is responsible for creating a retrieval-based datastore for remote sensing image captioning.
It extracts image and text embeddings using CLIP, computes similarity scores, and retrieves the most relevant
captions for each image. The retrieved captions are stored in a structured format for downstream tasks.

### **Pipeline Overview:**
**Argument Parsing:** Handles user-specified configurations (model, dataset, hyperparameters).
**Logging & Experiment Tracking:** Creates a unique directory to store logs, git info, and experiment parameters.
**GPU & Distributed Training Setup:** Configures CUDA and multi-GPU support for efficient processing.
**Model Loading:** Loads CLIP (either from OpenCLIP or Hugging Face) in inference mode.
**Dataset Loading:** Loads the dataset(s) and prepares them for retrieval, optionally combining multiple datasets.
**Embedding Computation:**
   - Extracts **image embeddings** from the dataset using CLIP.
   - Extracts **text embeddings** for all available captions.
**Similarity Score Computation:**
   - Computes similarity scores between **image and text embeddings**.
   - Uses **dot-product similarity** to retrieve top-K most relevant captions.
**Threshold Filtering & Retrieval:**
   - Applies a **similarity threshold** to filter out low-confidence matches.
   - Stores the **top-K retrieved captions** and their similarity scores.
**Saving the Datastore:**
   - Saves retrieved captions and metadata as a structured JSON file.
   - Also saves experiment parameters for reproducibility.

### **Key Considerations:**
- The script can process multiple datasets simultaneously for retrieval.
- It supports **distributed training** and multi-GPU execution.
- The retrieved captions can be used for **few-shot learning** or retrieval-augmented generation.
- It enables **efficient storage and retrieval** of relevant captions for remote sensing images.

This script is a critical preprocessing step for retrieval-based image captioning, ensuring that image-text mappings
are efficiently structured for downstream model training and evaluation.
"""
import argparse # Command Line Arg
import json # Reads and writes json
import os # Interacts with file system
import sys # System Level Functions
import time # Execution Time
import warnings # Warning Messages

import numpy as np
from PIL import Image # Image Processing
import torch
import torch.nn as nn
import torch.nn.parallel 
import torch.backends.cudnn as cudnn # Interacts with GPU library of NVIDIA
import torch.distributed as dist # Multi GPU Training
import torch.optim # Optimization
from torch.optim.lr_scheduler import StepLR
from warmup_scheduler import GradualWarmupScheduler
import torch.multiprocessing as mp # parallelism
import torch.utils.data # Data loading
import torch.utils.data.distributed
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.tensorboard import SummaryWriter
import torchvision

 # Handles loading dataset
#from fromage import losses as losses_utils
#from fromage import models
from fromage import utils # Helper functions
#from fromage import evaluate
from fromage import data as fromage_data

from transformers import AutoTokenizer
from transformers import CLIPModel
from transformers import CLIPTokenizer # Tokenizer specific for CLIP
import open_clip # alternative to transformers, works better for multilingual, load a different

from collections import defaultdict

import wandb

import pickle
from tqdm import tqdm
import pandas as pd # Handles data tables

# from dino.dino_utils import filter_CLIP_keys_from_DINOWrapper

# Disable HuggingFace tokenizer parallelism. - ensure that tokenization is not happening in parallel
os.environ["TOKENIZERS_PARALLELISM"] = "false" 

# Available LLM models.
llm_models = ['facebook/opt-125m', 'facebook/opt-350m', 'facebook/opt-1.3b',
              'facebook/opt-2.7b', 'facebook/opt-6.7b', 'facebook/opt-13b', 'facebook/opt-30b',
              'facebook/opt-66b', 'llama-7b', 'togethercomputer/RedPajama-INCITE-7B-Base', 
              'togethercomputer/RedPajama-INCITE-7B-Chat', 'llamav2-7b', 'mistralai/Mistral-7B-v0.1']
datasets = ['cc3m']
best_score = 0  # Variable to keep track of best model so far.

# Checkpoints of LLM models with probably some fine tuning already done, with a dict connecting model and dir
llama_ckpt = {'llama-7b': '/public_novasearchdl/jcoelho/LLaMA/LLaMA/HF',
              'llamav2-7b': '/public_novasearchdl/j.silva/llama2/7B-HF'} # public_novasearchdl

def parse_args(args):
  parser = argparse.ArgumentParser(description='FROMAGe training')
  parser.add_argument('--opt-version', default='facebook/opt-6.7b',
            choices=llm_models,
            help='OPT versions: ' +
              ' | '.join(llm_models) +
              ' (default: "facebook/opt-6.7b")')
  parser.add_argument('--visual-model', default='openai/clip-vit-large-patch14', type=str,
                      help="Visual encoder to use.")
  parser.add_argument('--load_only_clip', action='store_true', default=False, help="flag to evalaute only CLIP.")
  parser.add_argument('--class_names', action='store_true', default=False, help="use to evaluate class names instead of captions")

  parser.add_argument('-d', '--dataset', metavar='DATASET',  help='Delimited list of datasets:' +
                      ' | '.join(datasets), default='cc3m',
                      type=lambda s: [x for x in s.split(',')])

  parser.add_argument('--val-dataset', metavar='DATASET', default='cc3m',
            type=lambda s: [x for x in s.split(',')],
            help='Validation dataset: ' +
              ' | '.join(datasets) +
              ' (default: cc3m)')
  parser.add_argument('--dataset_dir', default='datasets', type=str,
            help='Dataset directory containing .tsv files.')
  parser.add_argument('--image-dir', default='./data/', type=str,
            help='Dataset directory containing image folders.')
  parser.add_argument('--log-base-dir', default='./runs/', type=str,
            help='Base directory to write logs and ckpts to.')
  parser.add_argument('--exp_name', default='frozen', type=str,
            help='Name of experiment, used for saving checkpoints.')
  parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
            help='number of data loading workers (default: 4)')
  parser.add_argument('--epochs', default=10, type=int, metavar='N',
            help='number of total epochs to run')
  parser.add_argument('--steps-per-epoch', default=2000, type=int, metavar='N',
            help='number of training steps per epoch') # Perceber se está a ser feito treino e onde
  parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
            help='manual epoch number (useful on restarts)')
  parser.add_argument('--val-steps-per-epoch', default=-1, type=int, metavar='N',
            help='number of validation steps per epoch.')
  parser.add_argument('-b', '--batch-size', default=180, type=int,
            metavar='N',
            help='mini-batch size (default: 180), this is the total '
               'batch size of all GPUs on the current node when '
               'using Data Parallel or Distributed Data Parallel')
  parser.add_argument('--val-batch-size', default=None, type=int)
  parser.add_argument('--lr', '--learning-rate', default=0.0003, type=float,
            metavar='LR', help='initial learning rate', dest='lr')
  parser.add_argument('--lr-warmup-steps', default=100, type=int,
            metavar='N', help='Number of steps to warm up lr.')
  parser.add_argument('--lr-schedule-step-size', default=10, type=int,
            metavar='N', help='Number of steps before decaying lr.')
  parser.add_argument('--lr-schedule-gamma', default=0.1, type=float,
            metavar='N', help='Decay parameter for learning rate scheduler.')
  parser.add_argument('--grad-accumulation-steps', default=1, type=int, metavar='N',
                      help='number of gradient accumulation steps')
  parser.add_argument('--grad-clip', default=1.0, type=float, help='gradient clipping amount')

  parser.add_argument('--precision', default='fp32', type=str, choices=['fp32', 'fp16', 'bf16'], help="Precision to train in.")
  parser.add_argument('--cap-loss-scale', type=float, default=1.0, help="Scale on captioning loss.")
  parser.add_argument('--ret-loss-scale', type=float, default=1.0, help="Scale on retrieval loss.")

  parser.add_argument('--concat-captions-prob', type=float, default=0.5, help="Probability of concatenating two examples sequentially for captioning.")
  parser.add_argument('--concat-for-ret', action='store_true', default=False, help="Whether to concatenate examples for retrieval mode.")
  parser.add_argument('--input-prompt', default=None, type=str, help="Input prompt for the language model, if any.")

  parser.add_argument('--image-size', default=224, type=int, metavar='N', help='Size of images.')
  parser.add_argument('--use_image_embed_norm', action='store_true', default=False, help="Whether to use norm on the image embeddings to make them equal to language.")
  parser.add_argument('--image_embed_dropout_prob', type=float, default=0.0, help="Dropout probability on the image embeddings.")
  parser.add_argument('--use_text_embed_layernorm', action='store_true', default=False, help="Whether to use layer norm on the text embeddings for retrieval.")
  parser.add_argument('--text_embed_dropout_prob', type=float, default=0.0, help="Dropout probability on the text embeddings.")
  parser.add_argument('--shared-emb-dim', default=256, type=int, metavar='N', help='Embedding dimension for retrieval.')
  parser.add_argument('--text-emb-layers', help='Layer to use for text embeddings. OPT-2.7b has 33 layers.', default='-1',
                      type=lambda s: [int(x) for x in s.split(',')])

  parser.add_argument('--max-len', default=24, type=int,
            metavar='N', help='Maximum length to truncate captions / generations to.')
  parser.add_argument('--n-visual-tokens', default=1, type=int,
            metavar='N', help='Number of visual tokens to use for the Frozen model.')

  parser.add_argument('--beta1', default=0.9, type=float, metavar='M', help='beta1 for Adam')
  parser.add_argument('--beta2', default=0.95, type=float, metavar='M', help='beta2 for Adam')
  parser.add_argument('--wd', '--weight-decay', default=0.0, type=float,
            metavar='W', help='weight decay (default: 0.0)', dest='weight_decay')
  parser.add_argument('-p', '--print-freq', default=10, type=int,
            metavar='N', help='print frequency (default: 10)')
  parser.add_argument('--resume', default='', type=str, metavar='PATH',
            help='path to latest checkpoint (default: none)')
  parser.add_argument('-e', '--evaluate', dest='evaluate', action='store_true',
            help='evaluate model on validation set')
  parser.add_argument('--evaluate_split', default='val', type=str, help='split to evaluate on.')
  parser.add_argument('--world-size', default=-1, type=int,
            help='number of nodes for distributed training')
  parser.add_argument('--rank', default=-1, type=int,
            help='node rank for distributed training')
  parser.add_argument('--dist-url', default='tcp://127.0.0.1:1337', type=str,
            help='url used to set up distributed training')
  parser.add_argument('--dist-backend', default='nccl', type=str,
            help='distributed backend')
  parser.add_argument('--seed', default=None, type=int,
            help='seed for initializing training. ')
  parser.add_argument('--gpu', default=None, type=int,
            help='GPU id to use.')
  parser.add_argument('--multiprocessing-distributed', action='store_true',
            help='Use multi-processing distributed training to launch '
               'N processes per node, which has N GPUs. This is the '
               'fastest way to use PyTorch for either single node or '
               'multi node data parallel training')
  parser.add_argument('--load_cc3m_weights', action='store_true', default=False, help="flag to load linear mapping and [RET] embeddings.")
  parser.add_argument('--cc3m_weights_dir', default='./fromage_model/pretrained_ckpt.pth.tar', type=str, help="path to linear mapping and [RET] embeddings.")
  parser.add_argument('--global_pool', action='store_true', default=False, help="for rs-vit, do global mean pooling or [CLS] pooling.")
  
  parser.add_argument('--load_vm_weights', action='store_true', default=False, help="flag to load CLIP vision weights.")
  parser.add_argument('--vm_weights_dir', default=None, type=str, help='VM weights directory to be loaded.')
  parser.add_argument('--start_exp_number', default=1, type=int, help='')
  
  parser.add_argument('--retrieval_method', default=None, type=str, choices=['image2text', 'text2image', 'zero_shot_classification'], help='Type of retrieval method')
  parser.add_argument('--consider_relevants', action='store_true', default=False, help="Consider relevant captions of diff images that have the same text.")
  parser.add_argument('--metrics_IR', action='store_true', default=False, help="Use filtered data and also recall@k from Information Retrieval")
  
  parser.add_argument('--save_embeddings', action='store_true', default=False, help="Save embeddings or not.")
  parser.add_argument('--image_features_dir', default=None, help='Paths to pre computed image embeddings', type=lambda s: [x for x in s.split(',')])
  
  parser.add_argument('--k', default=4, type=int, metavar='N', help='Size of captions in few shot examples.')
  # parser.add_argument('--not_repeated', action='store_true', default=False, help="When retrieving captions, force no repetitions if True.")
  parser.add_argument('--datastore_multiple_datasets',  help='Delimited list of datasets:', default=None,
                      type=lambda s: [x for x in s.split(',')])
  parser.add_argument('--threshold', default=0, type=int, metavar='N', help='keep examples with similarity scores over this percentile threshold.')
  parser.add_argument('--img_threshold', default=0, type=int, metavar='N', help='calc image threshold for this percentile value.')
  parser.add_argument('--save_dir', default=None, type=str, help='where to store things.')
  parser.add_argument('--scores_path', default=None, type=str, help='load a previous scores path.')
  parser.add_argument('--k_coverage', default=3, type=int, metavar='N',
                        help='Number of top land coverage labels to retrieve.')
  parser.add_argument('--k_usage', default=3, type=int, metavar='N',
                        help='Number of top land usage labels to retrieve.')
  parser.add_argument('--land_coverage_json', type=str, required=True,
                      help='Path to the JSON file containing land coverage labels and descriptions.')
  parser.add_argument('--land_usage_json', type=str, required=True,
                      help='Path to the JSON file containing land usage labels and descriptions.')
  parser.add_argument('--vl_model', default=False, action='store_true', help="If true, we are using VL Models.")
  return parser.parse_args(args)


def main(args):
  # Saving Arguments 
  args = parse_args(args)
  print('args', args)

  # Creating a directory for the experience, if it exists, adds a number at the end
  i = args.start_exp_number
  args.log_dir = os.path.join(args.log_base_dir, args.exp_name)
  while os.path.exists(args.log_dir):
    args.log_dir = os.path.join(args.log_base_dir, f'{args.exp_name}_{i}')
    i += 1
  os.makedirs(args.log_dir)
  # wandb.tensorboard.patch(root_logdir=args.log_dir)
  # run = wandb.init(project="fromage", name=args.run_name, config=args)

  # Saves arguments into args.json
  with open(os.path.join(args.log_dir, f'args.json'), 'w') as wf:
    json.dump(vars(args), wf, indent=4)

  # Saves git info - information on what version of code was used
  with open(os.path.join(args.log_dir, f'git_info.txt'), 'w') as wf:
    utils.dump_git_status(out_file=wf)

  print(f'Logging to {args.log_dir}.')

  # If user sets seed, it is considered here to guarantee reproducibility
  if args.seed is not None:
    torch.manual_seed(args.seed)
    cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    warnings.warn('You have chosen to seed training. '
            'This will turn on the CUDNN deterministic setting, '
            'which can slow down your training considerably! '
            'You may see unexpected behavior when restarting '
            'from checkpoints.')

  # Choosing the gpu in args is handled here
  if args.gpu is not None:
    warnings.warn('You have chosen a specific GPU. This will completely '
            'disable data parallelism.')


  if args.dist_url == "env://" and args.world_size == -1:
    args.world_size = int(os.environ["WORLD_SIZE"])

  args.distributed = args.world_size > 1 or args.multiprocessing_distributed
  print('is distributed', args.distributed)

  ngpus_per_node = torch.cuda.device_count()
  if args.multiprocessing_distributed:
    # Since we have ngpus_per_node processes per node, the total world_size
    # needs to be adjusted accordingly
    args.world_size = ngpus_per_node * args.world_size
    # Use torch.multiprocessing.spawn to launch distributed processes: the
    # main_worker process function
    mp.spawn(main_worker, nprocs=ngpus_per_node, args=(ngpus_per_node, args))
  else:
    # Simply call main_worker function
    main_worker(args.gpu, ngpus_per_node, args)


def main_worker(gpu, ngpus_per_node, args):
  """Setup code."""
  global best_score
  args.gpu = gpu

  if args.gpu is not None:
    print("Use GPU: {} for training".format(args.gpu))

  # Handles distributed training across GPUs (if applicable)
  if args.distributed:
    if args.dist_url == "env://" and args.rank == -1:
      args.rank = int(os.environ["RANK"])
    if args.multiprocessing_distributed:
      # For multiprocessing distributed training, rank needs to be the
      # global rank among all the processes
      args.rank = args.rank * ngpus_per_node + gpu
    dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                world_size=args.world_size, rank=args.rank)

  # Create model
  # It only allows to CLIP inference, not training. 
  if not args.load_only_clip:
    raise ValueError("load only clip",args.load_only_clip)

  else:
    print('Loading CLIP model only:', args.visual_model, args.load_vm_weights, args.vm_weights_dir)
    args.is_open_clip_model = utils.check_if_open_clip_model(args.visual_model) # bool
    print('Is open clip model:', args.is_open_clip_model)
    print(f"🚫 FlashAttention disabled: {os.environ.get('TRANSFORMERS_NO_FLASH_ATTN')}")
    model, tokenizer = utils.load_clip(args.visual_model)


  if args.precision == 'fp16':
    model = model.float()
  elif args.precision == 'bf16':
    model = model.bfloat16()


  # Print parameters and count of model.
  '''param_counts_text = utils.get_params_count_str(model)
  with open(os.path.join(args.log_dir, 'param_count.txt'), 'w') as f:
    f.write(param_counts_text)

  # Log trainable parameters to Tensorboard.
  _, total_trainable_params, total_nontrainable_params = utils.get_params_count(model)
  writer = SummaryWriter(args.log_dir)
  writer.add_scalar('params/total', total_trainable_params + total_nontrainable_params, 0)
  writer.add_scalar('params/total_trainable', total_trainable_params, 0)
  writer.add_scalar('params/total_non_trainable', total_nontrainable_params, 0)
  writer.close()'''

  # Ensures that the model is using the GPUs correctly, parallelization, etc
  if not torch.cuda.is_available():
    print('WARNING: using CPU, this will be slow!')
    model = torch.nn.DataParallel(model)
  elif args.distributed:
    # For multiprocessing distributed, DistributedDataParallel constructor
    # should always set the single device scope, otherwise,
    # DistributedDataParallel will use all available devices.
    if args.gpu is not None:
      torch.cuda.set_device(args.gpu)
      model.cuda(args.gpu)
      # When using a single GPU per process and per
      # DistributedDataParallel, we need to divide the batch size
      # ourselves based on the total number of GPUs of the current node.
      args.batch_size = int(args.batch_size / ngpus_per_node)
      args.val_batch_size = int((args.val_batch_size or args.batch_size) / ngpus_per_node)
      args.workers = int((args.workers + ngpus_per_node - 1) / ngpus_per_node)
      model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=False)
    else:
      model.cuda()
      # DistributedDataParallel will divide and allocate batch_size to all
      # available GPUs if device_ids are not set
      model = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=False)
  elif args.gpu is not None:
    torch.cuda.set_device(args.gpu)
    model = model.cuda(args.gpu)
  else:
    model = torch.nn.DataParallel(model).cuda()

  # Data loading code
  
  # Loads the training dataset into a specific object that associates each image <-> caption
  train_dataset = fromage_data.get_retrieval_dataset(args, 'train', process_cap=False)
  print(f'Visual embeds from {len(train_dataset)} examples.')
  print('num images', len(set(train_dataset.image)))

  print('Num text', len(train_dataset.text))

  if args.distributed:
    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, shuffle=False) # drop_last=True

  else:
    train_sampler = None
  print('batch size', args.batch_size )
  
  # Creates the data loader - handles batching, shuffling, etc
  data_loader = torch.utils.data.DataLoader(
      train_dataset, batch_size=args.batch_size, shuffle=False,
      num_workers=args.workers, pin_memory=False, sampler=train_sampler)
  

  args.steps_per_epoch = len(data_loader)

  # Considers the case of multiple datasets provided for creating the datastore, and aggregates them
  if args.datastore_multiple_datasets is not None:
    print('Building datastore from', args.datastore_multiple_datasets)

    tgt_dataset = args.dataset
    args.language = 'caption'  # retrieve in EN
    args.multilingual = True   # to load retrieval in HF format

    ret_datasets = []

    for dataset_name in args.datastore_multiple_datasets:
        args.dataset = [dataset_name]
        d = fromage_data.get_retrieval_dataset(args, 'train', process_cap=False)
        ret_datasets.append(d)

    all_train_dataset = torch.utils.data.ConcatDataset(ret_datasets)

    if 'siglip' in args.visual_model.lower() or 'jina' in args.visual_model.lower():
        def collate_pil_images(batch):
            images, idxs = zip(*batch)
            return list(images), list(idxs)

        data_loader = torch.utils.data.DataLoader(
            all_train_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=False,
            sampler=train_sampler,
            collate_fn=collate_pil_images  # <- personalizado para PIL
        )
    else:
        data_loader = torch.utils.data.DataLoader(
            all_train_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=False,
            sampler=train_sampler
        )

    print('Examples from datastore:', all_train_dataset.datasets[0].text[:5])
    args.dataset = tgt_dataset
  else:
      all_train_dataset = data.get_retrieval_dataset(args, 'train', process_cap=False)

  if args.scores_path is None:
    cudnn.benchmark = True
    print('evaluateeee', args.evaluate, args.evaluate_split)

    # scores, _ = evaluation(model, data_loader, all_train_dataset, tokenizer, args)
    embeds = compute_embeds_img_txt(model, tokenizer, data_loader, data_loader, args)

    all_image_embeds = embeds[0]
    all_text_embeds = embeds[1]
    print('all_image_embeds',all_image_embeds.shape, all_text_embeds.shape, flush=True)

    scores = all_image_embeds @ all_text_embeds.t()
    print('scores', scores.shape, flush=True)
    torch.save(scores, os.path.join(args.log_dir, 'scores.pth'))
    print('saved scores',flush=True)
  else:
    print('Loading scores from', args.scores_path, flush=True)
    scores = torch.load(args.scores_path)
    print('scores', scores.shape, flush=True)


  # Returns, for each image, the most similar captions, and computes the threshold
  similar_texts, top_k_texts, top_k_scores, ranks, thresh = process_scores_img_txt(scores, data_loader, all_train_dataset, args)
  
  assert len(similar_texts) == sum([len(d.image) for d in all_train_dataset.datasets])
  print('len(similar_texts)', len(similar_texts), flush=True)
  
  # retrieved_text = {im: cap for im, cap in zip(train_dataset.image, similar_texts)}
  few_shot_info = {}

  # Land Coverage and Land Usage Part
  # Load land coverage and land usage descriptions
  '''
  land_coverage_descriptions, coverage_title_mapping = load_land_descriptions(args.land_coverage_json)
  land_usage_descriptions, usage_title_mapping = load_land_descriptions(args.land_usage_json)

  # Precompute land coverage and land usage text embeddings once before the loop
  # Precompute land coverage and land usage text embeddings once before the loop
  if 'siglip' in args.visual_model:
      inputs_coverage = tokenizer(text=land_coverage_descriptions, return_tensors="pt", padding=True, truncation=True).to("cuda")
      text_features_coverage = model.module.get_text_features(**inputs_coverage)
      text_features_coverage /= text_features_coverage.norm(dim=-1, keepdim=True)

      inputs_usage = tokenizer(text=land_usage_descriptions, return_tensors="pt", padding=True, truncation=True).to("cuda")
      text_features_usage = model.module.get_text_features(**inputs_usage)
      text_features_usage /= text_features_usage.norm(dim=-1, keepdim=True)

  elif args.is_open_clip_model:
      text_inputs_coverage = tokenizer(land_coverage_descriptions).cuda()
      text_features_coverage = model.module.encode_text(text_inputs_coverage)
      text_features_coverage /= text_features_coverage.norm(dim=-1, keepdim=True)

      text_inputs_usage = tokenizer(land_usage_descriptions).cuda()
      text_features_usage = model.module.encode_text(text_inputs_usage)
      text_features_usage /= text_features_usage.norm(dim=-1, keepdim=True)

  else:
      tokenized_coverage = tokenizer(land_coverage_descriptions, return_tensors="pt", padding=True, truncation=True).to("cuda")
      text_features_coverage = model.module.get_text_features(
          input_ids=tokenized_coverage["input_ids"],
          attention_mask=tokenized_coverage["attention_mask"]
      )
      text_features_coverage /= text_features_coverage.norm(dim=-1, keepdim=True)

      tokenized_usage = tokenizer(land_usage_descriptions, return_tensors="pt", padding=True, truncation=True).to("cuda")
      text_features_usage = model.module.get_text_features(
          input_ids=tokenized_usage["input_ids"],
          attention_mask=tokenized_usage["attention_mask"]
      )
      text_features_usage /= text_features_usage.norm(dim=-1, keepdim=True)
  '''
  # all_images = [i for d in data_loader.dataset.datasets for i in d.image]
  # all_texts = [t for d in data_loader.dataset.datasets for t in d.text]
  counter = 0
  assert len(args.datastore_multiple_datasets) == len(all_train_dataset.datasets), (len(args.datastore_multiple_datasets), len(all_train_dataset.datasets))

  for dataset_name, ds in zip(args.datastore_multiple_datasets, all_train_dataset.datasets):
    
    # few_shot_info[dataset_name] = {}

    for i, img_id in enumerate(ds.image):
      general_i = i + counter
      image_embedding = all_image_embeds[general_i].unsqueeze(0).cuda()

      #top_coverage_labels = classify_land(model, image_embedding, text_features_coverage, land_coverage_descriptions, coverage_title_mapping, args.k_coverage)
      #top_usage_labels = classify_land(model, image_embedding, text_features_usage, land_usage_descriptions, usage_title_mapping, args.k_usage)
      # txt_id = ds.img2txt[i][0] # from the images, fetch the texts and choose the first

      # go to ranks, get row. check argmax. that's the id instead of the 0 up there
      best_cap_idx = ranks[general_i].argmax().item()
      txt_id = ds.img2txt[i][best_cap_idx]

      gt = ds.text[txt_id]
      assert txt_id in ds.img2txt[i], (txt_id, ds.img2txt[i])

      # --- BEGIN: Gold captions sorted by similarity ---
      # Obter todas as captions associadas à imagem
      all_txt_ids = ds.img2txt[i]
      all_gts = [ds.text[cap_id] for cap_id in all_txt_ids]

      if 'jina' in args.visual_model.lower():
        text_output = model.module.encode_text(
            texts=all_gts,
            task="retrieval",
            prompt_name="passage"
        )
        cap_embeds = torch.stack(text_output)

      elif 'siglip' in args.visual_model:
        inputs = tokenizer(text=all_gts, return_tensors="pt", padding="max_length", max_length=64, truncation=True).to("cuda")
        cap_embeds = model.module.get_text_features(**inputs)

      elif args.is_open_clip_model:
        tokens = tokenizer(all_gts).cuda()
        cap_embeds = model.module.encode_text(tokens)

      else:
        tokenized = tokenizer(all_gts, return_tensors="pt", padding=True, truncation=True).to("cuda")
        cap_embeds = model.module.get_text_features(
            input_ids=tokenized["input_ids"],
            attention_mask=tokenized["attention_mask"]
        )

      cap_embeds = cap_embeds / cap_embeds.norm(dim=-1, keepdim=True)

      # Calcular similaridade com a imagem
      sim_scores = (image_embedding @ cap_embeds.T).squeeze(0)
      sorted_indices = torch.argsort(sim_scores, descending=True)

      sorted_caps = [all_gts[idx] for idx in sorted_indices]
      sorted_scores = [sim_scores[idx].item() for idx in sorted_indices]
      # --- END: Gold captions sorted by similarity ---
      
      few_shot_info[f"{dataset_name}_{img_id}"] = {
        'retrieved' : similar_texts[general_i],
        f'top_{args.k}' : top_k_texts[general_i],
        'scores': top_k_scores[general_i],
        'gt': gt,
        #'top_coverage_labels': [label[0] for label in top_coverage_labels],
        #'top_coverage_scores': [label[1] for label in top_coverage_labels],
        #'top_usage_labels': [label[0] for label in top_usage_labels],
        #'top_usage_scores': [label[1] for label in top_usage_labels],
        'sorted_gt_captions': sorted_caps,
        'sorted_gt_scores': sorted_scores
      }

    counter += len(ds.image) # len(few_shot_info[dataset_name][img_id])
  # for i, img_id in enumerate(train_dataset.image):
  #     retrieved = retrieved_text[img_id]
  #     txt_id = train_dataset.img2txt[i][0] # from the images, fetch the texts and choose the first
  #     gt = train_dataset.text[txt_id]
  #     few_shot_info[img_id] = {
  #        'retrieved': retrieved,
  #        'gt': gt,
  #     }

  # del scores
  # del ranks

  # image-image

  # print('img2img')
  # scores = all_image_embeds @ all_image_embeds.t()
  # print('scores.shape', scores.shape)

  # scores.fill_diagonal_(float(-9999)) # do not get sim between image and itself
  # top5, _ = scores.topk(5)

  # metrics_scores(top5)
  # img_thresh = np.percentile(ranks.flatten(), args.img_threshold)
  # few_shot_info['img2img_thresh'] = img_thresh

  few_shot_info['img2gt_caps_thresh'] = thresh
  # data_dir = data.get_dirs_of_dataset(args.dataset[0])['dataset_dir']
  data_dir = args.save_dir
  fn = f'retrieved_p{args.threshold}_k{args.k}_datastore_SigLIP_FT_{"_".join(args.datastore_multiple_datasets)}'
  json.dump(few_shot_info, open(os.path.join(data_dir, fn + '.json'), "w"),indent=2)
  json.dump(vars(args), open(os.path.join(data_dir, fn + '_args.json'), "w"),indent=2)

  # Análise Estatística de onde é que as retrieve captions vêm (dataset)
  text_to_dataset = {}
  for dataset_name, ds in zip(args.datastore_multiple_datasets, all_train_dataset.datasets):
      for text in ds.text:
          text_to_dataset[text] = dataset_name

  caption_origins = defaultdict(lambda: defaultdict(int))

  for image_key, data in few_shot_info.items():
      if image_key == 'img2gt_caps_thresh':  # ignora entrada especial
          continue
      image_dataset = image_key.split("_")[0]  # extrai dataset do nome
      for caption in data['retrieved']:
          origin_dataset = text_to_dataset.get(caption, "unknown")
          caption_origins[image_dataset][origin_dataset] += 1
  
  caption_origins_percent = {}
  for image_dataset, origin_counts in caption_origins.items():
      total = sum(origin_counts.values())
      caption_origins_percent[image_dataset] = {
          k: round(v / total * 100, 2) for k, v in origin_counts.items()
      }

  with open(os.path.join(data_dir, fn + '_retrieval_origin.json'), 'w') as f:
    json.dump(caption_origins_percent, f, indent=2)

  assert len(args.dataset) == 1


def process_scores_img_txt(scores, data_loader, all_train_dataset, args):
    print('scores', scores.shape, flush=True)

    sizes = [len(d.img2txt) for d in data_loader.dataset.datasets]
    img2txt = combine_mappings([d.img2txt for d in data_loader.dataset.datasets])
    print('len(img2txt)', len(img2txt), flush=True)
    print('sizes', sizes, img2txt[sizes[0]-1], img2txt[sizes[0]], img2txt[sizes[0]+1], flush=True)

    ranks = np.zeros((scores.shape[0], len(img2txt[0])))

    for index, score in enumerate(scores):
        ranks[index] = score[img2txt[index]]

    print('ranks.shape', ranks.shape, flush=True)
    metrics_scores(ranks)

    # Aqui, esta linha comentada o que faz é que args.threshold passa a ser um quantil e se for 0, o threshold base é o score minimo entre imagens e as suas gold captions (ranks)
    #thresh = np.percentile(ranks.flatten(), args.threshold)

    # Aqui foi para tentar corrigir o problema do UCM, caso contrário não consigo ter suficiente
    thresh = args.threshold
    print('thresh', thresh, args.threshold, flush=True)

    similar_texts = []
    top_k_texts = []
    top_k_scores = []

    for img_idx in tqdm(range(scores.shape[0])):
        scores_this_image = scores[img_idx]

        # Remove gold captions
        mask = torch.ones_like(scores_this_image, dtype=torch.bool)
        for cap_idx in img2txt[img_idx]:
            mask[cap_idx] = False

        # Get gold captions' texts for this image (case-insensitive, stripped)
        gold_texts_set = set()
        for cap_idx in img2txt[img_idx]:
            gold_text = get_text(all_train_dataset, cap_idx).strip().lower()
            gold_texts_set.add(gold_text)

        # Apply threshold
        valid_mask = mask & (scores_this_image > thresh)
        valid_scores = scores_this_image[valid_mask]
        valid_indices = torch.arange(scores.shape[1])[valid_mask]

        if valid_scores.numel() == 0:
            similar_texts.append([])
            top_k_texts.append([])
            top_k_scores.append([])
            continue

        # Sort by score
        sorted_scores, sorted_idx = torch.sort(valid_scores, descending=True)
        sorted_indices = valid_indices[sorted_idx]

        # Deduplicate and exclude captions that are textually equal to any gold caption
        seen_texts = set()
        dedup_indices = []
        final_scores = []
        for idx in sorted_indices:
            text = get_text(all_train_dataset, idx.item()).strip().lower()
            if text in gold_texts_set:
                continue  # Exclude if text matches any gold caption for this image
            if text not in seen_texts:
                seen_texts.add(text)
                dedup_indices.append(idx)
                final_scores.append(scores_this_image[idx].item())
            if len(dedup_indices) == 1000:
                break

        texts = [get_text(all_train_dataset, idx.item()) for idx in dedup_indices]
        k_retrieve = min(args.k, len(dedup_indices))

        #similar_texts.append(texts)
        similar_texts.append(texts[:k_retrieve])

        top_k_texts.append(texts[:k_retrieve])
        top_k_scores.append(final_scores[:k_retrieve])

    return similar_texts, top_k_texts, top_k_scores, ranks, thresh
  
import bisect

def cumsum(sequence):
        r, s = [], 0
        for e in sequence:
            l = len(e)
            r.append(l + s)
            s += l
        return r

def get_image(dataset, idx):

  cumulative_sizes = cumsum(dataset.datasets) # size of images
  dataset_idx = bisect.bisect_right(cumulative_sizes, idx)
  if dataset_idx == 0:
      sample_idx = idx
  else:
      sample_idx = idx - cumulative_sizes[dataset_idx - 1]
  return dataset.datasets[dataset_idx].image[sample_idx]

def get_text(dataset, idx):

  cumulative_sizes = cumsum([d.txt2img for d in dataset.datasets]) # this gets the size of txt in each dataset
  dataset_idx = bisect.bisect_right(cumulative_sizes, idx)
  if dataset_idx == 0:
      sample_idx = idx
  else:
      sample_idx = idx - cumulative_sizes[dataset_idx - 1]

  return dataset.datasets[dataset_idx].text[sample_idx]
 
def dict_metrics_to_pandas(d):
    wrapped_dict = {key: [round(value,3)] for key, value in d.items()}
    return pd.DataFrame(wrapped_dict, index=[0])

# Not used
@torch.no_grad()
def evaluation(model, data_loader, train_dataset, tokenizer, args):
    # test
    model.eval()

    # metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Evaluation:'

    print('Computing features for evaluation...')
    start_time = time.time()

    if type(train_dataset) == torch.utils.data.ConcatDataset:
      texts = [t for d in train_dataset.datasets for t in d.text]
    else:
      texts = train_dataset.text # Text from train
    print('len(texts)', len(texts))
    print('len(images)', len(data_loader.dataset))

    num_text = len(texts)
    text_bs = 128
    text_ids = []
    text_embeds = []
    text_atts = []
    for i in range(0, num_text, text_bs):
        text = texts[i: min(num_text, i + text_bs)]
        if args.is_open_clip_model:
          tokenized = tokenizer(text).cuda(args.gpu, non_blocking=True)
          text_output = model.module.encode_text(tokenized.cuda())
        else:
          text_input = batchToGPU(tokenizer(text, max_length=32, padding="max_length", return_tensors="pt", truncation=True), args)
          text_output = model.module.get_text_features(input_ids=text_input["input_ids"], attention_mask=text_input['attention_mask'])
        text_output /= text_output.norm(dim=-1,keepdim=True)
        text_output = text_output.detach().cpu()
        text_embeds.append(text_output)

    text_embeds = torch.cat(text_embeds, dim=0)
    print('text_embeds', text_embeds.shape)

    image_feats = []
    image_embeds = []
    for image, img_id in tqdm(data_loader):
        if args.precision == 'fp16':
          image = image.half()
        elif args.precision == 'bf16':
          image = image.bfloat16()
        image = image.cuda(args.gpu, non_blocking=True)
        if args.is_open_clip_model:
          image_embed = model.module.encode_image(image)
        else:
          image_embed = model.module.get_image_features(image)
        image_embed /= image_embed.norm(dim=-1, keepdim=True)
        image_embed = image_embed.detach().cpu()
        image_embeds.append(image_embed)
    print('len(image_embeds)', len(image_embeds),image_embeds[0].shape,flush=True)
    image_embeds = torch.cat(image_embeds, dim=0)

    print('preparing to do similarity')
    sims_matrix = image_embeds @ text_embeds.t()
    score_matrix_i2t = sims_matrix
    
    return score_matrix_i2t, image_embeds.float().numpy()

@torch.no_grad()
def compute_embeds_img_txt(model, tokenizer, loader, train_loader, args):
    model.eval()
    
    image_embeds = []
    for image, img_id in tqdm(loader):
        if 'jina' in args.visual_model.lower():
          # Jina espera lista de PIL images e task explícito
          image_embed = model.module.encode_image(images=image, task="retrieval")
          image_embed = torch.stack(image_embed)
        elif 'siglip' in args.visual_model:   
          inputs = tokenizer(images=image, return_tensors="pt").to("cuda")
          image_embed = model.module.get_image_features(**inputs)
        # Uses CLIP to extract embeddings for the images
        else:
          if args.is_open_clip_model:
            image = image.cuda()
            image_embed = model.module.encode_image(image)
          else:
            image = image.cuda()
            image_embed = model.module.get_image_features(image)
        image_embed /= image_embed.norm(dim=-1, keepdim=True)
        image_embed = image_embed.detach().cpu()
        
        image_embeds.append(image_embed)

    # Group together all image embeddings
    image_embeds = torch.cat(image_embeds, dim=0).detach().cpu()
    print(f"[✅ FINAL] All image embeds shape: {image_embeds.shape}")
    print('image embeds done', flush=True)
    
    # If multiple datasets were considered, the for iterates on the loader to get all the captions. Otherwise, gets only the texts from the only dataset
    if type(train_loader.dataset) == torch.utils.data.ConcatDataset:
        texts = [t for d in train_loader.dataset.datasets for t in d.text]
    else:
        texts = train_loader.dataset.text
    num_text = len(texts)
    # Text Batch
    text_bs = 128
    text_embeds = []
    for i in tqdm(range(0, num_text, text_bs)):
      text = texts[i: min(num_text, i + text_bs)]
      if 'jina' in args.visual_model.lower():
        text_output = model.module.encode_text(
            texts=text,
            task="retrieval",
            prompt_name="passage"
        )
        text_output = torch.stack(text_output)
      elif 'siglip' in args.visual_model:
          inputs = tokenizer(text=text, return_tensors="pt", padding="max_length", max_length=64, truncation=True).to("cuda")
          text_output = model.module.get_text_features(**inputs)
      else:
        if args.is_open_clip_model:
            tokenized = tokenizer(text).cuda()
            text_output = model.module.encode_text(tokenized)
        else:
            tokenized = tokenizer(text, return_tensors="pt", padding=True, truncation=True).to("cuda")
            text_output = model.module.get_text_features(input_ids=tokenized["input_ids"],
                                                        attention_mask=tokenized["attention_mask"])
      
      text_output /= text_output.norm(dim=-1, keepdim=True)
      text_output = text_output.detach().cpu()
      text_embeds.append(text_output)
    
    print('before text embeds', flush=True)
    text_embeds = torch.cat(text_embeds, dim=0)
    print(f"[✅ FINAL] All text embeds shape: {text_embeds.shape}")
    print('after text embeds', flush=True)
    
    # Returns the embeddings of images and text from (all) datasets
    return image_embeds, text_embeds

def combine_mappings(mappings):
    # Initialize combined_mapping with an empty dictionary
    combined_mapping = {}
    
    # Track the maximum key and value as we go
    max_key = -1
    max_value = -1
    
    for mapping in mappings:
        # For each mapping, shift the keys and values by the current max_key and max_value
        for key, value_list in mapping.items():
            # New key shifted by the current max_key + 1
            new_key = key + max_key + 1
            
            # New value list shifted by the current max_value + 1
            new_value_list = [v + max_value + 1 for v in value_list]
            
            # Add the new key-value pair to the combined mapping
            combined_mapping[new_key] = new_value_list
        
        # Update max_key and max_value for the next iteration
        max_key = max(combined_mapping.keys())
        max_value = max(max(v) for v in combined_mapping.values())
    
    return combined_mapping

def metrics_scores(scor):
    # Metrics
    if type(scor) == torch.Tensor:
        similarity_flat = scor.flatten().detach().numpy()
    else:
        similarity_flat = scor

    mean_similarity = similarity_flat.mean()
    std_similarity = similarity_flat.std()
    var_similarity = similarity_flat.var()
    min_similarity = similarity_flat.min()
    max_similarity = similarity_flat.max()
    median_similarity = np.median(similarity_flat)
    q25 = np.percentile(similarity_flat, 25)
    q75 = np.percentile(similarity_flat, 75)
    q90 = np.percentile(similarity_flat, 90)
    q99 = np.percentile(similarity_flat, 99)

    # Print metrics
    print(f"Mean: {mean_similarity}")
    print(f"Standard Deviation: {std_similarity}")
    print(f"Variance: {var_similarity}")
    print(f"Min: {min_similarity}")
    print(f"Max: {max_similarity}")
    print(f"Median: {median_similarity}")
    print(f"25th Percentile: {q25}")
    print(f"75th Percentile: {q75}")
    print(f"90th Percentile: {q90}")
    print(f"99th Percentile: {q99}")

def save_results(args,generated_captions):
    name = args.dataset + "_" + str(args.k) + "_in_context" + str(args.in_context) + "_"+ args.split + ".beam_" + str(args.beam_size)
    
    outputs_dir = os.path.join(args.log_dir, "outputs")
    if not os.path.exists(outputs_dir):
        os.makedirs(outputs_dir)

    # Save results file with top caption for each image :
    # (JSON file of image -> caption output by the model)
    results = []
    for coco_id, top_k_captions in generated_captions.items():
        caption = top_k_captions[0]
        results.append({"image_id": int(coco_id), "caption": caption})
    
    results_output_file_name = os.path.join(outputs_dir, name + ".json")
    json.dump(results, open(results_output_file_name, "w"), ensure_ascii=False)

    # Save results file with all generated captions for each image:
    # JSON file of image -> top-k captions output by the model. Used for reranking after
    results = []
    for coco_id, top_k_captions in generated_captions.items():
        captions = top_k_captions 
        results.append({"image_id": int(coco_id), "captions": captions})

    results_output_file_name = os.path.join(outputs_dir, name + ".top_%d" % args.eval_beam_size + ".json")
    json.dump(results, open(results_output_file_name, "w"),ensure_ascii=False)
    return results_output_file_name

def batchToGPU(batch, args, return_loss=True):
        processed_batch = {}
        if return_loss:
          processed_batch['return_loss'] = True

        processed_batch["input_ids"] = batch["input_ids"].cuda(args.gpu, non_blocking=True)
        processed_batch["attention_mask"] = batch["attention_mask"].cuda(args.gpu, non_blocking=True)

        if 'pixel_values' in batch:
          if args.precision == 'fp16':
              processed_batch["pixel_values"] = batch["pixel_values"].half().cuda(args.gpu, non_blocking=True)
          elif args.precision == 'bf16':
              processed_batch["pixel_values"] = batch["pixel_values"].bfloat16().cuda(args.gpu, non_blocking=True)
          else:
              processed_batch["pixel_values"] = batch["pixel_values"].cuda(args.gpu, non_blocking=True)
        #print(processed_batch["input_ids"].shape, processed_batch["attention_mask"].shape, processed_batch["pixel_values"].shape)
        return processed_batch   

def load_land_descriptions(json_path):
    """
    Loads the land coverage descriptions and corresponding labels from a JSON file.
    
    Parameters:
        json_path (str): Path to the JSON file containing land coverage labels.
          Returns:
        descriptions (list): List of text descriptions for land coverage categories.
        description_to_title (dict): Mapping from descriptions to land coverage labels.
    """
    import json
    with open(json_path, "r") as f:
        coverage_data = json.load(f)

    descriptions = []
    description_to_title = {}

    for main_category, subcategories in coverage_data.items():
      for subcategory, details in subcategories.items():
          if "subclasses" in details:
              for subclass, subclass_description in details["subclasses"].items():
                descriptions.append(subclass_description)
                description_to_title[subclass_description] = subclass
                print(subclass)

    return descriptions, description_to_title


def classify_land(model, image_tensor, embeddings, descriptions, description_to_title, k_usage):
    """
    Classifies an image into land usage categories using CLIP.

    Parameters:
        model (torch.nn.Module): CLIP model for classification.
        image_tensor (torch.Tensor): Image tensor.
        descriptions (list): List of land usage descriptions.
        description_to_title (dict): Mapping from descriptions to land usage labels.
        k_usage (int): Number of top land usage labels to return.
        classification_type (str): Either "land_coverage" or "land_usage" to specify the classification type.

    Returns:
        list: List of tuples (label, similarity score).
    """
    with torch.no_grad():

        # Compute similarity scores using precomputed embeddings
        similarities = 100.0 * (image_tensor @ embeddings.T.cuda())
        top_k_indices = similarities.argsort(descending=True)[0, :k_usage]

        top_k_results = [
            (description_to_title[descriptions[idx]], similarities[0, idx].item())
            for idx in top_k_indices
        ]

    return top_k_results

if __name__ == '__main__':
  main(sys.argv[1:])

# a={0:'a',1:'b'}
# b={0:'c',1:'d',2:'e'}
# c={0:'f',1:'g',2:'h',3:'i'}
# l = [c,b,a]

# counter = 0
# img2txt = {}
# for i in l:
#   length = len(i)
#   info = {k + counter :v for k,v in i.items()}
#   img2txt.update(info)
#   counter += length