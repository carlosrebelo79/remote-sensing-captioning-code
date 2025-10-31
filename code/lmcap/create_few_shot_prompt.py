"""Training example.

Modified from https://github.com/pytorch/examples/blob/main/imagenet/main.py.
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim
from torch.optim.lr_scheduler import StepLR
from warmup_scheduler import GradualWarmupScheduler
import torch.multiprocessing as mp
import torch.utils.data
import torch.utils.data.distributed
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.tensorboard import SummaryWriter
import torchvision

from fromage import data
#from fromage import losses as losses_utils
#from fromage import models
from fromage import utils
#from fromage import evaluate
#from transformers import AutoTokenizer
#from transformers import CLIPModel
#from transformers import CLIPTokenizer
#import open_clip

#from collections import defaultdict

#import wandb

#import pickle
from tqdm import tqdm
import pandas as pd

# from dino.dino_utils import filter_CLIP_keys_from_DINOWrapper

# Disable HuggingFace tokenizer parallelism.
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Available LLM models.
llm_models = ['facebook/opt-125m', 'facebook/opt-350m', 'facebook/opt-1.3b',
              'facebook/opt-2.7b', 'facebook/opt-6.7b', 'facebook/opt-13b', 'facebook/opt-30b',
              'facebook/opt-66b', 'llama-7b', 'togethercomputer/RedPajama-INCITE-7B-Base', 
              'togethercomputer/RedPajama-INCITE-7B-Chat', 'llamav2-7b', 'mistralai/Mistral-7B-v0.1']
datasets = ['cc3m']
best_score = 0  # Variable to keep track of best model so far.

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
            help='number of training steps per epoch')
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
  parser.add_argument('--threshold_img_txt', default=0, type=float, help='keep examples over this threshold.', required=True)
  parser.add_argument('--threshold_img_img', default=0, type=float, help='keep examples over this threshold.', required=True)
  parser.add_argument('--threshold', default=0, type=int, metavar='N', help='percentile threshold.', required=True)
  parser.add_argument('--ds_dir', default=None, type=str, help='where to store things.')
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
  args = parse_args(args)
  print('args', args)
  i = args.start_exp_number
  args.log_dir = os.path.join(args.log_base_dir, args.exp_name)
  while os.path.exists(args.log_dir):
    args.log_dir = os.path.join(args.log_base_dir, f'{args.exp_name}_{i}')
    i += 1
  os.makedirs(args.log_dir)
  # wandb.tensorboard.patch(root_logdir=args.log_dir)
  # run = wandb.init(project="fromage", name=args.run_name, config=args)

  with open(os.path.join(args.log_dir, f'args.json'), 'w') as wf:
    json.dump(vars(args), wf, indent=4)

  with open(os.path.join(args.log_dir, f'git_info.txt'), 'w') as wf:
    utils.dump_git_status(out_file=wf)

  print(f'Logging to {args.log_dir}.')

  if args.seed is not None:
    torch.manual_seed(args.seed)
    cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    warnings.warn('You have chosen to seed training. '
            'This will turn on the CUDNN deterministic setting, '
            'which can slow down your training considerably! '
            'You may see unexpected behavior when restarting '
            'from checkpoints.')

  if args.gpu is not None:
    warnings.warn('You have chosen a specific GPU. This will completely '
            'disable data parallelism.')

  if args.dist_url == "env://" and args.world_size == -1:
    args.world_size = int(os.environ["WORLD_SIZE"])

  args.distributed = args.world_size > 1 or args.multiprocessing_distributed
  print('*******************is distributed**********************', args.distributed)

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
  if not args.load_only_clip:
    raise ValueError("load only clip",args.load_only_clip)

  else:
    print('Loading CLIP model only:', args.visual_model, args.load_vm_weights, args.vm_weights_dir)
    args.is_open_clip_model = utils.check_if_open_clip_model(args.visual_model) # bool
    print('Is open clip model:', args.is_open_clip_model)
    
    model, tokenizer = utils.load_clip(args.visual_model)

  if args.precision == 'fp16':
    model = model.float()
  elif args.precision == 'bf16':
    model = model.bfloat16()


  # Print parameters and count of model.
  #param_counts_text = utils.get_params_count_str(model)
  #with open(os.path.join(args.log_dir, 'param_count.txt'), 'w') as f:
  #  f.write(param_counts_text)

  # Log trainable parameters to Tensorboard.
  #_, total_trainable_params, total_nontrainable_params = utils.get_params_count(model)
  #writer = SummaryWriter(args.log_dir)
  #writer.add_scalar('params/total', total_trainable_params + total_nontrainable_params, 0)
  #writer.add_scalar('params/total_trainable', total_trainable_params, 0)
  #writer.add_scalar('params/total_non_trainable', total_nontrainable_params, 0)
  #writer.close()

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
  if 'NWPU' in args.dataset:
    # for NWPU, the json format is different than the rest so even for english load from HF dataset format
    args.multilingual = True
    args.language = 'caption'

  test_dataset = data.get_retrieval_dataset(args, 'test', process_cap=False)
  print(f'Visual embeds from {len(test_dataset)} examples.')
  print('num images', len(set(test_dataset.image)))

  # Load land coverage and land usage descriptions
  land_coverage_descriptions, coverage_title_mapping = load_land_descriptions(args.land_coverage_json)
  land_usage_descriptions, usage_title_mapping = load_land_descriptions(args.land_usage_json)

  if args.distributed:
    sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, shuffle=False) # drop_last=True

  else:
    sampler = None
  print('batch size', args.batch_size )
  
  print("********************** NUM WORKERS *************************** ", args.workers)
  print("********************** Sampler *************************** ", sampler)
  print("********************** Batch *************************** ", args.batch_size)

  if 'siglip' in args.visual_model.lower() or 'jina' in args.visual_model.lower():
      def collate_pil_images(batch):
          images, idxs = zip(*batch)
          return list(images), list(idxs)

      test_loader = torch.utils.data.DataLoader(
          test_dataset,
          batch_size=args.batch_size,
          shuffle=False,
          num_workers=args.workers,
          pin_memory=False,
          sampler=sampler,
          collate_fn=collate_pil_images  # <- personalizado para PIL
      )
  else:
      test_loader = torch.utils.data.DataLoader(
          test_dataset,
          batch_size=args.batch_size,
          shuffle=False,
          num_workers=args.workers,
          pin_memory=False,
          sampler=sampler
      )

  args.steps_per_epoch = len(test_loader)

  if args.datastore_multiple_datasets is not None:
    print('Bulding datastore from', args.datastore_multiple_datasets)

    tgt_dataset = args.dataset
    args.language = 'caption' # retrieve in EN
    args.multilingual = True # to load retrieval em HF format

    ret_datasets = []

    for dataset_name in args.datastore_multiple_datasets:
      args.dataset = [dataset_name]
      d = data.get_retrieval_dataset(args, 'train', process_cap=False)
      ret_datasets.append(d)
    
    all_train_dataset = torch.utils.data.ConcatDataset(ret_datasets)

    print('Examples from datastore:', all_train_dataset.datasets[0].text[:5])
    args.dataset = tgt_dataset
  else:
    all_train_dataset = data.get_retrieval_dataset(args, 'train', process_cap=False) # text from this one

  if 'siglip' in args.visual_model.lower() or 'jina' in args.visual_model.lower():
      def collate_pil_images(batch):
          images, idxs = zip(*batch)
          return list(images), list(idxs)

      train_loader = torch.utils.data.DataLoader(
          all_train_dataset,
          batch_size=args.batch_size,
          shuffle=False,
          num_workers=args.workers,
          pin_memory=False,
          sampler=sampler,
          collate_fn=collate_pil_images  # <- personalizado para PIL
      )
  else:
      train_loader = torch.utils.data.DataLoader(
          all_train_dataset,
          batch_size=args.batch_size,
          shuffle=False,
          num_workers=args.workers,
          pin_memory=False,
          sampler=sampler
      )


  if args.scores_path is None:
    cudnn.benchmark = True
    print('evaluateeee', args.evaluate, args.evaluate_split)

    # scores, _ = evaluation(model, data_loader, all_train_dataset, tokenizer, args)
    embeds = compute_embeds_img_txt(model, tokenizer, test_loader, train_loader, args)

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
  if 'siglip' in args.visual_model.lower():
     image_embeds, all_image_embeds  = compute_scores_img2img(model, tokenizer, test_loader, train_loader, args)
  else:
    image_embeds, all_image_embeds  = compute_scores_img2img(model, None, test_loader, train_loader, args)
  scores_imgimg = image_embeds @ all_image_embeds.t()
  print('scores', scores_imgimg.shape, image_embeds.shape, all_image_embeds.shape, flush=True)
  torch.save(scores_imgimg, os.path.join(args.log_dir, 'scores_imgimg.pth'))
  print('saved scores_imgimg',flush=True)
  similar_images, top_k_imgs, top_k_scores_imgs, thresh_imgimg = process_scores_img_img(scores_imgimg, test_loader, all_train_dataset, args)

  similar_texts, top_k_texts, top_k_scores, ranks, thresh = process_scores_img_txt(scores, test_loader, all_train_dataset, args)
  
  assert len(similar_texts) == len(test_dataset), (len(similar_texts),len(test_dataset))
  print('len(similar_texts)', len(similar_texts), flush=True)
  
  # retrieved_text = {im: cap for im, cap in zip(train_dataset.image, similar_texts)}
  few_shot_info = {}

  # all_images = [i for d in data_loader.dataset.datasets for i in d.image]
  # all_texts = [t for d in data_loader.dataset.datasets for t in d.text]

  assert len(args.datastore_multiple_datasets) == len(all_train_dataset.datasets), (len(args.datastore_multiple_datasets), len(all_train_dataset.datasets))

  # for dataset_name, ds in zip(args.datastore_multiple_datasets, all_train_dataset.datasets):
  ds = test_dataset
    
  few_shot_info = {}
  '''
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
  for i, img_id in enumerate(ds.image):
      image_embedding = all_image_embeds[i].unsqueeze(0).cuda()

      #top_coverage_labels = classify_land(model, image_embedding, text_features_coverage, land_coverage_descriptions, coverage_title_mapping, args.k_coverage)
      #top_usage_labels = classify_land(model, image_embedding, text_features_usage, land_usage_descriptions, usage_title_mapping, args.k_usage)

      best_cap_idx = ranks[i].argmax().item()
      txt_id = ds.img2txt[i][best_cap_idx]
      gt = ds.text[txt_id]

      few_shot_info[img_id] = {
          "captions": {
              "retrieved": similar_texts[i],
              f"top_{args.k}": top_k_texts[i],
              "scores": top_k_scores[i],
              "gt": gt
          }
          #"classification": {
          #    "top_coverage_labels": [label[0] for label in top_coverage_labels],
          #    "top_coverage_scores": [label[1] for label in top_coverage_labels],
          #    "top_usage_labels": [label[0] for label in top_usage_labels],
          #    "top_usage_scores": [label[1] for label in top_usage_labels]
          #}
      }

  assert len(few_shot_info) == len(similar_texts),  (len(few_shot_info), len(similar_texts))

  assert image_embeds.shape[0] == len(similar_images), (image_embeds.shape[0], len(similar_images))
  assert len(similar_images) == len(similar_texts), (len(similar_images), len(similar_texts))

  for i, img_id in enumerate(ds.image):
    few_shot_info[img_id]['images'] = {
      'retrieved' : similar_images[i],
      f'top_{args.k}' : top_k_imgs[i],
      'scores': top_k_scores_imgs[i],
    }

  few_shot_info['threshold_img_txt'] = args.threshold_img_txt
  few_shot_info['threshold_img_img'] = args.threshold_img_img
  # data_dir = data.get_dirs_of_dataset(args.dataset[0])['dataset_dir']
  data_dir = os.path.join(args.ds_dir, "few_shot_prompts")
  if not os.path.exists(data_dir):
    os.makedirs(data_dir)
  split='test'
  fn = f'{args.dataset[0]}_{split}_retrieved_SigLIP_FT_p{args.threshold}_k{args.k}_datastore_{"_".join(args.datastore_multiple_datasets)}'
  json.dump(few_shot_info, open(os.path.join(data_dir, fn + '.json'), "w"),indent=2, ensure_ascii=False)
  json.dump(vars(args), open(os.path.join(data_dir, fn + '_args.json'), "w"),indent=2, ensure_ascii=False)

  assert len(args.dataset) == 1

def process_scores_img_img(scores, data_loader, all_train_dataset, args):
    print('img img scores', scores.shape, flush=True)

    
    # Top k or all indices
    topk = 1000 if scores.shape[1] > 1000 else scores.shape[1]

    top_x, _ = scores.topk(topk)

    print('top_x.shape', top_x.shape, flush=True)
    metrics_scores(top_x)

    # Calculate threshold
    # thresh = np.percentile(ranks.flatten(), args.threshold)
    
    # not calculating threshold, it should come as argument
    thresh = args.threshold_img_img
    print('thresh img img', thresh, args.threshold_img_img, flush=True)

    # Helper function to calculate mask
    def _calc_mask(scores, thresh):
        mask = scores > thresh
        return [torch.nonzero(row_mask, as_tuple=False).squeeze(1).tolist() for row_mask in mask]

    # Get indices above threshold
    indices_thresh = _calc_mask(scores, thresh)
    print('indices_thresh', len(indices_thresh), flush=True)

    
    # Retrieve top-k indices
    _, indices = torch.topk(scores, topk)
    indices = indices.tolist()
    print('indices', len(indices), len(indices[0]), flush=True)

    print('not repeateddd', flush=True)
    similar_images = []
    top_k_imgs = []
    top_k_scores = []

    # Process for each image
    for img_idx, (i, thresh_indices) in enumerate(tqdm(zip(indices, indices_thresh), total=len(indices))):
        filtered_indices = [idx for idx in i if idx in thresh_indices]
        imgs = [get_image(all_train_dataset, j, args) for j in filtered_indices]
        imgs = list(dict.fromkeys(imgs))  # Remove duplicates preserving insertion order
        similar_images.append(imgs[:args.k])

        # Create pairs of texts and scores
        text_score_pairs = [(get_image(all_train_dataset, j, args), scores[img_idx, j].item()) for j in i]
        text_score_pairs = list(dict.fromkeys(text_score_pairs))  # Remove duplicates

        # Extract top-k texts and scores
        imgs = [pair[0] for pair in text_score_pairs]
        s = [pair[1] for pair in text_score_pairs]

        top_k_imgs.append(imgs[:args.k])
        top_k_scores.append(s[:args.k])

    return similar_images, top_k_imgs, top_k_scores, thresh

def process_scores_img_txt(scores, data_loader, all_train_dataset, args):
    print('scores', scores.shape, flush=True)

    # Sizes of datasets
    sizes = len(data_loader.dataset.img2txt)

    # Combine mappings for image-to-text
    img2txt = data_loader.dataset.img2txt # combine_mappings([d.img2txt for d in data_loader.dataset])
    print('len(img2txt)', len(img2txt), flush=True)
    # print('sizes', sizes, img2txt[sizes[0]-1], img2txt[sizes[0]], img2txt[sizes[0]+1], flush=True)

    # Initialize ranks
    ranks = np.zeros((scores.shape[0], len(img2txt[0])))  # N_i x 5

    for index, score in enumerate(scores):
        ranks[index] = score[img2txt[index]]

    print('ranks.shape', ranks.shape, flush=True)
    
    # not calculating threshold, it should come as argument
    thresh = args.threshold_img_txt
    print('thresh', thresh, args.threshold_img_txt, flush=True)

    # Helper function to calculate mask
    def _calc_mask(scores, thresh):
        mask = scores > thresh
        return [torch.nonzero(row_mask, as_tuple=False).squeeze(1).tolist() for row_mask in mask]

    # Get indices above threshold
    indices_thresh = _calc_mask(scores, thresh)
    print('indices_thresh', len(indices_thresh), flush=True)

    # Top k or all indices
    topk = 1000 if scores.shape[1] > 1000 else scores.shape[1]

    # Retrieve top-k indices
    _, indices = torch.topk(scores, topk)
    indices = indices.tolist()
    print('indices', len(indices), len(indices[0]), flush=True)

    print('not repeateddd', flush=True)
    similar_texts = []
    top_k_texts = []
    top_k_scores = []

    for img_idx in tqdm(range(scores.shape[0])):
        scores_this_image = scores[img_idx]

        # Apply threshold
        valid_mask = scores_this_image > thresh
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

        # Deduplicate
        seen_texts = set()
        dedup_indices = []
        final_scores = []
        for idx in sorted_indices:
            text = get_text(all_train_dataset, idx.item()).strip().lower()
            if text not in seen_texts:
                seen_texts.add(text)
                dedup_indices.append(idx)
                final_scores.append(scores_this_image[idx].item())
            if len(dedup_indices) == 1000:
                break

        texts = [get_text(all_train_dataset, idx.item()) for idx in dedup_indices]
        k_retrieve = min(args.k, len(dedup_indices))

        # IMPLEMENTAÇÃO AQUI NÃO DISTINGUE SIMILAR TEXTS DE TOPK, SE SE QUISER TODOS OS SIMILAR TEXTS, É DESCOMENTAR O COMENTADO E COMENTAR O SEGUINTE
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

def get_image(dataset, idx, args, with_ds_name_prefix=True):

  cumulative_sizes = cumsum(dataset.datasets) # size of images
  dataset_idx = bisect.bisect_right(cumulative_sizes, idx)
  if dataset_idx == 0:
      sample_idx = idx
  else:
      sample_idx = idx - cumulative_sizes[dataset_idx - 1]

  img_name = dataset.datasets[dataset_idx].image[sample_idx]
  if with_ds_name_prefix:
    return f"{args.datastore_multiple_datasets[dataset_idx]}_{img_name}"
  return img_name

# 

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

    image_embeds = torch.cat(image_embeds, dim=0).detach().cpu()
    print('image embeds done', flush=True)
    
    if type(train_loader.dataset) == torch.utils.data.ConcatDataset:
        texts = [t for d in train_loader.dataset.datasets for t in d.text]
    else:
        texts = train_loader.dataset.text
    num_text = len(texts)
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
        text_output /= text_output.norm(dim=-1,keepdim=True)
        text_output = text_output.detach().cpu()
        text_embeds.append(text_output)
    
    print('before text embeds', flush=True)
    text_embeds = torch.cat(text_embeds, dim=0)
    print('after text embeds', flush=True)
    
    return image_embeds, text_embeds

@torch.no_grad()
def compute_scores_img2img(model, tokenizer, loader, train_loader, args):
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

        image_embeds.append(image_embed.detach().cpu())
        
    train_image_embeds = []
    for image, img_id in tqdm(train_loader):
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

        train_image_embeds.append(image_embed.detach().cpu())

    return torch.cat(image_embeds, dim=0), torch.cat(train_image_embeds, dim=0)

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
        similarities = image_tensor @ embeddings.T.cuda()
        top_k_indices = similarities.argsort(descending=True)[0, :k_usage]

        top_k_results = [
            (description_to_title[descriptions[idx]], similarities[0, idx].item())
            for idx in top_k_indices
        ]

    return top_k_results

def get_forbidden_captions(img_id, similar_images, datastore):
    """
    Given an image ID, its list of similar image IDs, and the datastore,
    return a list of 'forbidden' captions that should not be included
    in the retrieval for this input image. These include the retrieved
    and gold captions from all similar images.

    Args:
        img_id (str): Image ID of the input image.
        similar_images (dict): Dictionary mapping image IDs to list of similar image IDs.
        datastore (dict): Full datastore loaded from create_datastore output.

    Returns:
        List[str]: Captions that should not be retrieved.
    """
    forbidden = []
    for sim_img_id in similar_images.get(img_id, []):
        if sim_img_id not in datastore:
            continue
        caps = datastore[sim_img_id].get("captions", {})
        if "retrieved" in caps:
            forbidden.extend(caps["retrieved"])
        if "gt" in caps:
            # GT may be a single string or a list
            if isinstance(caps["gt"], list):
                forbidden.extend(caps["gt"])
            else:
                forbidden.append(caps["gt"])
    return forbidden

if __name__ == '__main__':
  main(sys.argv[1:])