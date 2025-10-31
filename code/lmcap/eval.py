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
import torch.distributed
# from torch.optim.lr_scheduler import StepLR
# from warmup_scheduler import GradualWarmupScheduler
import torch.multiprocessing as mp
import torch.utils.data
import torch.utils.data.distributed
import torchvision.transforms as transforms
import torchvision.datasets as datasets
# from torch.utils.tensorboard import SummaryWriter
import torchvision

from fromage import data as f_data
# from fromage import losses as losses_utils
# from fromage import models
from fromage import utils
# from fromage import evaluate
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM, Gemma3ForCausalLM
from transformers import BitsAndBytesConfig
from transformers import CLIPModel
from transformers import CLIPTokenizer
import open_clip

from collections import defaultdict

import wandb

import pickle
from tqdm import tqdm
import pandas as pd

from auto_gptq import AutoGPTQForCausalLM
from awq import AutoAWQForCausalLM

import unicodedata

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
  parser.add_argument('--llm_name', default='facebook/opt-6.7b',
            # choices=llm_models,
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
  
  parser.add_argument('--save_embeddings', action='store_true', default=False, help="Save embeddings or not.")
  parser.add_argument('--image_features_dir', default=None, help='Paths to pre computed image embeddings', type=lambda s: [x for x in s.split(',')])
  
  parser.add_argument('--k', default=4, type=int, metavar='N', help='Size of captions in few shot examples.')
  parser.add_argument('--N', default=5, type=int, metavar='N', help='Number of few shot examples.')
  parser.add_argument('--k_coverage', default=3, type=int, metavar='N', help='Number of labels retrieved for land coverage')
  parser.add_argument('--k_usage', default=3, type=int, metavar='N', help='Number of labels retrieved for land usage')

  # parser.add_argument('--not_repeated', action='store_true', default=False, help="When retrieving captions, force no repetitions if True.")
  parser.add_argument("--in_context", default=False, action="store_true", help="")
  parser.add_argument("--ids", type=str,help="Training ids to consider for the in-context learning' support examples" )
  parser.add_argument("--retrieved_info", type=str, help="File containing the info for the current dataset") 
  parser.add_argument("--support_caps", type=str, help="File containing the retrieved caps of the datastore examples")
  parser.add_argument("--reasoning_info", type=str, default=None, help="File containing the reasoning for the generation of the examples")
  parser.add_argument("--support_land_coverage", type=str, default=None, help="File containing the information about all the classes on land coverage")
  parser.add_argument("--support_land_usage", type=str, default=None, help="File containing the information about all the classes on land usage")
  parser.add_argument("--use_classification", action='store_true', default=False, help="Flag that determines if the classification is used or not")

  parser.add_argument("--pagerank", action="store_true", default=False, help="Flag to enable use of PageRank-based reranking.")
  parser.add_argument("--reranked_few_shot_info", type=str, default=None, help="Path to JSON file containing reranked few-shot image, gold, and retrieved caption orders.")

  parser.add_argument("--use_chat_template", default=False, action="store_true", help="")
  parser.add_argument("--translate", default=False, action="store_true", help="evaluate in translation mode or not")
  parser.add_argument("--everything_in_tgt_language", default=False, action="store_true", help="evaluate in translation where the retrieved examples are already in tgt language")
  parser.add_argument("--language", type=str, default='English', help="which language to evaluate on.")
  # generation args 
  parser.add_argument('--batch_size_lm', default=64, type=int, metavar='N', help='batch size for the LLM.')
  parser.add_argument("--max_caption_len", type=int, default=77)
  parser.add_argument("--length_penalty", type=float, default=0.0)
  parser.add_argument("--min_caption_len", type=int, default=0)
  parser.add_argument("--diversity_penalty", type=float, default=0)
  parser.add_argument("--num_beam_groups", type=int, default=1)
  parser.add_argument("--beam_size", type=int, default=3, help="Size of the decoding beam")
  parser.add_argument("--eval_beam_size", type=int, default=3, help="Number of sequences from the beam that should be used for evaluation")
  parser.add_argument('--datastore_multiple_datasets',  help='Delimited list of datasets:', default=None,
                      type=lambda s: [x for x in s.split(',')])
  #parser.add_argument("--prompt_by_img_similarity", default=False, action="store_true", help="instead of using fixed prompts, get examples from the images")
  parser.add_argument("--fixed_topk", default=False, action="store_true", help="use N topk examples or just above the threshold")
  parser.add_argument("--use_CoT", default=False, action="store_true", help="use chain of thought mode.")
  parser.add_argument("--use_unsloth", default=False, action="store_true", help="use unsloth.")
  # parser.add_argument("--generate_reasoning", default=False, action="store_true", help="Generate reasoning instead of the final caption.") # dont generate in this code

  parser.add_argument('--vl_model', default=False, action='store_true', help="If true, we are using VL Models.")
  parser.add_argument('--sampling', default=False, action='store_true', help="If true, we are using sampling for decoding.")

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
    main_worker(args.gpu, 1, args)


def main_worker(gpu, ngpus_per_node, args):
  """Setup code."""
  global best_score
  args.gpu = gpu

  print("*************************************************************")
  print(f"Selected GPU: {args.gpu}")
  print(f"Available GPUs: {torch.cuda.device_count()}")
  print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')}")
  print("*************************************************************")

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

  #args.llm_name = llama_ckpt[args.llm_name] if 'llama' in args.llm_name else args.llm_name
  
  # Here the tokenizer is chosen using autotokenizer - padding left because it has to have the same length and llm do not work on padded tokens
  text_tokenizer = AutoTokenizer.from_pretrained(args.llm_name, padding_side="left")
  text_tokenizer.pad_token = text_tokenizer.eos_token

  args.is_open_clip_model = utils.check_if_open_clip_model(args.visual_model)
  if 'NWPU' in args.dataset:
    # for NWPU, the json format is different than the rest so even for english load from HF dataset format
    args.multilingual = True
    args.language = args.language if args.translate else 'caption'
  test_dataset = f_data.get_retrieval_dataset(args, 'test') # images from test
  if args.distributed:
    test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, shuffle=False) # drop_last=True
  else:
    test_sampler = None
  print('test_dataset.imgid', test_dataset.imgid[:5])
  
  prompt_plan_path = build_prompt_plan_from_support(args, test_dataset.imgid, test_dataset.image)
  print(f"Prompt plan saved to {prompt_plan_path}")

  args.prompt_plan = prompt_plan_path

  # print('len(test_dataset.image), len(test_dataset.imgid)', len(test_dataset.image), len(test_dataset.imgid))
  # import sys; sys.exit(0)
  split_datastore = 'train'
  split_curr_dataset = 'test'
  args.generate_reasoning = False
  lmcap_dataset = f_data.get_lm_cap_dataset(text_tokenizer, test_dataset.image, test_dataset.imgid, split_datastore, split_curr_dataset, args)
  print('separator', lmcap_dataset.separator)
  separator = lmcap_dataset.separator.strip()

  # lmcap_dataset = torch.utils.data.Subset(lmcap_dataset, list(range(20)))

  data_loader = torch.utils.data.DataLoader(
      lmcap_dataset, batch_size=args.batch_size_lm, shuffle=False,
      num_workers=args.workers, pin_memory=False, sampler=test_sampler)
  #print('example of an instance:\n', lmcap_dataset[0][0])
  # import sys; sys.exit(0)


  torch_dtype = torch.float
  if args.precision == 'bf16':
    torch_dtype = torch.bfloat16
  elif args.precision == 'fp16':
    torch_dtype = torch.float16

  print('Using LLM:', args.llm_name)
  print('torch_dtype', torch_dtype)
  
  '''if args.llm_name == "TheBloke/TowerInstruct-7B-v0.1-GPTQ":
    print("Using Quantized Version of Tower")
    model_lm = AutoGPTQForCausalLM.from_quantized(args.llm_name, device_map="auto", use_safetensors=True, use_triton=True, quantize_config=None)'''
  # Configuração da quantização 4-bit com bitsandbytes (como no vLLM)
  quant_config = BitsAndBytesConfig(
      load_in_4bit=True,
      bnb_4bit_compute_dtype=torch.float16,
      bnb_4bit_use_double_quant=True,
      bnb_4bit_quant_type="nf4"
  )

  if 'aya' in args.llm_name:
    args.use_unsloth = False
    
  if 'aya-101' in args.llm_name:
    model_lm = AutoModelForSeq2SeqLM.from_pretrained(args.llm_name, device_map="auto", torch_dtype=torch_dtype)
  elif 'Qwen/Qwen3-32B-AWQ' in args.llm_name:
    model_lm = AutoModelForCausalLM.from_pretrained(args.llm_name)
    model_lm = model_lm.to("cuda")
  elif 'google/gemma-3-12b-it' in args.llm_name:
    model_lm = Gemma3ForCausalLM.from_pretrained(args.llm_name, torch_dtype=torch.bfloat16, device_map="auto", quantization_config=quant_config)
  else:
    # Activated Unsloth, which improves the efficiency of the LLM model in inference
    if args.use_unsloth:
      from unsloth import FastLanguageModel
      model_lm, text_tokenizer = FastLanguageModel.from_pretrained(args.llm_name, dtype=torch_dtype, load_in_4bit=False)
      text_tokenizer.padding_side = "left"
      text_tokenizer.pad_token = text_tokenizer.eos_token
      FastLanguageModel.for_inference(model_lm)
      #model_lm.to("cuda")
    else:
      model_lm = AutoModelForCausalLM.from_pretrained(args.llm_name, device_map="auto", quantization_config=quant_config, torch_dtype="auto", trust_remote_code=True)

  print("*********************************************")
  print(f"Model loaded on: {next(model_lm.parameters()).device}")
  print("*********************************************")

  # Configures LLM generation settings - PERCEBER MELHOR ESTES SETTINGS
  start = time.time()
  beam_size=args.beam_size

  # Control relationship between num_beams and num_return_sequences because the second has to be smaller than the first
  args.eval_beam_size = beam_size if args.eval_beam_size > beam_size else args.eval_beam_size
  
  thinking_budget = 1700
  if 'Qwen' in args.llm_name:
    args.generation_kwargs = {
      'max_new_tokens': thinking_budget,  # ou ajustado ao teu limite total
      'temperature': 0.6,
      'top_p': 0.95,
      'top_k': 20,
      'min_p': 0,
      'do_sample': True,
      'eos_token_id': text_tokenizer.eos_token_id,
      'pad_token_id': text_tokenizer.eos_token_id
    }
  else:
    if not args.sampling:
      args.generation_kwargs = {
        'max_new_tokens': args.max_caption_len, 
        'no_repeat_ngram_size': 0, 
        'length_penalty': args.length_penalty,
        # The model keeps $beam_size candidate sequences alive at each step, expanding and pruning them as it generates.
        'num_beams': beam_size, 
        #'early_stopping': True, 
        'eos_token_id': text_tokenizer.eos_token_id,
        # How much, from beam size, do I return as output (e.g. 5 beam size but return just top 3 from these 5)
        'num_return_sequences':args.eval_beam_size,
        'min_length':args.min_caption_len,
        'diversity_penalty':args.diversity_penalty,
        'num_beam_groups':args.num_beam_groups,
        'pad_token_id': text_tokenizer.eos_token_id
      }
    else:
      print("Doing Sampling!")
      args.generation_kwargs = {
        'do_sample': True,                  # ativa sampling
        'top_p': 0.9,                       # p-nucleus sampling (mantém decoding conservador)
        'temperature': 1.0,                 # neutral (sem alterar distribuição)
        'num_return_sequences': 9,          # gerar 9 hipóteses por exemplo
        'max_new_tokens': args.max_caption_len, 
        'min_length': args.min_caption_len,
        'eos_token_id': text_tokenizer.eos_token_id,
        'pad_token_id': text_tokenizer.eos_token_id
      }
    


  # IMPORTANT - with unsloth, uses sampling-based generation of tokens - here, instead of deterministic, it's like a weighted dice roll
  if args.use_unsloth:
    args.generation_kwargs = {
        'max_new_tokens': args.max_caption_len,
        'eos_token_id': text_tokenizer.eos_token_id,
        'num_return_sequences':args.eval_beam_size,
        'min_length':args.min_caption_len,
        'pad_token_id': text_tokenizer.eos_token_id,
        'do_sample': True,
        # Nucleus Sampling
        'top_p': None,
        # Restricts sampling to the top 50 highest probability tokens
        'top_k':None,
        # Controls output randomness (lower = more deterministic)
        'temperature':0.3,
    }
    print('generation args sampling')
  else:
    print('generation args beam search')
  generated_captions = {}
  prompt_examples = {}

  # Start of Generation
  print('Starting to generate')
  print('separator', separator)
  print('translate, language, everything_in_tgt_language, use_chat_template', args.translate, args.language, args.everything_in_tgt_language, args.use_chat_template)
  print(f"Available Memory: {torch.cuda.mem_get_info()[0] / 1e9:.2f} GB")
  print(f"Total Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

  if 'Qwen' in args.llm_name:
    print("----------QWEN MODEL-------------")
    for i, data in enumerate(tqdm(data_loader)):
      # few-shot learning prompt 
      input_with_prefix, cocos_id =data
      # if i%10==0:
      #     print("input_with_prefix",input_with_prefix)
      # print('input_with_prefix', input_with_prefix)
      # import sys; sys.exit(0)
      if i == 0:
          print("========== PROMPT EXAMPLE ==========")
          print(input_with_prefix[0])
          print("====================================")
          
      if i == 0:
        with open(os.path.join(args.log_dir, "prompt_example.txt"), "w", encoding="utf-8") as f:
            f.write(input_with_prefix[0])
      
      # , truncation=True ? # should do inside dataset to properly truncate
      # Convert prompt into LLM usable tokens
      dec_input_with_prefix = text_tokenizer(
          input_with_prefix,
          add_special_tokens=False,
          return_tensors='pt',
          max_length=2500,
          padding=True,
          truncation=True,
          return_attention_mask=True
      ).to("cuda")
      
      # Generation itself
      output_sequences = model_lm.generate(
          input_ids=dec_input_with_prefix.input_ids,
          attention_mask=dec_input_with_prefix.attention_mask,
          **args.generation_kwargs
      )
      
      input_length = dec_input_with_prefix.input_ids.size(-1)
      generated_ids = output_sequences[:, input_length:]
      current_batch_size = generated_ids.shape[0]
      output_ids_list = [generated_ids[i].tolist() for i in range(current_batch_size)]

      think_end_token_id = 151668
      im_end_token_id = 151645
      
      needs_continuation = []
      for output_ids in output_ids_list:
          if im_end_token_id in output_ids:
              needs_continuation.append(False)
          elif think_end_token_id in output_ids:
              needs_continuation.append(False)
          else:
              needs_continuation.append(True)

      needs_continuation = torch.tensor(needs_continuation, device="cuda")
      needs_continuation_indices = torch.nonzero(needs_continuation).squeeze(-1).tolist()
      no_continuation_indices = torch.nonzero(~needs_continuation).squeeze(-1).tolist()

      early_stopping_text = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n"
      early_stopping_ids = text_tokenizer([early_stopping_text], return_tensors="pt").input_ids.to("cuda")[0]

      if needs_continuation.any():
        input_ids_list = []
        for idx in needs_continuation_indices:
          seq = output_sequences[idx]
          seq = torch.cat([seq, early_stopping_ids], dim=-1)
          input_ids_list.append(seq)

        input_ids_next = torch.nn.utils.rnn.pad_sequence(input_ids_list, batch_first=True, padding_value=text_tokenizer.pad_token_id)
        attention_mask_next = (input_ids_next != text_tokenizer.pad_token_id).long()
        args.generation_kwargs_second = {
          'max_new_tokens': args.max_caption_len,  # ou ajustado ao teu limite total
          'temperature': 0.6,
          'top_p': 0.95,
          'top_k': 20,
          'min_p': 0,
          'do_sample': True,
          'eos_token_id': text_tokenizer.eos_token_id,
          'pad_token_id': text_tokenizer.eos_token_id
        }
        # 4. Segunda geração apenas para os que precisam
        second_output_sequences = model_lm.generate(
          **args.generation_kwargs_second,
          input_ids=input_ids_next,
          attention_mask=attention_mask_next
        )

      # 5. Reconstituir outputs na ordem correta
      current_batch_size = dec_input_with_prefix.input_ids.shape[0]
      final_outputs = [None] * current_batch_size

      for idx in no_continuation_indices:
          final_outputs[idx] = output_sequences[idx]

      if needs_continuation.any():
          for i, idx in enumerate(needs_continuation_indices):
              final_outputs[idx] = second_output_sequences[i]

      # Post processing of the result, removing the prefix from the generated caps
      len_prefix=dec_input_with_prefix.input_ids.size()[1]
      final_outputs = torch.nn.utils.rnn.pad_sequence(final_outputs, batch_first=True, padding_value=text_tokenizer.pad_token_id).to("cuda")
      output_sequences = final_outputs[:, len_prefix:]  #remove prefix from the generated caps

      # consider until separator
      # Converts tokenized text into human readable text
      #caps=text_tokenizer.batch_decode(output_sequences, skip_special_tokens=False)

      caps = text_tokenizer.batch_decode(
          output_sequences,
          skip_special_tokens=True,
          clean_up_tokenization_spaces=True
      )

      #for cap in caps:
      #  print("Full caption output:", repr(cap))

      if args.language == "caption_Korean":
          caps = [
              unicodedata.normalize("NFKC", c.encode("utf-8", "replace").decode("utf-8"))
              for c in caps
          ]
      #print("*********************************************")
      #print(f"Decoding input size: {dec_input_with_prefix.input_ids.size()}")
      #print(f"Decoding input device: {dec_input_with_prefix.input_ids.device}")
      #print("*********************************************")
      
      thinking_contents = []
      final_captions = []

      for cap in caps:

        think_start = cap.find("<think>")
        think_end = cap.find("</think>")
        
        if think_start != -1 and think_end != -1:
            thinking = cap[think_start + len("<think>"):think_end].strip()
            final_output = cap[think_end + len("</think>"):].strip()
        else:
            thinking = ""
            final_output = cap.strip()
        
        thinking_contents.append(thinking)
        final_captions.append(final_output)

      # Storing generated captions
      # Armazenar tanto as captions finais como o reasoning (<think>)
      for i in range(dec_input_with_prefix.input_ids.shape[0]):
        # Cada exemplo no batch corresponde ao index i
        caps_i = final_captions[i]
        think_i = thinking_contents[i]
        coco_i = cocos_id[i]
        print(caps_i)
        # Guardar captions finais
        generated_captions.update({coco_i: caps_i})
        
        # Guardar reasoning
        if 'generated_thinkings' not in locals():
            generated_thinkings = {}
        generated_thinkings.update({coco_i: think_i})
        
        # Guardar também os prompts caso continues a usar
        prompt_examples.update({coco_i: input_with_prefix[i]})
    #   break
    # print('cocos_id[i]', cocos_id[i])
    # print('f', f)
    # print('caps', caps)
    # print('output_sequences', output_sequences)
    # import sys; sys.exit(0)

      # caps=text_tokenizer.batch_decode(output_sequences, skip_special_tokens=True)    
      # generated_captions.update({cocos_id[i]: caps[beam_size*i: beam_size*i+beam_size] for i in range(dec_input_with_prefix.input_ids.shape[0])})   
  else:
    for i, data in enumerate(tqdm(data_loader, desc="Evaluate with beam size " + str(beam_size))):
      # few-shot learning prompt 
      input_with_prefix, cocos_id =data
      # if i%10==0:
      #     print("input_with_prefix",input_with_prefix)
      # print('input_with_prefix', input_with_prefix)
      # import sys; sys.exit(0)
      if i == 0:
          print("========== PROMPT EXAMPLE ==========")
          print(input_with_prefix[0])
          print("====================================")
          
      if i == 0:
        with open(os.path.join(args.log_dir, "prompt_example.txt"), "w", encoding="utf-8") as f:
            f.write(input_with_prefix[0])
      
      # , truncation=True ? # should do inside dataset to properly truncate
      # Convert prompt into LLM usable tokens
      dec_input_with_prefix = text_tokenizer(
          input_with_prefix,
          add_special_tokens=False,
          return_tensors='pt',
          max_length=3000,
          padding=True,
          truncation=True,
          return_attention_mask=True
      ).to("cuda")
      
      # Generation itself
      output_sequences = model_lm.generate(
          input_ids=dec_input_with_prefix.input_ids,
          attention_mask=dec_input_with_prefix.attention_mask,
          **args.generation_kwargs
      )

      # Post processing of the result, removing the prefix from the generated caps
      len_prefix=dec_input_with_prefix.input_ids.size()[1]
      output_sequences=output_sequences[:,len_prefix:]  #remove prefix from the generated caps

      # consider until separator
      # Converts tokenized text into human readable text
      #caps=text_tokenizer.batch_decode(output_sequences, skip_special_tokens=False)

      caps = text_tokenizer.batch_decode(
          output_sequences,
          skip_special_tokens=True,
          clean_up_tokenization_spaces=True
      )

      if args.language == "caption_Korean":
          caps = [
              unicodedata.normalize("NFKC", c.encode("utf-8", "replace").decode("utf-8"))
              for c in caps
          ]
      
      # Storing generated captions
      for i in range(dec_input_with_prefix.input_ids.shape[0]):
        # Collects the top beam size
        caps_i = caps[beam_size*i: beam_size*i+beam_size]
        f = [c.split(separator)[0].split(text_tokenizer.eos_token)[0] for c in caps_i]
        #print(f)
        generated_captions.update({cocos_id[i]: f})

        prompt_examples.update({cocos_id[i]: input_with_prefix[i]})

  print('Generations finished')
  end = time.time()
  
  # End of Generation

  args.caps_path = save_results(args, generated_captions)

  if 'Qwen' in args.llm_name:
    # Guardar reasoning/thinking_contents em JSON separado
    generated_thinkings_list = [
      {"image_id": int(image_id), "thinking_content": thinking}
      for image_id, thinking in generated_thinkings.items()
    ]
    thinkings_path = os.path.join(args.log_dir, "outputs", "thinkings.json")
    with open(thinkings_path, "w", encoding="utf-8") as f:
      json.dump(generated_thinkings_list, f, indent=2, ensure_ascii=False)

  ### rerank with clip again ###
  del model_lm # free mem?
  
  args.is_open_clip_model = utils.check_if_open_clip_model(args.visual_model) # bool
  tokenizer, model = utils.load_clip(args.visual_model)
  if args.precision == 'fp16':
    model = model.float()
  elif args.precision == 'bf16':
    model = model.bfloat16()
  model = torch.nn.DataParallel(model).cuda()

  # Reranking - basically evaluating the similarity between the generated captions and images in CLIP model, and using as the final output the 
  # caption with best similarity
  # The final output has the shape necessary to coco evaluation, while before it does not, so it is necessary to keep that in mind
  # CHANGE NEEDED - TURN RERANKING INTO ARG, IF NOT SELECTED, IT IS NECESSARY TO PUT THE FINAL OUTPUT ON THE DICTIONARY SHAPE TO COCO
  # test_dataset = torch.utils.data.Subset(test_dataset, list(range(20)))
  data_loader_clip = torch.utils.data.DataLoader(
      test_dataset, batch_size=args.batch_size, shuffle=False,
      num_workers=args.workers, pin_memory=False, sampler=test_sampler)
  all_image_features = get_clip_image_embeds(model, data_loader_clip, args)
  print('all_image_features.shape', all_image_features.shape)

  print('Rerank with clip - caps_path:', args.caps_path)
  caps_path=args.caps_path
  img_caps = json.load(open(caps_path)) 

  data_loader = torch.utils.data.DataLoader(
              f_data.ClipMultilingualDataset(all_image_features, tokenizer, img_caps),
              batch_size=1, shuffle=False, num_workers=0, pin_memory=False
  )

  new_captions=[]
  with torch.no_grad():
    for i, (coco_id,image_features, text, raw_captions) in enumerate(tqdm(data_loader)):
      if i%1000==0:
        print("i",i)

      text=text.squeeze(0).cuda(args.gpu, non_blocking=True)
      text_features = model.module.encode_text(text)
      text_features /= text_features.norm(dim=-1, keepdim=True)

      image_features=image_features.cuda(args.gpu, non_blocking=True)
      image_features /= image_features.norm(dim=-1, keepdim=True)

      text_probs = (100.0 * image_features @ text_features.T).softmax(dim=-1)
      best_cap_index= text_probs.argmax().item()
      # coco_id = i
      new_captions.append({"image_id": int(coco_id), "caption": raw_captions[best_cap_index][0]})

  new_path= "/".join(caps_path.split("/")[:-1])+"/rerank_"+caps_path.split("/")[-1]
  json.dump(new_captions, open(new_path, "w"), ensure_ascii=False, indent=2)
  p=os.path.join(os.path.dirname(args.caps_path), 'prompt_examples.json')
  # json.dump(prompt_examples, open(p, "w"), ensure_ascii=False, indent=2)

  #print

def dict_metrics_to_pandas(d):
    wrapped_dict = {key: [round(value,3)] for key, value in d.items()}
    return pd.DataFrame(wrapped_dict, index=[0])

@torch.no_grad()
def get_clip_image_embeds(model, data_loader, args):
  model.eval()
  image_embeds = []
  for image, img_id in tqdm(data_loader, desc='clip image embeds for rerank'):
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

  image_embeds = torch.cat(image_embeds, dim=0)
  return image_embeds

@torch.no_grad()
def evaluation(model, data_loader, train_dataset, tokenizer, args):
    # test
    model.eval()

    # metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Evaluation:'

    print('Computing features for evaluation...')
    start_time = time.time()

    texts = train_dataset.text # Text from train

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
        text_embeds.append(text_output)

    text_embeds = torch.cat(text_embeds, dim=0)

    image_feats = []
    image_embeds = []
    for image, img_id in data_loader:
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
        image_embeds.append(image_embed)

    image_embeds = torch.cat(image_embeds, dim=0)

    sims_matrix = image_embeds @ text_embeds.t()
    score_matrix_i2t = sims_matrix
    
    return score_matrix_i2t.cpu(), image_embeds.cpu().float().numpy()

def save_results(args,generated_captions, split='test'):
    name = args.dataset[0] + "_" + str(args.k) + "_in_context" + str(args.in_context) + "_"+ split + ".beam_" + str(args.beam_size)
    
    outputs_dir = os.path.join(args.log_dir, "outputs")
    if not os.path.exists(outputs_dir):
        os.makedirs(outputs_dir)

    # Save results file with top caption for each image :
    # (JSON file of image -> caption output by the model)
    results = []
    for i, (coco_id, top_k_captions) in enumerate(generated_captions.items()):
      if 'Qwen' in args.llm_name:
        caption = top_k_captions
        results.append({"image_id": int(coco_id), "caption": caption})
      else:
        caption = top_k_captions[0]
        # coco_id = i
        results.append({"image_id": int(coco_id), "caption": caption})
    
    results_output_file_name = os.path.join(outputs_dir, name + ".json")
    json.dump(results, open(results_output_file_name, "w"), ensure_ascii=False)

    # Save results file with all generated captions for each image:
    # JSON file of image -> top-k captions output by the model. Used for reranking after
    results = []
    for i, (coco_id, top_k_captions) in enumerate(generated_captions.items()):
        captions = top_k_captions 
        # coco_id = i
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


import itertools

def build_prompt_plan_from_support(args, test_image_ids, test_image_names):
    support_data = json.load(open(args.support_caps, 'r'))
    retrieved_input_data = json.load(open(args.retrieved_info, 'r'))
    reranked_data = json.load(open(args.reranked_few_shot_info, 'r')) if args.pagerank else {}

    prompt_plan = {}
    k = args.k
    N = args.N

    def combinations_priority(n, k):
        # Generates combinations in "sliding window then next" order:
        # [0,1,2], [0,1,3], ..., [0,1,n-1], [0,2,3], ..., [n-k, ..., n-1]
        # This is the order of itertools.combinations(range(n), k)
        # Now, filter so that only comb where comb[-1] <= comb[0] + 5 are allowed.
        return (comb for comb in itertools.combinations(range(n), k) if comb[-1] <= comb[0] + 5)

    for idx, image_id in tqdm(enumerate(test_image_ids)):
        input_id = test_image_names[idx]
        similar_ids = retrieved_input_data[input_id]["images"]["top_10"]
        retrieved_caps_full = retrieved_input_data[input_id]["captions"]["retrieved"]
        best_similars = []
        best_input_retrieved = None
        best_comb = None
        n_caps = len(retrieved_caps_full)
        for comb in combinations_priority(n_caps, k):
            input_retrieved = [retrieved_caps_full[i] for i in comb]
            used_captions = set(input_retrieved)
            gold_candidates = []
            # Step 1: try to find one unique gold per image (no retrieved filter yet)
            for sim_id in similar_ids:
                if sim_id not in support_data:
                    continue
                sim_data = support_data[sim_id]
                gold_pool = sim_data.get("sorted_gt_captions", [])
                # Determine the correct order for gold captions
                if args.pagerank:
                    gold_caption_orders = reranked_data.get(input_id, {}).get("gold_caption_orders", {}).get(sim_id, None)
                    if gold_caption_orders is not None:
                        indices = gold_caption_orders
                    else:
                        indices = list(range(len(gold_pool)))
                else:
                    indices = list(range(len(gold_pool)))
                for idx_gold in indices:
                    if idx_gold < len(gold_pool):
                        g = gold_pool[idx_gold]
                        if g not in used_captions and all(g != gold for _, gold in gold_candidates):
                            gold_candidates.append((sim_id, g))
                            break
            # Step 2: try to add only images with enough gold + retrieved
            final_similars = []
            used_captions_window = set(used_captions)
            for i, (sim_id, gold) in enumerate(gold_candidates):
                sim_data = support_data[sim_id]
                top10 = sim_data.get("top_10", [])
                # Use reranked order if pagerank, otherwise fallback to sequential
                if args.pagerank:
                    reranked = reranked_data.get(input_id, {}).get("retrieved_caption_orders", {}).get(sim_id, None)
                    if reranked is None:
                        reranked = list(range(len(top10)))
                else:
                    reranked = list(range(len(top10)))
                # Build gold_mask correctly
                gold_mask = set(g for _, g in final_similars)
                gold_mask.add(gold)
                count = len(gold_mask)
                for j in range(i + 1, len(gold_candidates)):
                    _, future_gold = gold_candidates[j]
                    if future_gold not in gold_mask:
                        gold_mask.add(future_gold)
                        count += 1
                    if count >= N:
                        break
                # Check if there are k valid retrieved captions
                retrieved = []
                for idx_r in reranked:
                    if idx_r < len(top10):
                        cap = top10[idx_r]
                        if cap not in used_captions_window and cap not in gold_mask:
                            retrieved.append(cap)
                    if len(retrieved) == k:
                        break
                if len(retrieved) < k:
                    continue
                # Accept if passed both criteria
                final_similars.append((sim_id, gold))
                used_captions_window.add(gold)
                used_captions_window.update(retrieved)
                if len(final_similars) == N:
                    break
            # Save the window with the most unique valid examples so far
            if len(final_similars) > len(best_similars):
                best_similars = final_similars.copy()
                best_input_retrieved = input_retrieved
                best_comb = comb
            if len(best_similars) == N:
                break
        if best_similars:
            prompt_plan[input_id] = {
                "input_retrieved": best_input_retrieved,
                "similar_images": []
            }
            used_captions_window = set(best_input_retrieved)
            for sim_id, gold in best_similars:
                sim_data = support_data[sim_id]
                top10 = sim_data.get("top_10", [])
                if args.pagerank:
                    reranked = reranked_data.get(input_id, {}).get("retrieved_caption_orders", {}).get(sim_id, None)
                    if reranked is None:
                        reranked = list(range(len(top10)))
                else:
                    reranked = list(range(len(top10)))
                gold_mask = set(g for _, g in best_similars)
                gold_mask.add(gold)
                retrieved = []
                for idx_r in reranked:
                    if idx_r < len(top10):
                        cap = top10[idx_r]
                        if cap not in used_captions_window and cap not in gold_mask:
                            retrieved.append(cap)
                    if len(retrieved) == k:
                        break
                prompt_plan[input_id]["similar_images"].append({
                    "id": sim_id,
                    "retrieved": retrieved,
                    "gold": gold
                })
                used_captions_window.add(gold)
                used_captions_window.update(retrieved)
        # ==== Add land_coverage_labels and land_usage_labels if use_classification is active ====
        if args.use_classification and input_id in prompt_plan:
            classification_info = retrieved_input_data[input_id].get("classification", {})
            land_coverage_labels = classification_info.get("top_coverage_labels", [])[:args.k_coverage]
            land_usage_labels = classification_info.get("top_usage_labels", [])[:args.k_usage]
            prompt_plan[input_id]["top_land_coverage"] = land_coverage_labels
            prompt_plan[input_id]["top_land_usage"] = land_usage_labels

    # Salvar o ficheiro
    output_dir = os.path.join(args.log_dir, "outputs")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "prompt_plan.json")
    with open(output_path, "w") as f:
        json.dump(prompt_plan, f, indent=2, ensure_ascii=False)
    print(f"Saved prompt plan to {output_path}")
    return output_path



if __name__ == '__main__':
  main(sys.argv[1:])