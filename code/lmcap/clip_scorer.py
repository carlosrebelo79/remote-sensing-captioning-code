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
  
  # parser.add_argument('--not_repeated', action='store_true', default=False, help="When retrieving captions, force no repetitions if True.")
  parser.add_argument('--ds_dir', default=None, type=str, help='where to store things.')
  parser.add_argument('--scores_path', default=None, type=str, help='load a previous scores path.')

  parser.add_argument('--vl_model', default=False, action='store_true', help="If true, we are using VL Models.")
  parser.add_argument("--results_fn", help="Path to JSON file of image -> caption output by the model.")
  parser.add_argument('--references_json', type=str, default=None,
                    help='Path to COCO-style JSON with test split ground-truth captions (contains "annotations").')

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

@torch.no_grad()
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

    test_image_embeds = []
    test_image_names = []
    test_image_ids_flat = []

    for i, (image, img_id) in enumerate(tqdm(test_loader)):
        if 'jina' in args.visual_model.lower():
            # Jina espera lista de PIL images e task explícito
            image_embed = model.module.encode_image(images=image, task="retrieval")
            image_embed = torch.stack(image_embed)
        elif 'siglip' in args.visual_model.lower():
            # Garantir que é lista de PIL.Image
            inputs = tokenizer(images=image, return_tensors="pt").to("cuda")
            image_embed = model.module.get_image_features(**inputs)
        elif args.is_open_clip_model:
            image = image.to("cuda")
            image_embed = model.module.encode_image(image)
        else:
            image = image.to("cuda")
            image_embed = model.module.get_image_features(image)
        image_embed /= image_embed.norm(dim=-1, keepdim=True)
        test_image_embeds.append(image_embed.detach().cpu())
        # Guardar ids numéricos vindos do DataLoader (achatado por batch)
        for b in range(len(img_id)):
            test_image_ids_flat.append(int(img_id[b]))

        # Recuperar nome formatado da imagem
        for b in range(len(img_id)):
            img_idx = i * test_loader.batch_size + b
            img_name = get_image(test_dataset, img_idx, args, False)
            test_image_names.append(img_name)

    all_test_embeds = torch.cat(test_image_embeds, dim=0)
    test_image_name_to_embed = {
        name: all_test_embeds[i].to("cuda") for i, name in enumerate(test_image_names)
    }

    # === (Novo) Carregar referências COCO e preparar embeddings por image_id ===
    ref_caps_by_imgid = {}
    ref_embeds_by_imgid = {}
    if args.references_json is not None:
        if not os.path.isfile(args.references_json):
            raise FileNotFoundError(f"references_json not found: {args.references_json}")
        with open(args.references_json, 'r') as rf:
            ref_data = json.load(rf)
        # COCO-style: {"annotations": [{"image_id": int, "caption": str, ...}, ...]}
        annotations = ref_data.get('annotations', [])
        for ann in annotations:
            imgid = int(ann.get('image_id'))
            cap = ann.get('caption', '') or ''
            ref_caps_by_imgid.setdefault(imgid, []).append(cap)

        # Obter embeddings das referências (mesma metodologia de texto já usada)
        from tqdm import tqdm as _tqdm  # caso tqdm já importado, só garante alias local
        for imgid, caps in _tqdm(ref_caps_by_imgid.items(), desc="Encoding reference captions", unit="img"):
            if 'siglip' in args.visual_model.lower():
                inputs = tokenizer(text=caps, padding=True, truncation=True, max_length=64, return_tensors="pt").to("cuda")
                te = model.module.get_text_features(**inputs)
            else:
                kwargs = dict(return_tensors="pt", padding=True, truncation=True)
                if hasattr(args, "max_len") and args.max_len:
                    kwargs["max_length"] = args.max_len
                inputs = tokenizer(text=caps, **kwargs).to("cuda")
                if hasattr(model.module, "get_text_features"):
                    te = model.module.get_text_features(**inputs)
                else:
                    te = model.module.encode_text(**inputs)
            te = te / te.norm(dim=-1, keepdim=True)
            ref_embeds_by_imgid[imgid] = te.detach().cpu()   # Tensor [K, D]

    with open(args.results_fn, "r") as f:
        results_arr = json.load(f)

    text_embeds_list = []
    gen_image_ids = []

    for item in tqdm(results_arr, desc="Encoding texts", unit="text"):
        # Escolhe o campo de texto (ordem de preferência); fallback para str(item)
        text = ((item.get("caption"))
            if isinstance(item, dict) else str(item)
        )
        text = "" if text is None else text

        # Tentar obter image_id do item de resultados; se não existir, alinhar pelo índice mais tarde
        item_imgid = None
        if isinstance(item, dict) and ("image_id" in item):
            try:
                item_imgid = int(item.get("image_id"))
            except Exception:
                item_imgid = None
        gen_image_ids.append(item_imgid)

        if 'siglip' in args.visual_model.lower():
            # SigLIP (HF): tokenizer(text=...) -> get_text_features
            inputs = tokenizer(text=text, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to("cuda")
            te = model.module.get_text_features(**inputs)   # [1, D]
           # [1, D]
        else:
            # Default CLIP-like (HF)
            kwargs = dict(return_tensors="pt", padding=True, truncation=True)
            if hasattr(args, "max_len") and args.max_len:
                kwargs["max_length"] = args.max_len
            inputs = tokenizer(text=[text], **kwargs).to("cuda")
            if hasattr(model.module, "get_text_features"):
                te = model.module.get_text_features(**inputs)
            else:
                te = model.module.encode_text(**inputs)     # alguns modelos usam encode_text

        # L2 normalização e guardar em CPU mantendo a ordem
        te = te / te.norm(dim=-1, keepdim=True)
        text_embeds_list.append(te.detach().cpu())

    # Tensor final (N × D) na MESMA ordem do ficheiro
    texts_embeddings = torch.cat(text_embeds_list, dim=0)

    # === Cosine por par (texto_i ↔ imagem_i) e RefCLIPScore ===
    n_img = all_test_embeds.shape[0]
    n_txt = texts_embeddings.shape[0]
    n = min(n_img, n_txt)
    if n_img != n_txt:
        print(f"[WARN] nº diferente de embeddings: {n_img} imagens vs {n_txt} textos — uso os primeiros {n} pares.")

    clip_scores = []           # 2.5 * cos(text_i, image_i)
    refclip_scores = []        # harm_mean( 2.5*cos(t,i),  max_j cos(t, ref_j) )

    for i in tqdm(range(n)):
        text_embed = texts_embeddings[i].to("cuda")
        image_embed = all_test_embeds[i].to("cuda")

        # cos entre geração e imagem (ambos L2-normalizados); truncar negativos a 0 e depois *2.5
        sim_img_cap = (text_embed @ image_embed.unsqueeze(1)).item()
        sim_img_cap = max(0.0, sim_img_cap)
        clip_score = sim_img_cap * 2.5
        clip_scores.append(clip_score)

        # Similaridade com referências: usar image_id do próprio item, se existir; caso contrário, alinhar por índice com o DataLoader
        imgid_for_i = gen_image_ids[i] if (i < len(gen_image_ids) and gen_image_ids[i] is not None) else (int(test_image_ids_flat[i]) if i < len(test_image_ids_flat) else None)

        if (args.references_json is not None) and (imgid_for_i is not None) and (imgid_for_i in ref_embeds_by_imgid):
            ref_te = ref_embeds_by_imgid[imgid_for_i].to("cuda")        # [K, D]
            # cos entre geração e cada referência → tomar máximo
            sim_t_ref_all = (text_embed.unsqueeze(0) @ ref_te.T).squeeze(0)  # [K]
            max_sim_t_ref = max(0.0, float(sim_t_ref_all.max().item()))

        else:
            print("FALBACK")
            max_sim_t_ref = 0.0  # fallback se não houver referência disponível

        # RefCLIPScore = média harmónica entre (2.5 * sim_img_cap) e (sim_text_ref_max)
        refclip = harmonic_mean(clip_score, max_sim_t_ref)
        #print(refclip)
        refclip_scores.append(refclip)

    mean_clip = float(np.mean(clip_scores)) if clip_scores else 0.0
    mean_refclip = float(np.mean(refclip_scores)) if refclip_scores else 0.0

    print(f"Mean cosine similarity (aligned pairs, n={n}): {np.mean([s/2.5 for s in clip_scores]) if clip_scores else 0.0:.4f}")
    # Linhas explícitas de métricas para parsers a jusante
    #print(f"CLIP Score: {mean_clip:.6f}")
    print(f"RefCLIP Score: {mean_refclip:.6f}")

    


def cumsum(sequence):
        r, s = [], 0
        for e in sequence:
            l = len(e)
            r.append(l + s)
            s += l
        return r

def harmonic_mean(a: float, b: float, eps: float = 1e-8) -> float:
    """Return the harmonic mean of two scalars with a small epsilon for stability."""
    return (2.0 * a * b) / (a + b + eps)

import bisect

def get_image(dataset, idx, args, with_ds_name_prefix=True):
    if hasattr(dataset, "datasets"):  # caso de ConcatDataset
        cumulative_sizes = cumsum(dataset.datasets)
        dataset_idx = bisect.bisect_right(cumulative_sizes, idx)
        sample_idx = idx if dataset_idx == 0 else idx - cumulative_sizes[dataset_idx - 1]
        img_name = dataset.datasets[dataset_idx].image[sample_idx]
        if with_ds_name_prefix:
            return f"{args.datastore_multiple_datasets[dataset_idx]}_{img_name}"
        return img_name
    else:  # caso de dataset simples como retrieval_eval
        img_name = dataset.image[idx]
        if with_ds_name_prefix:
            return f"{args.dataset_test_original}_{img_name}"
        return img_name
    
if __name__ == '__main__':
  main(sys.argv[1:])