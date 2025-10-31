from enum import Enum
import subprocess
import sys
import shutil
import torch
import torch.distributed as dist
from torchvision.transforms import functional as F
from torchvision import transforms as T
from transformers import AutoFeatureExtractor, CLIPImageProcessor, ViTMAEModel, AutoImageProcessor
import torch.nn as nn
from torch import Tensor
from PIL import Image, ImageDraw, ImageFont, ImageOps
import requests
from io import BytesIO

import random
import numpy as np
import open_clip
from transformers import CLIPModel, CLIPTokenizer
from transformers import SiglipProcessor, SiglipModel, Siglip2Processor, Siglip2Model, AutoModel, AutoProcessor
import os
# from dino.dino_utils import filter_CLIP_keys_from_DINOWrapper
# from fromage.openclip_utils import OpenCLIPVisionEncoderWrapper

IMAGE_TOKEN_INDEX = -200
IGNORE_INDEX = -100

from torchvision.transforms import (
    # added for image augmentation
    ToPILImage,
    RandomCrop,
    ColorJitter,
    RandomHorizontalFlip,
    RandomVerticalFlip,
    RandomResizedCrop,
    ToTensor,
    # /added for image augmentation
    CenterCrop, 
    ConvertImageDtype, 
    Normalize, 
    Resize,
    Compose
)
from torchvision.transforms.functional import InterpolationMode

def dump_git_status(out_file=sys.stdout, exclude_file_patterns=['*.ipynb', '*.th', '*.sh', '*.txt', '*.json']):
  """Logs git status to stdout."""
  subprocess.call('git rev-parse HEAD', shell=True, stdout=out_file)
  subprocess.call('echo', shell=True, stdout=out_file)
  exclude_string = ''
  subprocess.call('git --no-pager diff -- . {}'.format(exclude_string), shell=True, stdout=out_file)


def get_image_from_url(url: str):
    response = requests.get(url)
    img = Image.open(BytesIO(response.content))
    img = img.resize((224, 224))
    img = img.convert('RGB')
    return img

def get_image_from_path(path: str):
    img = Image.open(path)
    img = img.resize((224, 224))
    img = img.convert('RGB')
    return img

def truncate_caption(caption: str) -> str:
  """Truncate captions at periods and newlines."""
  caption = caption.strip('\n')
  trunc_index = caption.find('\n') + 1
  if trunc_index <= 0:
      trunc_index = caption.find('.') + 1
  if trunc_index > 0:
    caption = caption[:trunc_index]
  return caption


def pad_to_size(x, size=256):
  delta_w = size - x.size[0]
  delta_h = size - x.size[1]
  padding = (
    delta_w // 2,
    delta_h // 2,
    delta_w - (delta_w // 2),
    delta_h - (delta_h // 2),
  )
  new_im = ImageOps.expand(x, padding)
  return new_im


class RandCropResize(object):

  """
  Randomly crops, then randomly resizes, then randomly crops again, an image. Mirroring the augmentations from https://arxiv.org/abs/2102.12092
  """

  def __init__(self, target_size):
    self.target_size = target_size

  def __call__(self, img):
    img = pad_to_size(img, self.target_size)
    d_min = min(img.size)
    img = T.RandomCrop(size=d_min)(img)
    t_min = min(d_min, round(9 / 8 * self.target_size))
    t_max = min(d_min, round(12 / 8 * self.target_size))
    t = random.randint(t_min, t_max + 1)
    img = T.Resize(t)(img)
    if min(img.size) < 256:
      img = T.Resize(256)(img)
    return T.RandomCrop(size=self.target_size)(img)


class SquarePad(object):
  """Pads image to square.
  From https://discuss.pytorch.org/t/how-to-resize-and-pad-in-a-torchvision-transforms-compose/71850/9
  """
  def __call__(self, image):
    max_wh = max(image.size)
    p_left, p_top = [(max_wh - s) // 2 for s in image.size]
    p_right, p_bottom = [max_wh - (s+pad) for s, pad in zip(image.size, [p_left, p_top])]
    padding = (p_left, p_top, p_right, p_bottom)
    return F.pad(image, padding, 0, 'constant')


def create_image_of_text(text: str, width: int = 224, nrows: int = 2, color=(255, 255, 255), font=None) -> torch.Tensor:
  """Creates a (3, nrows * 14, width) image of text.

  Returns:
    cap_img: (3, 14 * nrows, width) image of wrapped text.
  """
  height = 12
  padding = 5
  effective_width = width - 2 * padding
  # Create a black image to draw text on.
  cap_img = Image.new('RGB', (effective_width * nrows, height), color = (0, 0, 0))
  draw = ImageDraw.Draw(cap_img)
  draw.text((0, 0), text, color, font=font or ImageFont.load_default())
  cap_img = F.convert_image_dtype(F.pil_to_tensor(cap_img), torch.float32)  # (3, height, W * nrows)
  cap_img = torch.split(cap_img, effective_width, dim=-1)  # List of nrow elements of shape (3, height, W)
  cap_img = torch.cat(cap_img, dim=1)  # (3, height * nrows, W)
  # Add zero padding.
  cap_img = torch.nn.functional.pad(cap_img, [padding, padding, 0, padding])
  return cap_img


def get_feature_extractor_for_model(model_name: str, image_size: int = 224, train: bool = True, is_open_clip_model=False):
  # print(f'Using HuggingFace AutoFeatureExtractor for {model_name}.')
  #feature_extractor = AutoFeatureExtractor.from_pretrained(model_name) # removing this due to huggingface warning
  if 'siglip' in model_name.lower():
    print(f'Using HuggingFace AutoProcessor for SigLIP model: {model_name}')
    processor = AutoProcessor.from_pretrained(model_name)
    return processor.image_processor
  
  if 'jina' in model_name.lower():
    return None
  
  # Use the same settings for processing images independently of the visual encoder
  if 'vit-mae' in model_name:
    print(f'Using HuggingFace AutoFeatureExtractor for {model_name}')
    return AutoImageProcessor.from_pretrained(model_name)
  
  if 'RemoteCLIP' in model_name: # I think i could use any processor here; using this one just in case.
    backbone_name = model_name.split('RemoteCLIP-')[1]
    _, _, preprocess = open_clip.create_model_and_transforms(backbone_name)
    return preprocess
  
  if 'GeoRSCLIP' in model_name: # I think i could use any processor here; using this one just in case.
    backbone_name = model_name.split('GeoRSCLIP-')[1]
    _, _, preprocess = open_clip.create_model_and_transforms(backbone_name)
    return preprocess

  if 'hf-hub:' in model_name:
    print('getting hf hub image processor')
    _, _, preprocess = open_clip.create_model_and_transforms(model_name)
    return preprocess

  if is_open_clip_model:
    info = model_name.split("/")
    print('Using open_clip preprocessor', info[0], info[1])
    _, _, preprocess = open_clip.create_model_and_transforms(info[0], info[1])
    return preprocess
  
  model_name = "openai/clip-vit-large-patch14" #"flax-community/clip-rsicd-v2" #"openai/clip-vit-base-patch32" #'openai/clip-vit-large-patch14'
  print(f'Using HuggingFace CLIPImageProcessor for {model_name}.')
  feature_extractor = CLIPImageProcessor.from_pretrained(model_name)
  return feature_extractor


def get_pixel_values_for_model(feature_extractor, img, is_open_clip_model=False):
  if is_open_clip_model:
    return feature_extractor(img) # already (3, H, W)
  else:
    pixel_values = feature_extractor(
      img.convert('RGB'),
      return_tensors="pt").pixel_values[0, ...]  # (3, H, W)
    return pixel_values


def save_checkpoint(state, is_best, filename='checkpoint'):
  torch.save(state, filename + '.pth.tar')
  if is_best:
    print('Saving best checkpoint')
    shutil.copyfile(filename + '.pth.tar', filename + '_best.pth.tar')

def check_if_open_clip_model(visual_model):
  if 'RemoteCLIP' in visual_model or 'GeoRSCLIP' in visual_model or 'hf-hub:' in visual_model:
    return True
    
  is_open_clip_model = False
  for info in open_clip.list_pretrained():
        name = "/".join(info)
        if visual_model == name:
            is_open_clip_model = True
            break
  return is_open_clip_model

def load_vision_model_weights(model, vm_weights_dir):
  if 'dino' in vm_weights_dir:
    # print('Loading VM weights with DINO.', filter_CLIP_keys_from_DINOWrapper, vm_weights_dir)
    # return filter_CLIP_keys_from_DINOWrapper(model, torch.load(vm_weights_dir)['student'])
    print('Load this by the hf hub repository')
  else:
    vm_dict = model.visual_model.state_dict()
    ckpt_vm = torch.load(vm_weights_dir)['state_dict']
    pretrained_dict = ckpt_vm
    # filter out keys that are not useed in the vision part of CLIP

    # 1. filter out unnecessary keys
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in vm_dict}
    # 2. overwrite entries in the existing state dict
    vm_dict.update(pretrained_dict) 
    # 3. load the new state dict
    print('Loaded VM weights from', vm_weights_dir)
    return vm_dict
  

REMOTE_CLIP_PATHS = {
  'RN50': '~/.cache/huggingface/hub/models--chendelong--RemoteCLIP/snapshots/bf1d8a3ccf2ddbf7c875705e46373bfe542bce38/RemoteCLIP-RN50.pt',
  'ViT-B-32': '~/.cache/huggingface/hub/models--chendelong--RemoteCLIP/snapshots/bf1d8a3ccf2ddbf7c875705e46373bfe542bce38/RemoteCLIP-ViT-B-32.pt',
  'ViT-L-14': '~/.cache/huggingface/hub/models--chendelong--RemoteCLIP/snapshots/bf1d8a3ccf2ddbf7c875705e46373bfe542bce38/RemoteCLIP-ViT-L-14.pt',
}

GEORSCLIP_RS5M_PATH = {
  'ViT-B-32': "/user/home/j.silva/.cache/huggingface/hub/models--Zilun--GeoRSCLIP/snapshots/0b7b13838d11b8ab43ca72706fd03d5177e3ffa9/ckpt/RS5M_ViT-B-32.pt",
  'ViT-L-14': "/user/home/j.silva/.cache/huggingface/hub/models--Zilun--GeoRSCLIP/snapshots/0b7b13838d11b8ab43ca72706fd03d5177e3ffa9/ckpt/RS5M_ViT-L-14.pt"
}

# def get_OpenCLIPVisionEncoder(model_name, args):
#   output_hidden_states = args.num_CLS_tokens > 1
#   return OpenCLIPVisionEncoderWrapper(model_name, 
#                                args.vm_weights_dir, 
#                                before_proj=True, 
#                                output_hidden_states=output_hidden_states,
#                                num_CLS_tokens=args.num_CLS_tokens)

# get full model and tokenizer
def get_RemoteCLIP_and_tokenizer(model_name):
  backbone_name = model_name.split('RemoteCLIP-')[1]
  model, _, _ = open_clip.create_model_and_transforms(backbone_name)
  path = REMOTE_CLIP_PATHS[backbone_name]
  ckpt = torch.load(os.path.expanduser(path), map_location="cpu")
  model.load_state_dict(ckpt)

  tokenizer = open_clip.get_tokenizer(backbone_name)

  return model, tokenizer

def get_GeoRSCLIP_and_tokenizer(model_name):
  backbone_name = model_name.split('GeoRSCLIP-')[1]
  model, _, _ = open_clip.create_model_and_transforms(backbone_name)
  path = GEORSCLIP_RS5M_PATH[backbone_name]
  ckpt = torch.load(os.path.expanduser(path), map_location="cpu")
  model.load_state_dict(ckpt)

  tokenizer = open_clip.get_tokenizer(backbone_name)

  return model, tokenizer

# Function that loads the model and tokenizer taking into account if it is OpenCLIP of HF CLIP
def load_clip(visual_model, return_processor=False):
  is_open_clip_model = check_if_open_clip_model(visual_model)

  # SIGLIP (Hugging Face)
  if 'siglip' in visual_model.lower():
    print('🔵 Loading SigLIP model from Hugging Face:', visual_model)
    model = AutoModel.from_pretrained(visual_model)

    # Caminho do checkpoint fine-tuned
    ckpt_path = "/cfs/home/u035904/remote-sensing-project/google-siglip2-large-patch16-256-NWPU_UCM_Sydney_RSICD_RSITMD.pth.tar"
    
    print(f'✅ Custom checkpoint encontrado em {ckpt_path}')
    checkpoint = torch.load(ckpt_path, map_location='cpu')

    # Extrair o state_dict
    state_dict = checkpoint.get('state_dict', checkpoint)

    # Limpar prefixos tipo "module." se necessário
    cleaned_state_dict = {
        k.replace("module.", ""): v for k, v in state_dict.items()
        if k.replace("module.", "") in model.state_dict()
    }

    missing_keys, unexpected_keys = model.load_state_dict(cleaned_state_dict, strict=False)
    print(f"🔍 Pesos carregados. Missing keys: {len(missing_keys)} | Unexpected keys: {len(unexpected_keys)}")

    tokenizer = None  # SigLIP usa processor
    processor = AutoProcessor.from_pretrained(visual_model)
    return model, processor
  
  if 'jina' in visual_model.lower():
    print('🔵 Loading Jina Embeddings model:', visual_model)
    model = AutoModel.from_pretrained(visual_model, trust_remote_code=True,torch_dtype=torch.float16)
    tokenizer = None
    processor = None
    return (model, processor) if return_processor else (model, tokenizer)
  
  # Just gets model, no tokenizer
  if 'hf-hub:' in visual_model:
    print('openclip from hf hub repo', visual_model)
    model, preprocess = open_clip.create_model_from_pretrained(visual_model)
    tokenizer = open_clip.get_tokenizer(visual_model)
    
  elif 'RemoteCLIP' in visual_model:
      print('Loading RemoteCLIP')
      model, tokenizer = get_RemoteCLIP_and_tokenizer(visual_model)
    
  elif 'GeoRSCLIP' in visual_model:
    print('Loading GeoRSCLIP')
    model, tokenizer = get_GeoRSCLIP_and_tokenizer(visual_model)
  
  elif is_open_clip_model: #open clip
    info = visual_model.split("/")
    model, _, _ = open_clip.create_model_and_transforms(info[0], pretrained=info[1], output_dict=True)
    tokenizer = open_clip.get_tokenizer(info[0])

  else: # clipmodel -> assumes it is from HF CLIP
    model = CLIPModel.from_pretrained(visual_model, attn_implementation="eager")
    tokenizer = CLIPTokenizer.from_pretrained(visual_model)
  
  if return_processor:
    processor = get_feature_extractor_for_model(visual_model, is_open_clip_model=is_open_clip_model)
    return model, tokenizer, processor

  return model, tokenizer

def remove_language_part_CLIP(model):
  print("Removing the language encoder part of the CLIP model.")
  
  if isinstance(model, open_clip.model.CLIP):
    # transformer, text_projection, positional_embedding, token_embedding
  # params, requires_grad, grad, params
  # clip openai also has this as well 
    model.transformer = None
    model.text_projection = None
    model.positional_embedding = None
    model.token_embedding = None
  elif isinstance(model, open_clip.model.CustomTextCLIP):
    model.text = None
  elif isinstance(model, CLIPModel):
    model.text_model = None
    model.text_projection = None
  else:
    raise NotImplementedError('not implemented for:', type(model))

  return model

def obtain_shared_embed_dim(model):
  if isinstance(model, open_clip.model.CLIP) or isinstance(model, open_clip.model.CustomTextCLIP):
    return model.visual.proj.shape[1]
  elif isinstance(model, CLIPModel):
    return  model.config.projection_dim

class ViTMAEVisionEncoder(nn.Module):

  def __init__(self, model_name, global_pool=False):
    super().__init__()
    self.model = ViTMAEModel.from_pretrained(model_name)
    self.config = self.model.config
    #self.norm_layer = nn.LayerNorm(self.model.config.hidden_size, eps=self.model.layernorm.eps)
    self.global_pool = global_pool

  def forward(self,
        pixel_values = None,
        noise = None,
        head_mask = None,
        output_attentions = None,
        output_hidden_states = None,
        return_dict = None):
    
    x = self.model(pixel_values, 
                   noise=noise, 
                   head_mask=head_mask, 
                   output_attentions=output_attentions, 
                   output_hidden_states=output_hidden_states, 
                   return_dict=return_dict).last_hidden_state

    if self.global_pool:
      x = x[:, 1:, :].mean(dim=1)  # global pool without cls token
      #x = self.norm_layer(x)
    else:
      x = x[:, 0]
    
    return x

  

def accuracy(output, target, padding, topk=(1,)):
  """Computes the accuracy over the k top predictions for the specified values of k"""
  with torch.no_grad():
    maxk = max(topk)
    if output.shape[-1] < maxk:
      print(f"[WARNING] Less than {maxk} predictions available. Using {output.shape[-1]} for topk.")

    maxk = min(maxk, output.shape[-1])
    batch_size = target.size(0)

    # Take topk along the last dimension.
    _, pred = output.topk(maxk, -1, True, True)  # (N, T, topk)

    mask = (target != padding).type(target.dtype)
    target_expand = target[..., None].expand_as(pred)
    correct = pred.eq(target_expand)
    correct = correct * mask[..., None].expand_as(correct)

    res = []
    for k in topk:
      correct_k = correct[..., :k].reshape(-1).float().sum(0, keepdim=True)
      res.append(correct_k.mul_(100.0 / mask.sum()))
    return res


def get_params_count(model, max_name_len: int = 60):
  params = [(name[:max_name_len], p.numel(), str(tuple(p.shape)), p.requires_grad) for name, p in model.named_parameters()]
  total_trainable_params = sum([x[1] for x in params if x[-1]])
  total_nontrainable_params = sum([x[1] for x in params if not x[-1]])
  return params, total_trainable_params, total_nontrainable_params


def get_params_count_str(model, max_name_len: int = 60):
  padding = 70  # Hardcoded depending on desired amount of padding and separators.
  params, total_trainable_params, total_nontrainable_params = get_params_count(model, max_name_len)
  param_counts_text = ''
  param_counts_text += '=' * (max_name_len + padding) + '\n'
  param_counts_text += f'| {"Module":<{max_name_len}} | {"Trainable":<10} | {"Shape":>15} | {"Param Count":>12} |\n'
  param_counts_text += '-' * (max_name_len + padding) + '\n'
  for name, param_count, shape, trainable in params:
    param_counts_text += f'| {name:<{max_name_len}} | {"True" if trainable else "False":<10} | {shape:>15} | {param_count:>12,} |\n'
  param_counts_text += '-' * (max_name_len + padding) + '\n'
  param_counts_text += f'| {"Total trainable params":<{max_name_len}} | {"":<10} | {"":<15} | {total_trainable_params:>12,} |\n'
  param_counts_text += f'| {"Total non-trainable params":<{max_name_len}} | {"":<10} | {"":<15} | {total_nontrainable_params:>12,} |\n'
  param_counts_text += '=' * (max_name_len + padding) + '\n'
  return param_counts_text


class Summary(Enum):
  NONE = 0
  AVERAGE = 1
  SUM = 2
  COUNT = 3


class ProgressMeter(object):
  def __init__(self, num_batches, meters, prefix=""):
    self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
    self.meters = meters
    self.prefix = prefix

  def display(self, batch):
    entries = [self.prefix + self.batch_fmtstr.format(batch)]
    entries += [str(meter) for meter in self.meters]
    print('\t'.join(entries))
    
  def display_summary(self):
    entries = [" *"]
    entries += [meter.summary() for meter in self.meters]
    print(' '.join(entries))

  def _get_batch_fmtstr(self, num_batches):
    num_digits = len(str(num_batches // 1))
    fmt = '{:' + str(num_digits) + 'd}'
    return '[' + fmt + '/' + fmt.format(num_batches) + ']'


class AverageMeter(object):
  """Computes and stores the average and current value"""
  def __init__(self, name, fmt=':f', summary_type=Summary.AVERAGE):
    self.name = name
    self.fmt = fmt
    self.summary_type = summary_type
    self.reset()

  def reset(self):
    self.val = 0
    self.avg = 0
    self.sum = 0
    self.count = 0

  def update(self, val, n=1):
    self.val = val
    self.sum += val * n
    self.count += n
    self.avg = self.sum / self.count

  def all_reduce(self):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    total = torch.tensor([self.sum, self.count], dtype=torch.float32, device=device)
    dist.all_reduce(total, dist.ReduceOp.SUM, async_op=False)
    self.sum, self.count = total.tolist()
    self.avg = self.sum / self.count

  def __str__(self):
    fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
    return fmtstr.format(**self.__dict__)
  
  def summary(self):
    fmtstr = ''
    if self.summary_type is Summary.NONE:
      fmtstr = ''
    elif self.summary_type is Summary.AVERAGE:
      fmtstr = '{name} {avg:.3f}'
    elif self.summary_type is Summary.SUM:
      fmtstr = '{name} {sum:.3f}'
    elif self.summary_type is Summary.COUNT:
      fmtstr = '{name} {count:.3f}'
    else:
      raise ValueError('invalid summary type %r' % self.summary_type)
    
    return fmtstr.format(**self.__dict__)

# cosine similarity implementation from sentence-transformers repo: https://github.com/UKPLab/sentence-transformers/blob/c5f93f70eca933c78695c5bc686ceda59651ae3b/sentence_transformers/util.py#L31
def cos_sim(a: torch.Tensor, b: torch.Tensor):
    """
    Computes the cosine similarity cos_sim(a[i], b[j]) for all i and j.
    :return: Matrix with res[i][j]  = cos_sim(a[i], b[j])
    """
    if not isinstance(a, torch.Tensor):
        a = torch.tensor(a)

    if not isinstance(b, torch.Tensor):
        b = torch.tensor(b)

    if len(a.shape) == 1:
        a = a.unsqueeze(0)

    if len(b.shape) == 1:
        b = b.unsqueeze(0)

    a_norm = torch.nn.functional.normalize(a, p=2, dim=1)
    b_norm = torch.nn.functional.normalize(b, p=2, dim=1)
    return torch.mm(a_norm, b_norm.transpose(0, 1))

class PearsonLoss(nn.Module):
    def __init__(self, both_directions=True, similarity_fct=cos_sim, use_scores_scale=False):
        """
        :param scale: Output of similarity function is multiplied by scale value
        :param similarity_fct: similarity function between sentence embeddings. By default, cos_sim. Can also be set to dot product (and then set scale to 1)
        """
        super(PearsonLoss, self).__init__()
        # self.scale = scale --> assume that vectores will already be scaled by student and teacher scale parameters
        self.similarity_fct = similarity_fct
        self.cos = nn.CosineSimilarity(dim=1, eps=1e-6)
        self.both_directions = both_directions
        self.use_scores_scale = use_scores_scale
        if self.use_scores_scale:
          self.scores_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        
    # Student and teacher scores are a matrix where each row is a query, 
    # the first position of each row is the relevant passage score,
    # followed by the intermediate values are in-batch negatives.
    def forward(self, query_vectors, pos_vectors, teacher_query, teacher_pos):

        b_size = query_vectors.size(0)
        
        # Student scores #
        student_scores = self.similarity_fct(query_vectors, pos_vectors) # * self.scale
        
        # Teacher scores #
        teacher_scores = self.similarity_fct(teacher_query, teacher_pos) # * self.scale
        
        # The Pearson correlation of two vectors is the cosine similarity of the vectors after subtracting the means of each #

        loss = -1 * self.cos(student_scores - student_scores.mean(dim=1, keepdim=True), teacher_scores - teacher_scores.mean(dim=1, keepdim=True)).mean()
        if self.both_directions: # like CLIP
          # transpose
          loss2 = -1 * self.cos(student_scores.T - student_scores.T.mean(dim=1, keepdim=True), teacher_scores.T - teacher_scores.T.mean(dim=1, keepdim=True)).mean()
          if self.use_scores_scale:
             loss = self.scores_scale.exp() * loss
             loss2 = self.scores_scale.exp() * loss2
          return loss, loss2
        
        if self.use_scores_scale:
             loss = self.scores_scale.exp() * loss
        return loss
    

class Transform():
    def __init__(self, image_size, augment_images, random_horizontal_flip=0.5, random_vertical_flip=0.5):
        super().__init__()
        if augment_images:
            crop_size = int(image_size * 0.8)
            self.transforms = Compose(
                # image augmentation transforms
                [RandomCrop(crop_size),
                ColorJitter(),
                RandomHorizontalFlip(random_horizontal_flip),
                RandomVerticalFlip(random_vertical_flip),
                RandomResizedCrop(crop_size, scale=(0.8, 1.2), ratio=(1.0, 1.0)),
                # /image augmentation transforms
                Resize([image_size], interpolation=InterpolationMode.BICUBIC),
                CenterCrop(image_size),
                #ConvertImageDtype(torch.float),
                ToTensor(),
                Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),]
            )
        else:
            self.transforms = Compose(
                [Resize([image_size], interpolation=InterpolationMode.BICUBIC),
                CenterCrop(image_size),
                ToTensor(),
                Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),]
            )
    def __call__(self, x):
        return self.transforms(x)
    
def get_config_image_size(vlm):
  # check if .module
  try:
    if vlm.model.is_open_clip_model:
      config_image_size = vlm.model.visual_model.preprocess_cfg['size'][0]
    else:
      config = vlm.model.visual_model.config
      config_image_size = config.vision_config.image_size
  except:
    if vlm.module.model.is_open_clip_model:
      config_image_size = vlm.module.model.visual_model.preprocess_cfg['size'][0]
    else:
      config = vlm.module.model.visual_model.config
      config_image_size = config.vision_config.image_size
  return config_image_size

# adapted from https://github.com/huggingface/trl/blob/9e9dc96e676a3601882b5cf11842bd22267fd2c5/trl/trainer/utils.py#L115
from transformers import DataCollatorForLanguageModeling
from typing import Any, Dict, List, Optional, Tuple, Union
import warnings
import numpy as np

class DataCollatorForCompletionOnlyLM(DataCollatorForLanguageModeling):
    """
    Data collator used for completion tasks. It ensures that all the tokens of the labels are set to an 'ignore_index'
    when they do not come from the assistant. This ensure that the loss is only
    calculated on the completion made by the assistant.

    Args:
        response_template (`Union[str, List[int]]`): the template form that indicates the start of the response, typically something like
            '### Response:\n'. It can also be passed as tokenized ids, which can be useful when using a tokenizer that encodes the response
            differently if it does not have proper context.
        instruction_template (`Union[str, List[int]]`): the template form that indicates the start of the human instruction, typically something like
            '### Human:\n'. Useful for assistant-style conversation datasets. It can also be passed as tokenized ids.
        mlm (`bool`, *optional*, defaults to `False`): Whether or not to use masked language modeling in the underlying
            `DataCollatorForLanguageModeling` class. Note that this option currently has no effect but is present
             for flexibility and backwards-compatibility.
        ignore_index (`int`, *optional*, defaults to `-100`):
            The index to use to ignore the initial tokens with
    """

    def __init__(
        self,
        response_template: Union[str, List[int]],
        instruction_template: Optional[Union[str, List[int]]] = None,
        *args,
        mlm: bool = False,
        ignore_index: int = -100,
        **kwargs,
    ):
        super().__init__(*args, mlm=mlm, **kwargs)

        self.instruction_template = instruction_template
        if isinstance(instruction_template, str):
            # The user provides a string, must tokenize
            self.instruction_token_ids = self.tokenizer.encode(self.instruction_template, add_special_tokens=False)
        else:
            # The user already provides the token ids
            self.instruction_token_ids = instruction_template

        self.response_template = response_template
        if isinstance(response_template, str):
            # The user provides a string, must tokenize
            self.response_token_ids = self.tokenizer.encode(self.response_template, add_special_tokens=False)
        else:
            # The user already provides the token ids
            self.response_token_ids = response_template

        if not self.mlm and self.instruction_template and self.tokenizer.pad_token_id == self.tokenizer.eos_token_id:
            warnings.warn(
                "The pad_token_id and eos_token_id values of this tokenizer are identical. "
                "If you are planning for multi-turn training, "
                "it can result in the model continuously generating questions and answers without eos token. "
                "To avoid this, set the pad_token_id to a different value."
            )

        self.ignore_index = ignore_index

    def torch_call(self, examples: List[Union[List[int], Any, Dict[str, Any]]]) -> Dict[str, Any]:
        batch = super().torch_call(examples)

        if self.instruction_template is None:
            for i in range(len(examples)):
                response_token_ids_start_idx = None

                for idx in np.where(batch["labels"][i] == self.response_token_ids[0])[0]:
                    # `response_token_ids` is `'### Response:\n'`, here we are just making sure that the token IDs match
                    if (
                        self.response_token_ids
                        == batch["labels"][i][idx : idx + len(self.response_token_ids)].tolist()
                    ):
                        response_token_ids_start_idx = idx

                if response_token_ids_start_idx is None:
                    warnings.warn(
                        f"Could not find response key `{self.response_template}` in the "
                        f'following instance: {self.tokenizer.decode(batch["input_ids"][i])} '
                        f"This instance will be ignored in loss calculation. "
                        f"Note, if this happens often, consider increasing the `max_seq_length`."
                    )
                    batch["labels"][i, :] = self.ignore_index
                else:
                    response_token_ids_end_idx = response_token_ids_start_idx + len(self.response_token_ids)

                    # Make pytorch loss function ignore all tokens up through the end of the response key
                    batch["labels"][i, :response_token_ids_end_idx] = self.ignore_index

        else:
            for i in range(len(examples)):
                response_token_ids_idxs = []
                human_token_ids_idxs = []

                for assistant_idx in np.where(batch["labels"][i] == self.response_token_ids[0])[0]:
                    # find the indexes of the start of a response.
                    if (
                        self.response_token_ids
                        == batch["labels"][i][assistant_idx : assistant_idx + len(self.response_token_ids)].tolist()
                    ):
                        response_token_ids_idxs.append(assistant_idx + len(self.response_token_ids))

                if len(response_token_ids_idxs) == 0:
                    warnings.warn(
                        f"Could not find response key `{self.response_template}` in the "
                        f'following instance: {self.tokenizer.decode(batch["input_ids"][i])} '
                        f"This instance will be ignored in loss calculation. "
                        f"Note, if this happens often, consider increasing the `max_seq_length`."
                    )
                    batch["labels"][i, :] = self.ignore_index

                human_token_ids = self.instruction_token_ids
                for human_idx in np.where(batch["labels"][i] == human_token_ids[0])[0]:
                    # find the indexes of the start of a human answer.
                    if human_token_ids == batch["labels"][i][human_idx : human_idx + len(human_token_ids)].tolist():
                        human_token_ids_idxs.append(human_idx)

                if len(human_token_ids_idxs) == 0:
                    warnings.warn(
                        f"Could not find instruction key `{self.instruction_template}` in the "
                        f'following instance: {self.tokenizer.decode(batch["input_ids"][i])} '
                        f"This instance will be ignored in loss calculation. "
                        f"Note, if this happens often, consider increasing the `max_seq_length`."
                    )
                    batch["labels"][i, :] = self.ignore_index

                if (
                    len(human_token_ids_idxs) > 0
                    and len(response_token_ids_idxs) > 0
                    and human_token_ids_idxs[0] > response_token_ids_idxs[0]
                ):
                    human_token_ids_idxs = [0] + human_token_ids_idxs

                for idx, (start, end) in enumerate(zip(human_token_ids_idxs, response_token_ids_idxs)):
                    # Make pytorch loss function ignore all non response tokens
                    if idx != 0:
                        batch["labels"][i, start:end] = self.ignore_index
                    else:
                        batch["labels"][i, :end] = self.ignore_index

                if len(response_token_ids_idxs) < len(human_token_ids_idxs):
                    batch["labels"][i, human_token_ids_idxs[-1] :] = self.ignore_index

        return batch
    
def clone_tensors(nested_dict):
    cloned_dict = {}
    for key, value in nested_dict.items():
        if isinstance(value, dict):
            # Recursively clone nested dictionaries
            cloned_dict[key] = clone_tensors(value)
        elif torch.is_tensor(value):
            # Clone the tensor
            cloned_dict[key] = value.detach().clone()
        else:
            # Handle other data types if needed (e.g., lists, tuples)
            NotImplementedError('clone_tensors not implemented for', isinstance(value))
    return cloned_dict