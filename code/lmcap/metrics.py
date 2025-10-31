"""Metrics for the image captioning task"""

import os
import json

#import sys
#sys.path.insert(0, "/cfs/home/u035904/remote-sensing-project/code/lmcap/coco_caption")

from coco_caption.pycocotools.coco import COCO
from coco_caption.pycocoevalcap.eval import COCOEvalCap
from coco_caption.pycocoevalcap.bleu.bleu import Bleu

base_dir = os.path.dirname(os.path.abspath(__file__))


def coco_metrics(generated_captions_fn, ann_fn, small_eval, lang, sacrebleu_tokenizers):

    caps_generated = json.load(open(generated_captions_fn))    
    # print("generated_captions_fn", caps_generated)
    # print("ann_fn", ann_fn)
    print('generated_captions_fn', generated_captions_fn)
    print('ann_fn', ann_fn)

    coco = COCO(ann_fn)

    caps_generated = json.load(open(generated_captions_fn))
    print(json.dumps(caps_generated[:5], indent=2))  # Print first 5 entries

    cocoRes = coco.loadRes(generated_captions_fn)
    cocoEval = COCOEvalCap(coco, cocoRes)

    # evaluate on a subset of images by setting
    # cocoEval.params['image_id'] = cocoRes.getImgIds()
    # please remove this line when evaluating the full validation set
    cocoEval.params['image_id'] = cocoRes.getImgIds()

    # evaluate results
    # SPICE will take a few minutes the first time, but speeds up due to caching
    #cocoEval.evaluate(language=lang, small_eval=small_eval, 
    #                  sacrebleu_tokenizers=sacrebleu_tokenizers)
    
    cocoEval.evaluate(language=lang, small_eval=small_eval, sacrebleu_tokenizers=sacrebleu_tokenizers)
    
    
    #cocoEval.evaluate()
    # print output evaluation scores
    for metric, score in cocoEval.eval.items():
        print('%s: %.3f' % (metric, 100 * score))

    each_image_score = {}
    individual_scores = [eva for eva in cocoEval.evalImgs]
    for i in range(len(individual_scores)):
        coco_id = individual_scores[i]["image_id"]
        each_image_score[coco_id] = individual_scores[i]

    each_image_score["avg_metrics"] = cocoEval.eval
    return each_image_score["avg_metrics"], each_image_score


'''def calc_bleu(generated_captions_fn, target_captions_fn):
    generated_captions = json.load(open(f))
    target_captions = json.load(open(f))
    id2caption = {meta['image_id']: [meta['caption']] for meta in generated_captions}
    id2targets = {meta['image_id']: meta['captions'] for meta in target_captions}
    bleu4 = Bleu(n=4)
    bleu_scores, _ = bleu4.compute_score(id2targets, id2caption)
    bleu_scores = [float("%.2f" % elem) for elem in bleu_scores]
    print("BLEU scores:", bleu_scores)
    return bleu_scores'''