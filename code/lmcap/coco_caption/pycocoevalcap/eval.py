__author__ = 'tylin'
from .tokenizer.ptbtokenizer import PTBTokenizer
from .bleu.bleu import Bleu
from .meteor.meteor import Meteor
from .rouge.rouge import Rouge
from .cider.cider import Cider
from .spice.spice import Spice

from .tokenizer.tokenizer_zh import TokenizerZh
from .tokenizer.tokenizer_ko_mecab import TokenizerKoMecab
from .tokenizer.tokenizer_13a import Tokenizer13a
# from .tokenizer.tokenizer_spacy_ru import SpacyRussianTokenizer 

from tqdm import tqdm

def _get_tokenizer(lang, sacrebleu_tokenizers):
    """Dynamically import tokenizer as importing all is slow."""
    if lang == 'zh':
        print('zh tokenizer')
        return TokenizerZh
    elif lang == 'ko':
        print('ko tokenizer')
        return TokenizerKoMecab
    # elif lang == 'ru':
    #     if sacrebleu_tokenizers:
    #         print('tokenizer13a')
    #         return Tokenizer13a

    #     print('ru tokenizer')
    #     return SpacyRussianTokenizer
    else:
        print('tokenizer13a')
        return Tokenizer13a

class COCOEvalCap:
    def __init__(self, coco, cocoRes):
        self.evalImgs = []
        self.eval = {}
        self.imgToEval = {}
        self.coco = coco
        self.cocoRes = cocoRes
        self.params = {'image_id': coco.getImgIds()}

    def evaluate(self, language=None, small_eval=False, sacrebleu_tokenizers=False):
        imgIds = self.params['image_id']
        # imgIds = self.coco.getImgIds()
        gts = {}
        res = {}
        for imgId in imgIds:
            gts[imgId] = self.coco.imgToAnns[imgId]
            res[imgId] = self.cocoRes.imgToAnns[imgId]

        # =================================================
        # Set up scorers
        # =================================================
        # print('before type(gts)', type(gts), gts.keys())
        # print('before type(res)', type(res), res.keys())
        # print('before gts[80]', gts[80])
        # print('before res[80]', res[80])
        # print('imported rus tok')
        if language == 'zh' or language == 'ko' or sacrebleu_tokenizers: # or language == 'ru'
            print('sacre bleu tokenizer', language)
            tokenizer = _get_tokenizer(language, sacrebleu_tokenizers)()
            # gts
            for imageid, info in tqdm(gts.items()):
                f = []
                for i in info:
                    # print('cap', cap)
                    f.append(tokenizer(i['caption']))
                gts[imageid] = f
            # res
            for imageid, info in tqdm(res.items()):
                f = []
                for i in info:
                    f.append(tokenizer(i['caption']))
                res[imageid] = f
        else:
            print('tokenization...')
            tokenizer = PTBTokenizer()
            gts  = tokenizer.tokenize(gts)
            res = tokenizer.tokenize(res)
        # print('type(gts)', type(gts), gts.keys())
        # print('type(res)', type(res), res.keys())
        # print('gts[80]', gts[80], type(gts[80][0]))
        # print('res[80]', res[80])

        # =================================================
        # Set up scorers
        # =================================================
        print('setting up scorers...')
        if small_eval:
            scorers = [
                (Bleu(4), ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"]),
                (Cider(), "CIDEr"),
            ]
        else:
            scorers = [
            (Bleu(4), ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"]),
            (Meteor(),"METEOR"),
            (Rouge(), "ROUGE_L"),
            (Cider(), "CIDEr"),
            (Spice(), "SPICE")
        ]

        # =================================================
        # Compute scores
        # =================================================
        for scorer, method in scorers:
            print('computing %s score...'%(scorer.method()))
            score, scores = scorer.compute_score(gts, res)
            if type(method) == list:
                for sc, scs, m in zip(score, scores, method):
                    self.setEval(sc, m)
                    self.setImgToEvalImgs(scs, gts.keys(), m)
                    print("%s: %0.3f"%(m, sc))
            else:
                self.setEval(score, method)
                self.setImgToEvalImgs(scores, gts.keys(), method)
                print("%s: %0.3f"%(method, score))
        self.setEvalImgs()

    def setEval(self, score, method):
        self.eval[method] = score

    def setImgToEvalImgs(self, scores, imgIds, method):
        for imgId, score in zip(imgIds, scores):
            if not imgId in self.imgToEval:
                self.imgToEval[imgId] = {}
                self.imgToEval[imgId]["image_id"] = imgId
            self.imgToEval[imgId][method] = score

    def setEvalImgs(self):
        self.evalImgs = [eval for imgId, eval in self.imgToEval.items()]