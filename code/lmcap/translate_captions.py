#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
translate_captions.py (chat-template + greedy)

Lê um JSON com [{"image_id": int, "caption": str}, ...] em Inglês,
traduz as captions para {lang} usando um LLM chat-tuned via transformers,
e guarda um JSON com o MESMO formato (image_id, caption) mas traduzido.

Uso típico (a partir de um .sh):
python translate_captions.py \
  --model_name_or_path "TowerInstruct/13B" \
  --input_json "/path/english_outputs.json" \
  --output_json "/path/SAIDA_TRADUZIDA.json" \
  --lang "Portuguese" \
  --batch_lm 8 \
  --max_new_tokens 128 \
  --trust_remote_code
"""

import argparse
import json
import os
import re
from typing import List, Dict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from transformers import BitsAndBytesConfig

from tqdm import tqdm


PROMPT_INSTRUCTION = (
    "Translate the following text from English into {lang}.\n"
    "English: {text}\n"
    "{lang}:"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Traduz captions de um JSON usando um LLM (chat-template + greedy).")
    parser.add_argument("--model_name_or_path", type=str, required=True,
                        help="Nome/caminho do modelo (ex.: 'TowerInstruct/13B').")
    parser.add_argument("--input_json", type=str, required=True,
                        help="Caminho para o JSON de entrada com captions em inglês.")
    parser.add_argument("--output_json", type=str, required=True,
                        help="Caminho para o JSON de saída com captions traduzidas (mesmo formato).")
    parser.add_argument("--lang", type=str, required=True,
                        help="Língua alvo (ex.: 'Portuguese', 'Spanish').")
    parser.add_argument("--batch_lm", type=int, default=8,
                        help="Tamanho do batch.")
    parser.add_argument("--max_new_tokens", type=int, default=128,
                        help="Máximo de tokens gerados por legenda.")
    parser.add_argument("--trust_remote_code", action="store_true",
                        help="Define trust_remote_code=True ao carregar.")
    return parser.parse_args()


def load_data(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("O ficheiro JSON deve conter uma lista de objetos.")
    for i, item in enumerate(data):
        if "image_id" not in item or "caption" not in item:
            raise ValueError(f"Entrada #{i} não tem 'image_id' e 'caption'.")
    return data


def save_data(path: str, items: List[Dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def build_user_messages(captions: List[str], lang: str) -> List[List[Dict[str, str]]]:
    """
    Constrói mensagens no formato chat para cada caption:
    [{"role": "user", "content": "<instrução + texto>"}]
    """
    msgs = []
    for text in captions:
        prompt = PROMPT_INSTRUCTION.format(lang=lang, text=text.strip())
        msgs.append([{"role": "user", "content": prompt}])
    return msgs


def apply_chat_template_batch(tokenizer, list_of_msg_lists: List[List[Dict[str, str]]]) -> List[str]:
    """
    Aplica o chat template a uma lista de conversas (cada conversa é uma lista de mensagens).
    tokenizer.apply_chat_template não é vetorizado, por isso iteramos.
    """
    rendered = []
    for messages in list_of_msg_lists:
        rendered.append(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True  # adiciona o separador/turno de resposta do assistant
            )
        )
    return rendered


def _extract_assistant_payload(text: str) -> str:
    """
    Tenta extrair apenas o conteúdo entre o bloco de assistant e o próximo im_end.
    Suporta formatos do tipo:
      <|im_start|>assistant\n ...texto... <|im_end|>
    e também quedas onde aparece apenas 'assistant' como rótulo textual.
    """
    if not text:
        return ""
    # 1) padrão com im_start/assistant ... im_end
    m = re.search(r"<\|im_start\|\>\s*assistant\s*\n(.*?)(?:<\|im_end\|\>|$)", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    # 2) padrão com <|assistant|> ... (até im_end ou fim)
    m = re.search(r"<\|assistant\|\>\s*(.*?)(?:<\|im_end\|\>|<\|eot_id\|\>|$)", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    # 3) padrão textual simples 'assistant:'
    m = re.search(r"\bassistant\b\s*:?\s*(.*)", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        part = m.group(1)
        # corta caso exista im_end depois
        part = re.split(r"<\|im_end\|\>", part, maxsplit=1)[0]
        return part.strip()
    return ""


def postprocess_translation(generated_text: str, lang: str, pad_token: str = None) -> str:
    # Primeiro tenta extrair só o payload do assistant se existirem marcadores
    payload = _extract_assistant_payload(generated_text)
    out = (payload or generated_text or "").strip()

    # Corta eco após "{lang}:"
    marker = f"{lang}:"
    if marker in out:
        out = out.split(marker, 1)[-1].strip()

    # Remove marcadores e tokens especiais conhecidos
    patterns = [
        r"<\|im_start\|>", r"<\|im_end\|>", r"<\|assistant\|>", r"<\|user\|>", r"<\|system\|>",
        r"<\|eot_id\|>", r"<\|endoftext\|>", r"</s>", r"<s>", r"</?INST>", r"</?SYS>"
    ]
    for p in patterns:
        out = re.sub(p, "", out)

    # Remove o token de padding textual e variantes repetidas
    if pad_token:
        out = out.replace(pad_token, "")
    out = re.sub(r"<PAD>+", "", out, flags=re.IGNORECASE)

    # Remove rótulos de papel residuais no início
    out = re.sub(r"^\s*(assistant|Assistant)\s*:?\s*", "", out)

    # Remove aspas externas simples
    if len(out) >= 2 and ((out.startswith('"') and out.endswith('"')) or (out.startswith("“") and out.endswith("”"))):
        out = out[1:-1]

    # Normaliza espaços
    out = re.sub(r"\s+", " ", out).strip()
    return out


def main():
    args = parse_args()

    # ===== Carregar dados =====
    items = load_data(args.input_json)

    # ===== Carregar modelo/tokenizer =====
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else (
        torch.float16 if torch.cuda.is_available() else torch.float32
    )
      # Configuração da quantização 4-bit com bitsandbytes (como no vLLM)
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        use_fast=True,
        trust_remote_code=args.trust_remote_code,
    )
    # garantir padding à esquerda para LMs causal
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    pad_token_str = tokenizer.pad_token if tokenizer.pad_token is not None else None

    # tentar incluir tokens de fim de turno como EOS adicionais
    eos_ids = []
    if tokenizer.eos_token_id is not None:
        eos_ids.append(tokenizer.eos_token_id)
    for tok in ["<|im_end|>", "<|eot_id|>"]:
        try:
            _tid = tokenizer.convert_tokens_to_ids(tok)
            if isinstance(_tid, int) and _tid != tokenizer.unk_token_id and _tid >= 0:
                eos_ids.append(_tid)
        except Exception:
            pass
    if not eos_ids:
        eos_ids = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=args.trust_remote_code, quantization_config=quant_config
    )
    model.eval()

    # ===== Configuração: GREEDY apenas =====
    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        num_beams=1,
        repetition_penalty=1.0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=eos_ids,
    )

    # ===== Loop por batches =====
    out_items: List[Dict] = []
    batch_size = max(1, args.batch_lm)
    lang = args.lang

    for start in tqdm(range(0, len(items), batch_size)):
        end = min(start + batch_size, len(items))
        batch_items = items[start:end]
        batch_captions = [bi["caption"] for bi in batch_items]

        # 1) construir mensagens de chat (user-only)
        msg_lists = build_user_messages(batch_captions, lang)

        # 2) aplicar chat template para obter os prompts renderizados
        rendered_prompts = apply_chat_template_batch(tokenizer, msg_lists)
        
        # 3) tokenizar em batch
        enc = tokenizer(
            rendered_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        device = model.device
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        # 4) gerar (greedy)
        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                generation_config=gen_cfg,
            )

        # 5) decodificar apenas a parte gerada pós-input (robusto a chat tokens)
        result_batch = []
        for i in range(outputs.size(0)):
            in_len = int((attention_mask[i] > 0).sum().item())
            gen_ids = outputs[i][in_len:]
            gen_text = tokenizer.decode(gen_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            translated = postprocess_translation(gen_text, lang, pad_token=pad_token_str)

            # fallback se vazio → tenta decodificar tudo e limpar
            if not translated:
                full_text = tokenizer.decode(outputs[i], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                translated = postprocess_translation(full_text, lang, pad_token=pad_token_str)

            # último fallback → mantém original
            if not translated:
                translated = batch_captions[i]

            # print(translated)
            result_batch.append(translated)

        # 6) agregar preservando (image_id, caption)
        for bi, tr in zip(batch_items, result_batch):
            out_items.append({"image_id": bi["image_id"], "caption": tr})

    # ===== Guardar =====
    save_data(args.output_json, out_items)
    print(f"[OK] Traduções guardadas em: {args.output_json}")


if __name__ == "__main__":
    main()