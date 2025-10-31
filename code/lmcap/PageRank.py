# pagerank_custom.py
# Applies PageRank to reorder retrieved elements from create_few_shot_prompt.py

import argparse
import json
import os
import sys
import time
import warnings

import networkx as nx
import torch

from tqdm import tqdm
import open_clip

import torch.utils.data
import torch.utils.data.distributed

from fromage import data as f_data
from fromage import utils

import numpy as np

from transformers import CLIPModel, CLIPTokenizer

def check_args(args):
    parser = argparse.ArgumentParser()
    parser.add_argument("--few_shot_input", type=str, required=True)
    parser.add_argument("--coverage_descriptions", type=str, required=True)
    parser.add_argument("--usage_descriptions", type=str, required=True)
    parser.add_argument("--datastore_json", type=str, required=True)
    parser.add_argument("--output_path_dir", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--thresh_few_shot", type=str, required=True)
    parser.add_argument('--image_features_dir', default=None, help='Paths to pre computed image embeddings', type=lambda s: [x for x in s.split(',')])
    parser.add_argument('--visual-model', type=str,help="Visual encoder to use.")
    parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
            help='number of data loading workers (default: 4)')
    parser.add_argument('-b', '--batch-size', default=180, type=int,
            metavar='N',
            help='mini-batch size (default: 180), this is the total '
            'batch size of all GPUs on the current node when '
            'using Data Parallel or Distributed Data Parallel')
    parser.add_argument("--use_classification", action='store_true', default=False, help="Flag that determines if the classification is used or not")

    return parser.parse_args(args)


def load_inputs(few_shot_json, coverage_json, usage_json, datastore_json):
    with open(few_shot_json, 'r') as f:
        few_shot_data = json.load(f)
    with open(coverage_json, 'r') as f:
        coverage_descriptions = json.load(f)
    with open(usage_json, 'r') as f:
        usage_descriptions = json.load(f)
    with open(datastore_json, 'r') as f:
        datastore = json.load(f)
    return few_shot_data, coverage_descriptions, usage_descriptions, datastore

def cumsum(sequence):
        r, s = [], 0
        for e in sequence:
            l = len(e)
            r.append(l + s)
            s += l
        return r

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

def apply_pagerank_for_image(img_id, image_data, coverage_descriptions, usage_descriptions, datastore,
                              model, tokenizer, device, all_image_embed, image_name_to_index, input_image_embed, use_classification, is_open_clip_model, args):
    #print(f"  Aplicando PageRank à imagem {img_id}")
    node_names = []
    node_texts = []
    node_weights = []
    node_embeddings = []
    text_to_node_idx = {}
    collapsed_node_map = {}  # final_node_idx → list of original node indices

    def add_nodes(prefix, texts, scores):
        for i, (text, score) in enumerate(zip(texts, scores)):
            key = text.strip().lower()
            if key not in text_to_node_idx:
                node_names.append(f"{prefix}{i}")
                node_texts.append(text)
                node_weights.append(score)
                node_idx = len(node_names) - 1
                text_to_node_idx[key] = node_idx
                collapsed_node_map[node_idx] = [len(node_names) - 1]
            else:
                collapsed_node_map[text_to_node_idx[key]].append(len(node_names))
                node_names.append(f"{prefix}{i}")
                node_texts.append(text)
                node_weights.append(score)  # will be ignored in graph

    # Captions
    add_nodes("CAP", image_data["captions"]["top_10"], image_data["captions"]["scores"])
    #print("  Captions adicionadas ao grafo.")

    # Similar images (add image embedding node, not gold caption)
    for i, img_name in enumerate(image_data["images"]["top_10"]):
        score = image_data["images"]["scores"][i]
        node_names.append(f"IMGCAP_{img_name}")
        node_texts.append(None)  # placeholder for image node
        node_weights.append(score)

        idx = image_name_to_index[img_name]
        embedding = all_image_embed[idx].to(device)
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        node_embeddings.append(embedding)
    #print("  Imagens semelhantes adicionadas ao grafo.")

    # Gold captions nodes for similar images
    gold_caption_mappings = {}

    for i, img_name in enumerate(image_data["images"]["top_10"]):
        sorted_caps = datastore[img_name].get("sorted_gt_captions", [])
        #sorted_scores = datastore[img_name].get("sorted_gt_scores", [])
        cap_nodes = []
        for j, cap_text in enumerate(sorted_caps):
            if 'jina' in args.visual_model.lower():
                # Jina espera lista de PIL images e task explícito
                text_embed = model.module.encode_text(texts=[cap_text], task="retrieval", prompt_name="passage")
                text_embed = torch.stack(text_embed)
            elif 'siglip' in args.visual_model.lower():
                # Garantir que é lista de PIL.Image
                inputs = tokenizer(text=cap_text, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)
                text_embed = model.module.get_text_features(**inputs)
            elif is_open_clip_model:
                tokenized = tokenizer(cap_text).cuda()
                text_embed = model.module.encode_text(tokenized)
            else:
                tokenized = tokenizer(cap_text, return_tensors="pt", padding=True, truncation=True).to("cuda")
                text_embed = model.module.get_text_features(input_ids=tokenized["input_ids"],
                                                            attention_mask=tokenized["attention_mask"])
                
            text_embed = text_embed / text_embed.norm(dim=-1, keepdim=True)
            score = (text_embed @ input_image_embed.unsqueeze(1)).item()
            key = cap_text.strip().lower()
            if key not in text_to_node_idx:
                node_names.append(f"GOLD_{img_name}_{j}")
                node_texts.append(cap_text)
                node_weights.append(score)
                node_idx = len(node_names) - 1
                text_to_node_idx[key] = node_idx
                collapsed_node_map[node_idx] = [len(node_names) - 1]
                cap_nodes.append(node_idx)
            else:
                collapsed_node_map[text_to_node_idx[key]].append(len(node_names))
                node_names.append(f"GOLD_{img_name}_{j}")
                node_texts.append(cap_text)
                node_weights.append(score)
                cap_nodes.append(len(node_names) - 1)
        if cap_nodes:
            gold_caption_mappings[img_name] = cap_nodes

    # Retrieved captions nodes for similar images
    retrieved_caption_mappings = {}

    for i, img_name in enumerate(image_data["images"]["top_10"]):
        retrieved_caps = datastore[img_name].get("top_10", [])
        #retrieved_scores = datastore[img_name].get("scores", [])
        cap_nodes = []
        for j, cap_text in enumerate(retrieved_caps):
            if 'jina' in args.visual_model.lower():
                # Jina espera lista de PIL images e task explícito
                text_embed = model.module.encode_text(texts=[cap_text], task="retrieval", prompt_name="passage")
                text_embed = torch.stack(text_embed)
            elif is_open_clip_model:
                tokenized = tokenizer(cap_text).cuda()
                text_embed = model.module.encode_text(tokenized)
            elif "siglip" in args.visual_model.lower():
                tokenized = tokenizer(text=cap_text, return_tensors="pt", padding="max_length", max_length=64, truncation=True).to("cuda")
                text_embed = model.module.get_text_features(**tokenized)
            else:
                tokenized = tokenizer(cap_text, return_tensors="pt", padding=True, truncation=True).to("cuda")
                text_embed = model.module.get_text_features(
                    input_ids=tokenized["input_ids"],
                    attention_mask=tokenized["attention_mask"]
                )
            text_embed = text_embed / text_embed.norm(dim=-1, keepdim=True)
            score = (text_embed @ input_image_embed.unsqueeze(1)).item()
            key = cap_text.strip().lower()
            if key not in text_to_node_idx:
                node_names.append(f"RETR_{img_name}_{j}")
                node_texts.append(cap_text)
                node_weights.append(score)
                node_idx = len(node_names) - 1
                text_to_node_idx[key] = node_idx
                collapsed_node_map[node_idx] = [len(node_names) - 1]
                cap_nodes.append(node_idx)
            else:
                collapsed_node_map[text_to_node_idx[key]].append(len(node_names))
                node_names.append(f"RETR_{img_name}_{j}")
                node_texts.append(cap_text)
                node_weights.append(score)
                cap_nodes.append(len(node_names) - 1)
        if cap_nodes:
            retrieved_caption_mappings[img_name] = cap_nodes

    if use_classification:
        # Land coverage
        coverage_labels = image_data["classification"]["top_coverage_labels"]
        coverage_scores = image_data["classification"]["top_coverage_scores"]
        coverage_texts = []
        for label in coverage_labels:
            found = False
            for main_category, subcategories in coverage_descriptions.items():
                for category, details in subcategories.items():
                    if "subclasses" in details and label in details["subclasses"]:
                        coverage_texts.append(details["subclasses"][label])
                        #print(details["subclasses"][label])
                        found = True
                        break
                    elif label == category:
                        if "description" in details:
                            coverage_texts.append(details["description"])
                            #print(details["description"])
                            found = True
                            break
                if found:
                    break
            if not found:
                coverage_texts.append(label)
                #print("------------ERRO--------------")
        add_nodes("COV", coverage_texts, coverage_scores)
        #print("  Descrições de cobertura do solo adicionadas.")

        # Land usage
        usage_labels = image_data["classification"]["top_usage_labels"]
        usage_scores = image_data["classification"]["top_usage_scores"]
        usage_texts = []
        for label in usage_labels:
            found = False
            for main_category, subcategories in usage_descriptions.items():
                for category, details in subcategories.items():
                    if "subclasses" in details and label in details["subclasses"]:
                        usage_texts.append(details["subclasses"][label])
                        #print(details["subclasses"][label])
                        found = True
                        break
                    elif label == category:
                        if "description" in details:
                            usage_texts.append(details["description"])
                            #print(details["description"])
                            found = True
                            break
                if found:
                    break
            if not found:
                usage_texts.append(label)
        add_nodes("USE", usage_texts, usage_scores)
        #print("  Descrições de uso do solo adicionadas.")

    # Normalize weights
    #node_weights = torch.FloatTensor(node_weights).softmax(dim=-1).tolist()
    node_weights = np.maximum(node_weights, 0)  # Ensure non-negativity
    sum_weights = np.sum(node_weights)
    if sum_weights == 0:
        node_weights = [1.0 / len(node_weights)] * len(node_weights)  # uniform fallback
    else:
        node_weights = (node_weights / sum_weights).tolist()


    # Only use unique nodes for embeddings and PageRank
    pagerank_nodes = list(sorted(set(text_to_node_idx.values())))
    # Incluir também os nós de imagem (text=None)
    for idx, text in enumerate(node_texts):
        if text is None:
            pagerank_nodes.append(idx)
    pagerank_nodes = sorted(set(pagerank_nodes))

    # Compute semantic similarity for unique nodes
    final_embeddings = [None] * len(pagerank_nodes)
    texts_to_encode = []
    text_positions = []
    image_idx = 0
    for idx, i in enumerate(pagerank_nodes):
        text = node_texts[i]
        if text is None:
            # For image nodes, preserve order as in node_embeddings
            final_embeddings[idx] = node_embeddings[image_idx]
            image_idx += 1
        else:
            texts_to_encode.append(text)
            text_positions.append(idx)
    if texts_to_encode:
        if 'jina' in args.visual_model.lower():
            # Jina espera lista de PIL images e task explícito
            text_embeds = model.module.encode_text(texts=texts_to_encode, task="retrieval", prompt_name="passage")
            text_embeds = torch.stack(text_embeds)
        elif is_open_clip_model:
            tokenized = tokenizer(texts_to_encode).cuda()
            text_embeds = model.module.encode_text(tokenized)
        elif "siglip" in args.visual_model.lower():
            tokenized = tokenizer(text=texts_to_encode, return_tensors="pt", padding="max_length", max_length=64, truncation=True).to("cuda")
            text_embeds = model.module.get_text_features(**tokenized)
        else:
            tokenized = tokenizer(texts_to_encode, return_tensors="pt", padding=True, truncation=True).to("cuda")
            text_embeds = model.module.get_text_features(
                input_ids=tokenized["input_ids"],
                attention_mask=tokenized["attention_mask"]
            )
        text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
        
        for j, pos in enumerate(text_positions):
            final_embeddings[pos] = text_embeds[j]
    
    embeddings = torch.stack(final_embeddings, dim=0)
    sim_matrix = embeddings @ embeddings.T

    # Build graph using only unique nodes
    graph = nx.DiGraph()
    graph.add_nodes_from(range(len(pagerank_nodes)))
    personalization = dict()
    for idx, i in enumerate(pagerank_nodes):
        personalization[idx] = node_weights[i]
    #print("  Grafo construído. Executando PageRank...")

    for i in range(len(pagerank_nodes)):
        for j in range(i + 1, len(pagerank_nodes)):
            sim = sim_matrix[i][j].item()
            if sim > 0:
                graph.add_edge(i, j, weight=sim)
                graph.add_edge(j, i, weight=sim)

    # Run PageRank
    pagerank_scores = nx.pagerank(graph, personalization=personalization, alpha=0.9)
    #print("  PageRank concluído.")

    # Map PageRank scores back to all original nodes
    full_pagerank_scores = {}
    for final_idx, original_idxs in collapsed_node_map.items():
        # final_idx is index in pagerank_nodes, so need to map to pagerank_scores index
        pagerank_idx = pagerank_nodes.index(final_idx)
        for idx in original_idxs:
            full_pagerank_scores[idx] = pagerank_scores[pagerank_idx]

    # Também mapear scores dos nós únicos que não foram colapsados (ex: imagens)
    mapped_final_idxs = set(collapsed_node_map.keys())
    for final_idx in pagerank_nodes:
        if final_idx not in mapped_final_idxs:
            full_pagerank_scores[final_idx] = pagerank_scores[pagerank_nodes.index(final_idx)]

    if use_classification:
        # Criar mapas inversos: descricao -> label
        desc_to_cov_label = {}
        for main_category, subcategories in coverage_descriptions.items():
            for category, details in subcategories.items():
                if "subclasses" in details:
                    for subclass, description in details["subclasses"].items():
                        desc_to_cov_label[description] = subclass
                if "description" in details:
                    desc_to_cov_label[details["description"]] = category

        desc_to_use_label = {}
        for main_category, subcategories in usage_descriptions.items():
            for category, details in subcategories.items():
                if "subclasses" in details:
                    for subclass, description in details["subclasses"].items():
                        desc_to_use_label[description] = subclass
                if "description" in details:
                    desc_to_use_label[details["description"]] = category

    ranked = {}
    for i in range(len(node_names)):
        key = node_names[i]
        text = node_texts[i]
        if key.startswith("COV"):
            text = desc_to_cov_label.get(text, text)
            #print(text)
        elif key.startswith("USE"):
            text = desc_to_use_label.get(text, text)
            #print(text)

        ranked[key] = {
            "text": text,
            "score": round(full_pagerank_scores[i], 5)
        }

    gold_caption_ranks = {}

    for sim_img, node_idxs in gold_caption_mappings.items():
        idx_score_pairs = [(j, full_pagerank_scores[idx]) for j, idx in enumerate(node_idxs)]
        sorted_by_score = sorted(idx_score_pairs, key=lambda x: x[1], reverse=True)
        gold_caption_ranks[sim_img] = [j for j, _ in sorted_by_score]

    retrieved_caption_ranks = {}

    for sim_img, node_idxs in retrieved_caption_mappings.items():
        idx_score_pairs = [(j, full_pagerank_scores[idx]) for j, idx in enumerate(node_idxs)]
        sorted_by_score = sorted(idx_score_pairs, key=lambda x: x[1], reverse=True)
        retrieved_caption_ranks[sim_img] = [j for j, _ in sorted_by_score]

    return ranked, gold_caption_ranks, retrieved_caption_ranks

def reformat_pagerank_output(ranked_dict, original_data, use_classification):
    # Captions
    cap_texts = []
    cap_scores = []
    # Images
    img_ids = []
    img_scores = []
    # Coverage
    cov_labels = []
    cov_scores = []
    # Usage
    use_labels = []
    use_scores = []

    # Organizar nós por tipo com base no prefixo
    for key, value in sorted(ranked_dict.items(), key=lambda x: x[1]['score'], reverse=True):
        text = value["text"]
        score = value["score"]
        if key.startswith("CAP"):
            cap_texts.append(text)
            cap_scores.append(score)
        elif key.startswith("IMGCAP"):
            img_id = key.split("_", 1)[1]
            img_ids.append(img_id)
            img_scores.append(score)
        elif key.startswith("COV"):
            cov_labels.append(text)
            cov_scores.append(score)
        elif key.startswith("USE"):
            use_labels.append(text)
            use_scores.append(score)

    if use_classification:
        # Reconstruir estrutura idêntica ao JSON original
        return {
            "captions": {
                "retrieved": cap_texts,
                "top_10": cap_texts[:10],
                "scores": cap_scores[:10],
                "gt": original_data["captions"]["gt"]
            },
            "images": {
                "retrieved": img_ids,
                "top_10": img_ids[:10],
                "scores": img_scores[:10]
            },
            "classification": {
                "top_coverage_labels": cov_labels,
                "top_coverage_scores": cov_scores,
                "top_usage_labels": use_labels,
                "top_usage_scores": use_scores
            }
        }
    else:
        return {
            "captions": {
                "retrieved": cap_texts,
                "top_10": cap_texts[:10],
                "scores": cap_scores[:10],
                "gt": original_data["captions"]["gt"]
            },
            "images": {
                "retrieved": img_ids,
                "top_10": img_ids[:10],
                "scores": img_scores[:10]
            }
        }

@torch.no_grad()
def main(args):
    
    few_shot_data, coverage_descriptions, usage_descriptions, datastore = load_inputs(
        args.few_shot_input, args.coverage_descriptions, args.usage_descriptions, args.datastore_json
    )
    print("Dados carregados com sucesso.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    #model, preprocess = open_clip.create_model_from_pretrained('hf-hub:joaodaniel/RS-M-CLIP')
    #model.eval().to(device)
    #tokenizer = open_clip.get_tokenizer('hf-hub:joaodaniel/RS-M-CLIP')

    model, tokenizer = utils.load_clip(args.visual_model)
    model = torch.nn.DataParallel(model)
    model = model.to(device).eval()

    print("Use Classification")
    print(args.use_classification)

    # Ajuste dos argumentos necessários para poder usar funções e métodos do ficheiro data e afins
    args.language = 'caption' 
    args.multilingual = True 
    args.use_chat_template = True
    args.is_open_clip_model = utils.check_if_open_clip_model(args.visual_model) # bool
    sampler = None
    args.workers = 4

    ret_datasets = []
    datastore_datasets = ["NWPU", "RSICD_ORIGINAL", "UCM_ORIGINAL", "Sydney_ORIGINAL"]
    args.dataset_test_original = args.dataset

    for dataset_name in datastore_datasets:
      print(dataset_name)
      args.dataset = [dataset_name]
      d = f_data.get_retrieval_dataset(args, 'train', process_cap=False)
      ret_datasets.append(d)
    
    args.datastore_multiple_datasets = datastore_datasets
    
    all_train_dataset = torch.utils.data.ConcatDataset(ret_datasets)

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
            collate_fn=collate_pil_images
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
    
    train_image_embeds = []
    for image, img_id in tqdm(train_loader):
        if 'jina' in args.visual_model.lower():
            # Jina espera lista de PIL images e task explícito
            image_embed = model.module.encode_image(images=image, task="retrieval")
            image_embed = torch.stack(image_embed)
        elif 'siglip' in args.visual_model.lower():
            # Garantir que é lista de PIL.Image
            inputs = tokenizer(images=image, return_tensors="pt").to(device)
            image_embed = model.module.get_image_features(**inputs)
        elif args.is_open_clip_model:
            image = image.to(device)
            image_embed = model.module.encode_image(image)
        else:
            image = image.to(device)
            image_embed = model.module.get_image_features(image)

        image_embed /= image_embed.norm(dim=-1, keepdim=True)
        train_image_embeds.append(image_embed.detach().cpu())

    all_image_embed = torch.cat(train_image_embeds, dim=0)

    image_name_to_index = {}
    for idx in range(len(all_train_dataset)):
        img_name = get_image(all_train_dataset, idx, args)
        image_name_to_index[img_name] = idx
        #print(img_name)

    # Generate embeddings for test images (input images)
    print("Generating embeddings for test images...")
    args.dataset = [args.dataset_test_original]
    test_dataset = f_data.get_retrieval_dataset(args, 'test', process_cap=False)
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
            collate_fn=collate_pil_images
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

    test_image_embeds = []
    test_image_names = []

    for i, (image, img_id) in enumerate(tqdm(test_loader)):
        if 'jina' in args.visual_model.lower():
            # Jina espera lista de PIL images e task explícito
            image_embed = model.module.encode_image(images=image, task="retrieval")
            image_embed = torch.stack(image_embed)
        elif 'siglip' in args.visual_model.lower():
            # Garantir que é lista de PIL.Image
            inputs = tokenizer(images=image, return_tensors="pt").to(device)
            image_embed = model.module.get_image_features(**inputs)
        elif args.is_open_clip_model:
            image = image.to(device)
            image_embed = model.module.encode_image(image)
        else:
            image = image.to(device)
            image_embed = model.module.get_image_features(image)
        image_embed /= image_embed.norm(dim=-1, keepdim=True)
        test_image_embeds.append(image_embed.detach().cpu())

        # Recuperar nome formatado da imagem
        for b in range(len(img_id)):
            img_idx = i * test_loader.batch_size + b
            img_name = get_image(test_dataset, img_idx, args, False)
            test_image_names.append(img_name)

    all_test_embeds = torch.cat(test_image_embeds, dim=0)
    test_image_name_to_embed = {
        name: all_test_embeds[i].to(device) for i, name in enumerate(test_image_names)
    }
    args.dataset = args.dataset_test_original
    #print("Keys in test_image_name_to_embed (first 10):", list(test_image_name_to_embed.keys())[:10])
    output = {}
    gold_output = {}
    for img_id, data in tqdm(few_shot_data.items()):
        if "threshold" in img_id.lower():
            output[img_id] = data
            continue
        #print(f"Processando imagem {img_id}...")
        input_image_embed = test_image_name_to_embed[img_id].to(device)
        ranked, gold_caption_ranks, retrieved_caption_ranks = apply_pagerank_for_image(
            img_id, data, coverage_descriptions, usage_descriptions, datastore,
            model, tokenizer, device, all_image_embed, image_name_to_index, input_image_embed, args.use_classification, args.is_open_clip_model, args)
        output[img_id] = reformat_pagerank_output(ranked, data, args.use_classification)
        # Apenas guardar a ordem final das similar images
        reranked_similar_images = output[img_id]["images"]["top_10"]

        # Reordenar o dicionário das gold captions com base nesta nova ordem
        reordered_gold_caption_ranks = {
            img: gold_caption_ranks[img] for img in reranked_similar_images if img in gold_caption_ranks
        }
        reordered_retrieved_caption_ranks = {
            img: retrieved_caption_ranks[img] for img in reranked_similar_images if img in retrieved_caption_ranks
        }

        gold_output[img_id] = {
            "images": reranked_similar_images,
            "gold_caption_orders": reordered_gold_caption_ranks,
            "retrieved_caption_orders": reordered_retrieved_caption_ranks
        }


    output_dir = os.path.join(args.output_path_dir, "reranked_few_shot_prompts")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    output_path = os.path.join(
        output_dir,
        f'{args.dataset}_reranked_test_retrieved_p{args.thresh_few_shot}_k10_SigLIP_FT_Class{args.use_classification}_datastore_NWPU_RSICD_ORIGINAL_UCM_ORIGINAL_Sydney_ORIGINAL.json'
    )

    json.dump(output, open(output_path, "w"), indent=2, ensure_ascii=False)
    print(f"Output guardado em {output_path}")

    gold_output_path = os.path.join(
        output_dir,
        f'{args.dataset}_reranked_SigLIP_FT_Class{args.use_classification}_k10_gold_caption_orders.json'
    )
    json.dump(gold_output, open(gold_output_path, "w"), indent=2, ensure_ascii=False)
    print(f"Gold caption orders guardado em {gold_output_path}")

if __name__ == "__main__":
    args = check_args(sys.argv[1:])
    main(args)