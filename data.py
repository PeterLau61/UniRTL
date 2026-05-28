import torch
from torch.utils.data import Dataset
from typing import Callable, Optional, List
from torch_geometric.data import Data
import random

    
def convert_batch_to_text_input_format(batch: dict, tokenizer, mask_ratio=0.2) -> dict:
    input_ids_list = []
    attention_mask_list = []
    labels_list = []
    next_sentence_label_list = []

    mask_token_id = tokenizer.mask_token_id
    pad_token_id = tokenizer.pad_token_id
    
    for i in range(len(batch["codes"])):
        code = batch["codes"][i]
        desc = batch["descriptions"][i]

        desc_tokens = tokenizer.tokenize(desc)
        code_tokens = tokenizer.tokenize(code)
        
        all_tokens = (
            [tokenizer.cls_token] 
            + desc_tokens 
            + [tokenizer.sep_token] 
            + code_tokens 
            + [tokenizer.sep_token]
        )
        input_ids = tokenizer.convert_tokens_to_ids(all_tokens)
        seq_len = len(input_ids)
        
        code_start = len(desc_tokens) + 2
        code_end = code_start + len(code_tokens)
        
        labels = [-100] * seq_len
        
        code_token_indices = list(range(code_start, code_end))
        if code_token_indices:  
            num_mask = max(1, int(mask_ratio * len(code_token_indices)))
            mask_indices = random.sample(code_token_indices, num_mask)

            for pos in mask_indices:
                original_id = input_ids[pos]
                labels[pos] = original_id  
                
                rand = random.random()
                if rand < 0.8:  
                    input_ids[pos] = mask_token_id
                elif rand < 0.9:  
                    input_ids[pos] = random.randint(0, tokenizer.vocab_size - 1)

        attention_mask = [1] * seq_len

        input_ids_list.append(input_ids)
        attention_mask_list.append(attention_mask)
        labels_list.append(labels)
        next_sentence_label_list.append(torch.tensor(1))

    max_length = max(len(seq) for seq in input_ids_list)
    
    padded_input_ids = []
    padded_attention_mask = []
    padded_labels = []
    
    for input_ids, attn_mask, labels in zip(input_ids_list, attention_mask_list, labels_list):
        pad_len = max_length - len(input_ids)
        padded_input_ids.append(input_ids + [pad_token_id] * pad_len)
        padded_attention_mask.append(attn_mask + [0] * pad_len)
        padded_labels.append(labels + [-100] * pad_len)

    input_ids_tensor = torch.tensor(padded_input_ids, dtype=torch.long)
    attention_mask_tensor = torch.tensor(padded_attention_mask, dtype=torch.long)
    labels_tensor = torch.tensor(padded_labels, dtype=torch.long)
    next_sentence_label_tensor = torch.stack(next_sentence_label_list)

    return {
        "input_ids": input_ids_tensor,
        "attention_mask": attention_mask_tensor,
        "labels": labels_tensor,
        "next_sentence_label": next_sentence_label_tensor
    }

def convert_batch_to_unirtl_input_format(batch: dict, tokenizer, mask_ratio=0.2) -> dict:
    input_ids_list = []
    attention_mask_list = []
    graphs_list = []
    labels_list = []
    next_sentence_label_list = []

    mask_token_id = tokenizer.mask_token_id
    pad_token_id = tokenizer.pad_token_id

    for i in range(len(batch["codes"])):
        code = batch["codes"][i]
        desc = batch["descriptions"][i]
        graph = batch["graphs"][i]

        desc_tokens = tokenizer.tokenize(desc)
        code_tokens = tokenizer.tokenize(code)

        all_tokens = (
            [tokenizer.cls_token] 
            + desc_tokens 
            + [tokenizer.sep_token] 
            + code_tokens 
            + [tokenizer.sep_token]
        )
        input_ids = tokenizer.convert_tokens_to_ids(all_tokens)
        seq_len = len(input_ids)

        desc_start = 1
        desc_end = desc_start + len(desc_tokens)

        code_start = len(desc_tokens) + 2
        code_end = code_start + len(code_tokens)

        labels = [-100] * seq_len

        maskable_positions = []
        maskable_positions.extend(range(desc_start, desc_end))
        maskable_positions.extend(range(code_start, code_end))

        if maskable_positions:
            num_mask = max(1, int(mask_ratio * len(maskable_positions)))
            mask_indices = random.sample(maskable_positions, num_mask)

            for pos in mask_indices:
                original_id = input_ids[pos]
                labels[pos] = original_id  
                
                rand = random.random()
                if rand < 0.8:  
                    input_ids[pos] = mask_token_id
                elif rand < 0.9:  
                    input_ids[pos] = random.randint(0, tokenizer.vocab_size - 1)
        
        attention_mask = [1] * seq_len
        
        input_ids_list.append(input_ids)
        attention_mask_list.append(attention_mask)
        graphs_list.append(graph)
        labels_list.append(labels)
        next_sentence_label_list.append(torch.tensor(1))
    
    max_length = max(len(seq) for seq in input_ids_list)
    
    padded_input_ids = []
    padded_attention_mask = []
    padded_labels = []
    
    for input_ids, attn_mask, labels in zip(input_ids_list, attention_mask_list, labels_list):
        pad_len = max_length - len(input_ids)
        padded_input_ids.append(input_ids + [pad_token_id] * pad_len)
        padded_attention_mask.append(attn_mask + [0] * pad_len)
        padded_labels.append(labels + [-100] * pad_len)
    
    input_ids_tensor = torch.tensor(padded_input_ids, dtype=torch.long)
    attention_mask_tensor = torch.tensor(padded_attention_mask, dtype=torch.long)
    labels_tensor = torch.tensor(padded_labels, dtype=torch.long)
    
    next_sentence_label_tensor = torch.stack(next_sentence_label_list)
    
    return {
        "input_ids": input_ids_tensor,
        "attention_mask": attention_mask_tensor,
        "graphs": graphs_list,
        "labels": labels_tensor,
        "next_sentence_label": next_sentence_label_tensor
    }

class MultiModalDataset(Dataset):
    def __init__(self, 
                 text_data: List[dict], 
                 graph_data: Optional[List[Data]] = None, 
                 tokenizer: Optional[Callable] = None, 
                 max_text_len: Optional[int] = None, 
                 max_graph_len: Optional[int] = None, 
                 text_only: bool = False):
        self.text_only = text_only
        self.tokenizer = tokenizer
        self.max_text_len = max_text_len
        self.max_graph_len = max_graph_len
        
        self.processed_text_data = []
        self.graph_data = [] if not text_only else None
        self.sizes = []
        
        assert tokenizer is not None
        assert max_text_len is not None
        if not text_only:
            assert max_graph_len is not None
            assert graph_data is not None
            assert len(text_data) == len(graph_data)

        for idx, item in enumerate(text_data):
            code = item['code']
            desc = item['description']

            desc_tokens = tokenizer.tokenize(desc)
            desc_len = len(desc_tokens)

            if desc_len * 2 + 3 > max_text_len:
                continue

            code_tokens = tokenizer.tokenize(code)
            code_len = len(code_tokens)
            total_text_len = desc_len + code_len + 3  # [CLS] + desc + [SEP] + code + [SEP]

            if total_text_len > max_text_len:
                truncate_len = max_text_len - desc_len - 3
                if truncate_len > 0:
                    truncated_code = tokenizer.convert_tokens_to_string(
                        code_tokens[:truncate_len]
                    )
                    code = truncated_code
                    code_len = truncate_len
                else:
                    continue
            
            total_size = desc_len + code_len + 3
            if not text_only:
                graph = graph_data[idx]
                graph_size = graph.num_nodes
                total_size += graph_size
            if text_only:
                self.processed_text_data.append({
                    "code": code,
                    "description": desc,
                    "size": total_size
                })
            else:
                graph = graph_data[idx]
                graph_size = graph.num_nodes
                if graph_size > max_graph_len:
                    continue
                self.processed_text_data.append({
                    "code": code,
                    "description": desc,
                    "size": total_size
                })
                self.graph_data.append(graph)

    def __len__(self):
        return len(self.processed_text_data)

    def __getitem__(self, idx):
        item = self.processed_text_data[idx].copy()
        if not self.text_only:
            item["graph"] = self.graph_data[idx]
            
        return item

def collate_fn(batch):
    return_dict = {
        "codes": [item['code'] for item in batch],
        "descriptions": [item['description'] for item in batch],
        "sizes": [item['size'] for item in batch]
    }
    if "graph" in batch[0].keys():
        return_dict["graphs"] = [item['graph'] for item in batch]
    return return_dict


def compute_class_counts(dataset, num_classes):
    counts = torch.zeros(num_classes)
    for data in dataset:
        y = data["graph"].y[:, 0]
        for c in range(num_classes):
            counts[c] += (y == c).sum()
    return counts