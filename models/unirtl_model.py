import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch.nn.utils.rnn import pad_sequence
from dataclasses import dataclass
import torch.nn.functional as F
from transformers import BertConfig, RobertaConfig
import os
import json
import warnings
import sys
sys.path.append(".")

from models.bert_new import BertForPreTrainingWithMlmAndNspWithGraph
from models.roberta_new import RobertaForMaskedLMWithGraph
from models.graph_aware_tokenizer.cdfg_emb import CdfgNN

class ClassBalancedFocalLoss(nn.Module):
    def __init__(self, samples_per_class, beta=0.9999, gamma=2.0, ignore_index=-100):
        super().__init__()
        effective_num = 1.0 - torch.pow(beta, samples_per_class)
        weights = (1.0 - beta) / (effective_num + 1e-8)
        self.weights = weights / weights.sum() * len(samples_per_class)  # Normalize
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        # Create mask for valid targets (ignore_index targets are excluded)
        mask = targets != self.ignore_index
        valid_targets = targets[mask]
        valid_logits = logits[mask]

        if valid_targets.numel() == 0:  # Handle case where all targets are ignored
            return torch.tensor(0., device=logits.device, requires_grad=True)

        ce = F.cross_entropy(valid_logits, valid_targets, reduction='none', weight=None)
        pt = torch.exp(-ce)
        focal = (1 - pt) ** self.gamma
        class_weight = self.weights.to(logits.device)[valid_targets]
        loss = class_weight * focal * ce
        
        return loss.mean()

class UniRTLConfig:
    def __init__(self, 
                 bert_config: BertConfig | RobertaConfig = None,
                 cdfgnn_config: dict = None,
                 num_node_classes: int = 32,
                 graph_mask_prob: float = 0.15,
        ):
        self.bert_config = bert_config
        self.cdfgnn_config = cdfgnn_config
        self.num_node_classes = num_node_classes
        self.graph_mask_prob = graph_mask_prob
    
    def save_pretrained(self, save_directory):
        os.makedirs(save_directory, exist_ok=True)

        config_dict = {
            "bert_config": self.bert_config.to_dict(),
            "cdfgnn_config": self.cdfgnn_config,
            "num_node_classes": self.num_node_classes,
            "graph_mask_prob": self.graph_mask_prob
        }

        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(config_dict, f, indent=4)
    
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path):
        config_path = os.path.join(pretrained_model_name_or_path, "config.json")
        with open(config_path, "r") as f:
            config_dict = json.load(f)

        bert_config_dict = config_dict["bert_config"]
        if bert_config_dict:
            model_type = bert_config_dict.get("model_type", "bert")
            if model_type == "bert":
                bert_config = BertConfig.from_dict(bert_config_dict)
            else:
                bert_config = RobertaConfig.from_dict(bert_config_dict)
        else:
            bert_config = None
        
        return cls(
            bert_config=bert_config,
            cdfgnn_config=config_dict.get("cdfgnn_config", {}),
            num_node_classes=config_dict["num_node_classes"],
            graph_mask_prob=config_dict["graph_mask_prob"]
        )

@dataclass
class UniRTLOutput:
    text_loss: torch.FloatTensor = None
    graph_loss: torch.FloatTensor = None
    loss: torch.FloatTensor = None
    graph_accuracy: torch.FloatTensor = None

class UniRTL(nn.Module):
    def __init__(self, 
                 bert_model, 
                 cdfgnn, 
                 num_node_classes=32, 
                 graph_mask_prob=0.15, 
                 graph_loss_type="cb_focal", 
                 class_counts=None):
        super().__init__()
        self.bert_model = bert_model
        self.cdfgnn = cdfgnn
        self.graph_mask_prob = graph_mask_prob
        if graph_loss_type == "cb_focal" and class_counts is None:
            raise ValueError("when using class balanced focal loss, class counts should not be None")
        self.graph_loss_fn = (ClassBalancedFocalLoss(class_counts, beta=0.9999, gamma=2.0, ignore_index=-100)
                if graph_loss_type == "cb_focal"
                else nn.CrossEntropyLoss(ignore_index=-100))

        self.mask_embedding = nn.Parameter(torch.randn(1, self.cdfgnn.transformer_hidden_dim))

        self.mlp_input_dim = self.cdfgnn.transformer_hidden_dim
        self.mlp_output_dim = self.bert_model.config.hidden_size
        self.mlp = nn.Linear(self.mlp_input_dim, self.mlp_output_dim)

        self.pos_enc_mapping_mlp = nn.Linear(16, self.mlp_input_dim)

        self.node_classifier = nn.Linear(self.bert_model.config.hidden_size, num_node_classes)

        self.ln_layer1 = nn.LayerNorm(self.mlp_input_dim)
        self.ln_layer2 = nn.LayerNorm(self.mlp_input_dim)

    def forward(self, batch):
        graphs = batch["graphs"]
        pyg_batch = Batch.from_data_list(graphs).to(batch["input_ids"].device)

        _, node_embeddings = self.cdfgnn(
            pyg_batch.x, 
            pyg_batch.edge_index, 
            pyg_batch.batch, 
            pyg_batch.pos_enc,
            mask=None,
            return_hidden=True
        )
        
        graph_embeddings_list = []
        graph_pos_enc_list = []
        graph_labels_list = []
        unique_graphs = torch.unique(pyg_batch.batch, sorted=True)
        for graph_id in unique_graphs:
            mask = (pyg_batch.batch == graph_id)
            graph_embeddings_list.append(node_embeddings[mask])
            graph_pos_enc_list.append(pyg_batch.pos_enc[mask])
            graph_labels_list.append(pyg_batch.y[mask][:, 0].long())

        masked_graph_embeddings_list = []
        padded_labels_list = []  
        mask_matrices = []
        
        for i, (emb, pos_enc, labels) in enumerate(zip(
            graph_embeddings_list, 
            graph_pos_enc_list,
            graph_labels_list
        )):
            num_nodes = emb.size(0)
            device = emb.device

            mask_matrix = torch.rand(num_nodes, device=device) < self.graph_mask_prob
            mask_matrix = mask_matrix.float()

            mask_expanded = mask_matrix.unsqueeze(1)
            masked_emb = emb * (1 - mask_expanded) + self.mask_embedding * mask_expanded

            masked_emb = self.ln_layer1(masked_emb) + self.ln_layer2(self.pos_enc_mapping_mlp(pos_enc))

            graph_labels = torch.full((num_nodes,), -100, dtype=torch.long, device=device)
            graph_labels[mask_matrix.bool()] = labels[mask_matrix.bool()]
            
            masked_graph_embeddings_list.append(masked_emb)
            padded_labels_list.append(graph_labels)
            mask_matrices.append(mask_matrix)

        padded_graph_embeddings = pad_sequence(
            masked_graph_embeddings_list, 
            batch_first=True, 
            padding_value=0.0
        )
        padded_labels = pad_sequence(
            padded_labels_list, 
            batch_first=True, 
            padding_value=-100  
        )

        graph_attention_mask = torch.zeros_like(padded_graph_embeddings[:, :, 0], dtype=torch.long)
        for i, emb in enumerate(masked_graph_embeddings_list):
            graph_attention_mask[i, :emb.size(0)] = 1

        graph_embeds = self.mlp(padded_graph_embeddings)

        bert_inputs = {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
            "graph_embeds": graph_embeds,
            "graph_attention_mask": graph_attention_mask,
        }

        if "token_type_ids" in batch:
            bert_inputs["token_type_ids"] = batch["token_type_ids"]
        if "position_ids" in batch:
            bert_inputs["position_ids"] = batch["position_ids"]
        if "labels" in batch:
            bert_inputs["labels"] = batch["labels"]
        if "next_sentence_label" in batch:
            bert_inputs["next_sentence_label"] = batch["next_sentence_label"]

        bert_outputs = self.bert_model(**bert_inputs, output_hidden_states=True)
        text_loss = bert_outputs.loss

        last_hidden_state = bert_outputs.hidden_states[-1]

        text_len = batch["input_ids"].size(1)
        graph_hidden = last_hidden_state[:, text_len:text_len + graph_embeds.size(1), :]

        graph_logits = self.node_classifier(graph_hidden)

        flat_logits = graph_logits.view(-1, graph_logits.size(-1))
        flat_labels = padded_labels.view(-1)

        graph_loss = self.graph_loss_fn(
            flat_logits, 
            flat_labels
        )

        mask_indices = (flat_labels != -100)
        if mask_indices.any():
            preds = torch.argmax(flat_logits[mask_indices], dim=-1)
            targets = flat_labels[mask_indices]
            graph_accuracy = (preds == targets).float().mean()
        else:
            graph_accuracy = torch.tensor(0.0, device=flat_logits.device)

        total_loss = text_loss + graph_loss
        
        return UniRTLOutput(
            text_loss=text_loss,
            graph_loss=graph_loss,
            loss=total_loss,
            graph_accuracy=graph_accuracy
        )
        
    def save_pretrained(self, save_directory):
        os.makedirs(save_directory, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(save_directory, "pytorch_model.bin"))

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path):
        config = UniRTLConfig.from_pretrained(pretrained_model_name_or_path)
        if config.bert_config:
            model_type = config.bert_config.model_type
            if model_type == "bert":
                bert_model = BertForPreTrainingWithMlmAndNspWithGraph(config.bert_config)
            else:
                bert_model = RobertaForMaskedLMWithGraph(config.bert_config)
        else:
            raise ValueError("BERT configuration lacked.")

        cdfgnn = CdfgNN(gnn_type=config.cdfgnn_config["gnn_type"],
                   gnn_input_dim=33+1+32,
                   gnn_hidden_dim=config.cdfgnn_config["gnn_hidden_dim"],
                   gnn_output_dim=config.cdfgnn_config["gnn_output_dim"],
                   num_gnn_layers=config.cdfgnn_config["num_gnn_layers"],
                   gnn_num_heads=config.cdfgnn_config["gnn_num_heads"],
                   jk_mode=config.cdfgnn_config["jk_mode"],
                   gnn_dropout=config.cdfgnn_config["gnn_dropout"],
                   transformer_hidden_dim=config.cdfgnn_config["transformer_hidden_dim"],
                   transformer_feedforward_dim=config.cdfgnn_config["transformer_feedforward_dim"],
                   transformer_num_heads=config.cdfgnn_config["transformer_num_heads"],
                   num_transformer_layers=config.cdfgnn_config["num_transformer_layers"],
                   transformer_dropout=config.cdfgnn_config["transformer_dropout"],
                   num_classes=config.cdfgnn_config["num_classes"],
                   pos_enc_dim=config.cdfgnn_config["k"],
                   delete_node_width_embedding=config.cdfgnn_config["delete_node_width_embedding"],
                   edge_predictor_input_dim=1024)

        model = cls(
            bert_model=bert_model,
            cdfgnn=cdfgnn,
            num_node_classes=config.num_node_classes,
            graph_mask_prob=config.graph_mask_prob,
            graph_loss_type="ce"
        )

        model_file = os.path.join(pretrained_model_name_or_path, "pytorch_model.bin")
        if os.path.exists(model_file):
            state_dict = torch.load(model_file, weights_only=False, map_location="cpu")
            model.load_state_dict(state_dict)
        else:
            raise FileNotFoundError(f"model file not found: {model_file}")
        
        return model


    def inference(
        self, 
        batch: dict, 
        data_type: str
    ) -> torch.Tensor:
        device = next(self.parameters()).device
        if data_type in ["graph", "text_graph"]:
            graphs = batch["graphs"]
            pyg_batch = Batch.from_data_list(graphs).to(device)
            _, node_embeddings = self.cdfgnn(
                pyg_batch.x, 
                pyg_batch.edge_index, 
                pyg_batch.batch, 
                pyg_batch.pos_enc,
                mask=None,
                return_hidden=True
            )
            graph_embeddings_list = []
            graph_pos_enc_list = []
            unique_graphs = torch.unique(pyg_batch.batch, sorted=True)
            for graph_id in unique_graphs:
                mask = (pyg_batch.batch == graph_id)
                graph_embeddings_list.append(node_embeddings[mask])
                graph_pos_enc_list.append(pyg_batch.pos_enc[mask])
            for i, (emb, pos_enc) in enumerate(zip(graph_embeddings_list, graph_pos_enc_list)):
                graph_embeddings_list[i] = self.ln_layer1(emb) + self.ln_layer2(self.pos_enc_mapping_mlp(pos_enc)) # apply layer normalization

            padded_graph_embeddings = pad_sequence(
                graph_embeddings_list, 
                batch_first=True, 
                padding_value=0.0
            )
            graph_attention_mask = torch.zeros(
                len(graph_embeddings_list), 
                padded_graph_embeddings.size(1), 
                dtype=torch.long, device=device
            )
            for i, emb in enumerate(graph_embeddings_list):
                graph_attention_mask[i, :emb.size(0)] = 1

            graph_embeds = self.mlp(padded_graph_embeddings)
        else:
            batch_size = batch["input_ids"].size(0)
            graph_embeds = torch.zeros(
                batch_size, 0, self.mlp_output_dim, device=device
            )
            graph_attention_mask = torch.zeros(
                batch_size, 0, dtype=torch.long, device=device
            )

        if data_type in ["text", "text_graph"]:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch.get("token_type_ids", None)
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)
        else:  
            batch_size = len(batch["graphs"])
            model_type = self.bert_model.config.model_type
            cls_token_id = 0 if model_type == "roberta" else 101
            
            input_ids = torch.full(
                (batch_size, 1), cls_token_id, 
                dtype=torch.long, device=device
            )
            attention_mask = torch.ones(
                (batch_size, 1), dtype=torch.long, device=device
            )
            token_type_ids = None
        bert_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "graph_embeds": graph_embeds,
            "graph_attention_mask": graph_attention_mask,
        }
        if token_type_ids is not None:
            bert_inputs["token_type_ids"] = token_type_ids
        bert_outputs = self.bert_model(**bert_inputs, output_hidden_states=True)
        last_hidden_state = bert_outputs.hidden_states[-1]

        if data_type == "text":
            return last_hidden_state[:, 0, :]
        
        elif data_type == "graph":
            text_len = input_ids.size(1)  
            graph_hidden = last_hidden_state[:, text_len:, :]

            mask = graph_attention_mask.unsqueeze(-1)  # [B, N, 1]
            masked_hidden = graph_hidden * mask.float()

            num_nodes = torch.sum(graph_attention_mask, dim=1, keepdim=True)  # [B, 1]

            graph_rep = torch.sum(masked_hidden, dim=1) / num_nodes.clamp(min=1e-9)
            return graph_rep
        
        else:  # text_graph
            return last_hidden_state[:, 0, :]
        