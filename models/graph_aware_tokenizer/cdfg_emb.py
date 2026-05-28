import os
import json
import torch
import argparse
from torch_geometric.loader import DataLoader
import sys
sys.path.append(".")
from models.graph_aware_tokenizer.utils import *
from models.graph_aware_tokenizer.models_graph_aware_tokenizer import *


def load_model(args, load_dir):
    ckpt_path = os.path.join(load_dir, "best_model.pth")
    graph_aware_tokenizer = CdfgNN(gnn_type=args.gnn_type,
                       gnn_input_dim=33+1+32,
                       gnn_hidden_dim=args.gnn_hidden_dim,
                       gnn_output_dim=args.gnn_output_dim,
                       num_gnn_layers=args.num_gnn_layers,
                       gnn_num_heads=args.gnn_num_heads,
                       jk_mode=args.jk_mode,
                       gnn_dropout=args.gnn_dropout,
                       transformer_hidden_dim=args.transformer_hidden_dim,
                       transformer_feedforward_dim=args.transformer_feedforward_dim,
                       transformer_num_heads=args.transformer_num_heads,
                       num_transformer_layers=args.num_transformer_layers,
                       transformer_dropout=args.transformer_dropout,
                       num_classes=args.num_classes,
                       pos_enc_dim=args.k,
                       delete_node_width_embedding=args.delete_node_width_embedding,
                       edge_predictor_input_dim=1024)
    graph_aware_tokenizer.load_state_dict(torch.load(ckpt_path)['model_state_dict'])

    return graph_aware_tokenizer



def test_accuracy(args, model, val_loader, device):
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for val_batch in val_loader:
            val_batch = val_batch.to(device)
            x, edge_index, y, batch, pos_enc = val_batch.x, val_batch.edge_index, val_batch.y, val_batch.batch, val_batch.pos_enc

            target_type = y[:, 0].long()
            if args.stratified_masking:
                mask = stratified_mask(target_type, mask_ratio=args.mask_ratio).to(device)
            else:
                mask = (torch.rand(x.size(0)) < args.mask_ratio).to(device)

            if mask.sum() == 0:
                print("No nodes are masked")
                continue
            
            # forward pass
            type_logits = model(x, edge_index, batch, pos_enc, mask)

            preds = type_logits[mask == 1].argmax(dim=1)
            correct = (preds == target_type[mask == 1]).sum().item()
            total_correct += correct
            total_samples += mask.sum().item()

    acc = total_correct / total_samples
    print(f"Accuracy: {acc:.4f}")



def get_node_embeddings(args, model, val_loader, device):
    gnn_reps = []
    transformer_reps = []
    with torch.no_grad():
        for val_batch in val_loader:
            val_batch = val_batch.to(device)
            x, edge_index, batch, pos_enc = val_batch.x, val_batch.edge_index, val_batch.batch, val_batch.pos_enc
            
            gnn_rep, transformer_rep = model(x, edge_index, batch, pos_enc, mask=None, return_hidden=True)
            gnn_reps.append(gnn_rep)
            transformer_reps.append(transformer_rep)

    gnn_reps = torch.cat(gnn_reps, dim=0)
    transformer_reps = torch.cat(transformer_reps, dim=0)

    return gnn_reps, transformer_reps