#! /bin/bash

export CUDA_VISIBLE_DEVICES=0,1
export NCCL_P2P_LEVEL=NVL

num_gpus=2
per_device_batch_size=16
max_text_len=512
max_graph_len=512
text_mask_ratio=0.2
epochs=300
graph_mask_prob=0.2
bert_model_id=ckpts/text_code_alignment/best
model_type=roberta
save_path=ckpts/UniRTL
graph_loss_type=cb_focal

torchrun --nproc_per_node $num_gpus  --master_port 15666 language_graph_pretrain.py \
     --per_device_batch_size $per_device_batch_size \
     --bert_model_id $bert_model_id \
     --model_type $model_type \
     --cdfgnn_model_path models/graph_aware_tokenizer/unirtl_structrtl_ckpt \
     --max_text_len $max_text_len \
     --max_graph_len $max_graph_len \
     --text_mask_ratio $text_mask_ratio \
     --num_node_classes 33 \
     --graph_mask_prob $graph_mask_prob \
     --epochs $epochs \
     --learning_rate 8e-5 \
     --save_path $save_path \
     --log_steps 20 \
     --grad_clip 1.0 \
     --weight_decay 0.01 \
     --val_split_ratio 0.1  \
     --lr_scheduler_type cosine \
     --gradient_accumulation_steps 8 \
     --graph_loss_type $graph_loss_type