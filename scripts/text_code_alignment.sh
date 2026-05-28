#! /bin/bash

export NCCL_P2P_DISABLE=1

num_gpus=4
per_device_batch_size=32
max_text_len=512
mask_ratio=0.2
epochs=5
save_path=ckpts/text_code_alignment
bert_model_id=microsoft/codebert-base-mlm
gradient_accumulation_steps=8

export CUDA_VISIBLE_DEVICES=0,1,2,3

torchrun --nproc_per_node $num_gpus language_pretrain.py \
     --per_device_batch_size $per_device_batch_size \
     --bert_model_id $bert_model_id \
     --max_text_len $max_text_len \
     --mask_ratio $mask_ratio \
     --epochs $epochs \
     --learning_rate 8e-5 \
     --save_path $save_path \
     --log_steps 20 \
     --grad_clip 1.0 \
     --weight_decay 0.01 \
     --val_split_ratio 0.03  \
     --lr_scheduler_type cosine \
     --gradient_accumulation_steps $gradient_accumulation_steps