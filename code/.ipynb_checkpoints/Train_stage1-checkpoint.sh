CUDA_VISIBLE_DEVICES=0 python train.py \
  --pretrain_path /root/autodl-tmp/EDST/pretrained/swin-s-0.7.pth \
  --result_path result/swin_teacher \
  --batch_size 32 \
  --learning_rate 0.015 \
  --n_epochs 180