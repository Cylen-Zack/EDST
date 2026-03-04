CUDA_VISIBLE_DEVICES=0 python main.py \
  --pretrain_path /root/autodl-tmp/EDST/result/swin_teacher/save_120.pth \
  --result_path result/sparse_swin \
  --batch_size 32 \
  --learning_rate 0.015 \
  --n_epochs 180