```markdown
## 🛠️ Environment Preparation

The code is implemented using **PyTorch 2.4.1** with **CUDA 12.1**. We recommend using Anaconda to manage the environment.

```bash
# 1. Create the environment
conda create -n EDST python=3.8
conda activate EDST

# 2. Install PyTorch and Torchvision (CUDA 12.1)
# Note: Adjust the index-url if you are using a different CUDA version
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121

# 3. Install other dependencies
pip install -r requirements.txt

```

## 🚀 Download Pretrained Teacher Weights

As mentioned in the paper, we employ a **Swin Transformer** as the fixed teacher model for knowledge distillation.

Please download the pre-trained weights from [Google Drive Link](https://drive.google.com/file/d/1gveNkt5aCzjb5CX_DaGq_XJRvvxruxmy/view).

## 🎓 Fine-tune Swin Transformer (Teacher)

Before training our sparse model, we first fine-tune a standard Swin Transformer on the target dataset to serve as the **Teacher** for knowledge distillation.

**Usage:**

You can simply use the shell script `Train_stage1.sh` to start training, or run the python command manually:

```bash

bash Train_stage1.sh


CUDA_VISIBLE_DEVICES=0 python train.py \
  --pretrain_path /root/autodl-tmp/Single-eye-Emotion-Recognition/pretrained/swin-s-0.7.pth \
  --result_path result/swin_teacher \
  --batch_size 32 \
  --learning_rate 0.015 \
  --n_epochs 180

```

> **Note:** If you want to check or modify more training details (e.g., hyperparameters), please check `opt.py`.

## 🚀 Train Event-Driven Sparse Transformer (EDST)

After preparing the Teacher model, we train the **Student (EDST)** model from scratch.

**Usage:**

You can use `Train_stage2.sh` to start training:

```bash

bash Train_stage2.sh


CUDA_VISIBLE_DEVICES=0 python main.py \
  --pretrain_path /root/autodl-tmp/Single-eye-Emotion-Recognition/result/swin_small/save_120.pth \
  --result_path result/sparse_swin \
  --batch_size 32 \
  --learning_rate 0.015 \
  --n_epochs 180

```

> **Note:** If you want to check or modify more training details (e.g., hyperparameters), please check `opt_swin.py`.

## 📉 Evaluation

To evaluate the trained EDST model on the test set.

**Usage:**

You can use the evaluation script `infer.sh`.

```bash

bash infer.sh


CUDA_VISIBLE_DEVICES=0 python evaluation.py \
  --result_path '/root/autodl-tmp/Single-eye-Emotion-Recognition/ours_results/sparse_swin_120' \
  --inference \
  --tensorboard \
  --sample_duration 4 \
  --sample_t_stride 4 \
  --inference_sample_duration 4 \
  --test_epoch '/root/autodl-tmp/Single-eye-Emotion-Recognition/result/sparse_swin/save_120.pth'

```

For a detailed summary of the test results, you can check `read_20json_result.py`:

```bash
python read_20json_result.py
```

## 🤝 Acknowledgements

Thanks to [Dynamic Transformer](https://github.com/raoyongming/DynamicViT/tree/master) and [SEEN](https://github.com/zhanghaiwei1234/Single-eye-Emotion-Recognition) for their wonderful work and codebase.