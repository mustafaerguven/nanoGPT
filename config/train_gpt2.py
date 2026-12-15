# 1 adet 8X A100 40GB düğümünde GPT-2 (124M) modelini ~2.85 gibi çok iyi bir kayba kadar eğitmek için yapılandırma
# aşağıdaki gibi başlatın (örn. bir screen oturumunda) ve ~5 gün bekleyin:
# $ torchrun --standalone --nproc_per_node=8 train.py config/train_gpt2.py

wandb_log = True
wandb_project = 'owt'
wandb_run_name='gpt2-124M'

# bunlar toplam yığın (batch) boyutunu ~0.5M yapar
# 12 batch_size * 1024 block_size * 5 grad_accum * 8 GPU = 491,520
batch_size = 12
block_size = 1024
gradient_accumulation_steps = 5 * 8

# bu toplam token sayısını 300B yapar
max_iters = 600000
lr_decay_iters = 600000

# değerlendirme (eval) ayarları
eval_interval = 1000
eval_iters = 200
log_interval = 10

# ağırlık azaltımı (weight decay)
weight_decay = 1e-1
