# 1 adet 8X A100 40GB düğümünde GPT-2 (124M) modelini ~2.85 gibi çok iyi bir kayba kadar eğitmek için yapılandırma
# aşağıdaki gibi başlatın (örn. bir screen oturumunda) ve ~5 gün bekleyin:
# $ torchrun --standalone --nproc_per_node=8 train.py config/train_gpt2.py

wandb_log = True # Weights & Biases günlüğünü etkinleştir
wandb_project = 'owt' # Weights & Biases proje adı
wandb_run_name='gpt2-124M' # Weights & Biases çalıştırma (run) adı

# bunlar toplam yığın (batch) boyutunu ~0.5M yapar
# 12 batch_size * 1024 block_size * 5 grad_accum * 8 GPU = 491,520
batch_size = 12 # GPU başına mikro-yığın (micro-batch) boyutu
block_size = 1024 # modelin maksimum bağlam (token) uzunluğu
gradient_accumulation_steps = 5 * 8 # toplam gradyan biriktirme adım sayısı

# bu toplam token sayısını 300B yapar
max_iters = 600000 # toplam eğitim iterasyonu sayısı
lr_decay_iters = 600000 # öğrenme oranı düşüşünün tamamlanacağı iterasyon sayısı

# değerlendirme (eval) ayarları
eval_interval = 1000 # kaç iterasyonda bir doğrulama kaybı hesaplanacağı
eval_iters = 200 # her değerlendirmede kullanılacak yığın sayısı
log_interval = 10 # kaç iterasyonda bir eğitim kaybının yazdırılacağı

# ağırlık azaltımı (weight decay)
weight_decay = 1e-1 # L2 düzenlileştirme (ağırlık azaltımı) katsayısı
