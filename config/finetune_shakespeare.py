import time

out_dir = 'out-shakespeare' # ince ayar sonrası kontrol noktalarının kaydedileceği dizin
eval_interval = 5 # kaç iterasyonda bir doğrulama kaybı hesaplanacağı
eval_iters = 40 # her değerlendirmede kullanılacak yığın sayısı
wandb_log = False # Weights & Biases günlüğü; açmaktan çekinmeyin
wandb_project = 'shakespeare' # Weights & Biases proje adı
wandb_run_name = 'ft-' + str(time.time()) # zaman damgalı çalıştırma (run) adı

dataset = 'shakespeare' # data/ altındaki Shakespeare veri seti klasörü
init_from = 'gpt2-xl' # başlangıç ağırlık kaynağı; bu en büyük GPT-2 modelidir

# kontrol noktalarını yalnızca doğrulama kaybı (validation loss) iyileşirse kaydet
always_save_checkpoint = False # yalnızca en iyi doğrulama kaybında kaydetmek için False

# iterasyon başına örnek sayısı:
# 1 batch_size * 32 grad_accum * 1024 token = 32,768 token/iter
# shakespeare 301,966 token'a sahip, yani 1 epoch ~= 9.2 iter
batch_size = 1 # mikro-yığın (micro-batch) boyutu
gradient_accumulation_steps = 32 # daha büyük yığın simülasyonu için gradyan biriktirme adım sayısı
max_iters = 20 # toplam ince ayar iterasyonu sayısı

# sabit LR ile ince ayar (finetune) yap
learning_rate = 3e-5 # ince ayar için sabit öğrenme oranı
decay_lr = False # öğrenme oranı düşüşünü devre dışı bırak
