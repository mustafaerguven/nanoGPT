# temel gpt2 modelini değerlendir
# n_layer=12, n_head=12, n_embd=768
# 124M parametre
batch_size = 8 # değerlendirme sırasında paralel işlenecek örnek sayısı
eval_iters = 500 # iyi bir tahmin elde etmek için daha fazla iterasyon kullan
eval_only = True # eğitim yapmadan yalnızca değerlendirme çalıştırmak için True
wandb_log = False # Weights & Biases günlüğünü devre dışı bırak
init_from = 'gpt2' # değerlendirilecek ön-eğitimli GPT-2 model varyantı
