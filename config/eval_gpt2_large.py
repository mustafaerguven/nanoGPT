# temel gpt2 modelini değerlendir
# n_layer=36, n_head=20, n_embd=1280
# 774M parametre
batch_size = 8
eval_iters = 500 # iyi bir tahmin elde etmek için daha fazla iterasyon kullan
eval_only = True
wandb_log = False
init_from = 'gpt2-large'
