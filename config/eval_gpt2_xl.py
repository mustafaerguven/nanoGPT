# temel gpt2 modelini değerlendir
# n_layer=48, n_head=25, n_embd=1600
# 1558M parametre
batch_size = 8
eval_iters = 500 # iyi bir tahmin elde etmek için daha fazla iterasyon kullan
eval_only = True
wandb_log = False
init_from = 'gpt2-xl'
