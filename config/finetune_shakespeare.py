import time

out_dir = 'out-shakespeare'
eval_interval = 5
eval_iters = 40
wandb_log = False # açmaktan çekinmeyin
wandb_project = 'shakespeare'
wandb_run_name = 'ft-' + str(time.time())

dataset = 'shakespeare'
init_from = 'gpt2-xl' # bu en büyük GPT-2 modelidir

# kontrol noktalarını yalnızca doğrulama kaybı (validation loss) iyileşirse kaydet
always_save_checkpoint = False

# iterasyon başına örnek sayısı:
# 1 batch_size * 32 grad_accum * 1024 token = 32,768 token/iter
# shakespeare 301,966 token'a sahip, yani 1 epoch ~= 9.2 iter
batch_size = 1
gradient_accumulation_steps = 32
max_iters = 20

# sabit LR ile ince ayar (finetune) yap
learning_rate = 3e-5
decay_lr = False
