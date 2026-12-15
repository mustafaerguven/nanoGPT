# minyatür karakter düzeyinde shakespeare modeli eğit
# hata ayıklama ve macbook gibi cihazlarda denemeler için iyidir

out_dir = 'out-shakespeare-char'
eval_interval = 250 # aşırı öğrenme (overfit) yapacağımız için sık tut
eval_iters = 200
log_interval = 10 # çok sık yazdırma

# bu küçük veri setinde aşırı öğrenme bekliyoruz, bu yüzden yalnızca val iyileştiğinde kaydet
always_save_checkpoint = False

wandb_log = False # isterseniz komut satırından geçersiz kılın
wandb_project = 'shakespeare-char'
wandb_run_name = 'mini-gpt'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256 # en fazla 256 önceki karakterlik bağlam

# bebek GPT modeli :)
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

learning_rate = 1e-3 # küçük ağlarda biraz daha yüksek tutabiliriz
max_iters = 5000
lr_decay_iters = 5000 # genellikle max_iters ile eşit yapın
min_lr = 1e-4 # genellikle learning_rate / 10
beta2 = 0.99 # iterasyon başına token sayısı az olduğu için biraz daha büyük yapın

warmup_iters = 100 # potansiyel olarak çok gerekli değil

# macbook'ta şunları da ekleyin
# device = 'cpu'  # yalnızca cpu üzerinde çalıştır
# compile = False # modeli torch ile derleme
