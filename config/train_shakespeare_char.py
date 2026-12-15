# minyatür karakter düzeyinde shakespeare modeli eğit
# hata ayıklama ve macbook gibi cihazlarda denemeler için iyidir

out_dir = 'out-shakespeare-char' # kontrol noktalarının ve çıktıların kaydedileceği dizin
eval_interval = 250 # kaç iterasyonda bir değerlendirme yapılacağı (aşırı öğrenme yapacağımız için sık tut)
eval_iters = 200 # her değerlendirmede kullanılacak yığın sayısı
log_interval = 10 # kaç iterasyonda bir eğitim kaybının yazdırılacağı (çok sık yazdırma)

# bu küçük veri setinde aşırı öğrenme bekliyoruz, bu yüzden yalnızca val iyileştiğinde kaydet
always_save_checkpoint = False # False ise yalnızca doğrulama kaybı iyileştiğinde kontrol noktası kaydedilir

wandb_log = False # Weights & Biases günlüğü; isterseniz komut satırından geçersiz kılın
wandb_project = 'shakespeare-char' # Weights & Biases proje adı
wandb_run_name = 'mini-gpt' # Weights & Biases çalıştırma (run) adı

dataset = 'shakespeare_char' # data/ altındaki karakter düzeyinde Shakespeare veri seti klasörü
gradient_accumulation_steps = 1 # gradyan biriktirme adım sayısı
batch_size = 64 # her adımda paralel işlenecek örnek sayısı
block_size = 256 # en fazla 256 önceki karakterlik bağlam uzunluğu

# bebek GPT modeli :)
n_layer = 6 # Transformer blok (katman) sayısı
n_head = 6 # dikkat başlığı (attention head) sayısı
n_embd = 384 # token gömme (embedding) vektör boyutu
dropout = 0.2 # aşırı öğrenmeyi azaltmak için dropout oranı

learning_rate = 1e-3 # maksimum öğrenme oranı (küçük ağlarda biraz daha yüksek tutabiliriz)
max_iters = 5000 # toplam eğitim iterasyonu sayısı
lr_decay_iters = 5000 # öğrenme oranı düşüş adım sayısı (genellikle max_iters ile eşit yapın)
min_lr = 1e-4 # minimum öğrenme oranı (genellikle learning_rate / 10)
beta2 = 0.99 # AdamW ikinci moment katsayısı (iterasyon başına token sayısı az olduğu için biraz daha büyük yapın)

warmup_iters = 100 # potansiyel olarak çok gerekli değil

# macbook'ta şunları da ekleyin
# device = 'cpu'  # yalnızca cpu üzerinde çalıştır
# compile = False # modeli torch ile derleme
