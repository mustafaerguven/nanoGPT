"""
Kıyaslama (benchmarking) için train.py dosyasının çok daha kısa bir sürümü
"""
import os
from contextlib import nullcontext
import numpy as np
import time
import torch
from model import GPTConfig, GPT

# -----------------------------------------------------------------------------
batch_size = 12 # her adımda paralel işlenecek örnek (dizi) sayısı
block_size = 1024 # modelin tek seferde görebileceği maksimum bağlam (token) uzunluğu
bias = False # Linear ve LayerNorm katmanlarında bias kullanılıp kullanılmayacağı
real_data = True # True ise diskten gerçek veri okunur, False ise rastgele sentetik veri üretilir
seed = 1337 # tekrarlanabilirlik için rastgele sayı üreteci tohumu (seed)
device = 'cuda' # kıyaslamanın çalışacağı cihaz: 'cpu', 'cuda', 'cuda:0', 'cuda:1', vb.
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16' # hesaplama veri tipi: 'float32', 'bfloat16' veya 'float16'
compile = True # modeli hızlandırmak için PyTorch 2.0 torch.compile ile derle
profile = False # pytorch profiler kullanılsın mı, yoksa sadece basit kıyaslama mı?
exec(open('configurator.py').read()) # komut satırı veya yapılandırma dosyasından geçersiz kılmalar
# -----------------------------------------------------------------------------

torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cuda.matmul.allow_tf32 = True # matmul üzerinde tf32'ye izin ver
torch.backends.cudnn.allow_tf32 = True # cudnn üzerinde tf32'ye izin ver
device_type = 'cuda' if 'cuda' in device else 'cpu' # torch.autocast içinde kullanılacak genel cihaz türü ('cuda' veya 'cpu')
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype] # string dtype değerinin karşılık geldiği PyTorch veri tipi
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype) # otomatik karma hassasiyet (AMP) bağlam yöneticisi

# veri yükleme başlangıcı
if real_data:
    dataset = 'openwebtext' # kıyaslamada kullanılacak veri seti klasör adı
    data_dir = os.path.join('data', dataset) # veri seti dosyalarının bulunduğu dizin yolu
    train_data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r') # bellek eşlemeli (memmap) eğitim verisi dizisi
    def get_batch(split):
        data = train_data # not: kıyaslama betiğinde split parametresini yok say
        ix = torch.randint(len(data) - block_size, (batch_size,)) # yığın için rastgele başlangıç indeksleri
        x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix]) # girdi token dizileri yığını
        y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix]) # bir token kaydırılmış hedef token dizileri yığını
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x, y
else:
    # alternatif olarak, veri yüklemeyi umursamamak için sabit veri isteniyorsa
    x = torch.randint(50304, (batch_size, block_size), device=device) # sentetik girdi token tensörü
    y = torch.randint(50304, (batch_size, block_size), device=device) # sentetik hedef token tensörü
    get_batch = lambda split: (x, y)

# model başlangıcı
gptconf = GPTConfig( # kıyaslama yapılacak GPT modelinin yapılandırma nesnesi
    block_size = block_size, # model ne kadar geriye bakar? yani bağlam (context) boyutu
    n_layer = 12, n_head = 12, n_embd = 768, # modelin boyutu
    dropout = 0, # determinizm için
    bias = bias,
)
model = GPT(gptconf) # yapılandırmaya göre oluşturulan GPT model örneği
model.to(device)

optimizer = model.configure_optimizers(weight_decay=1e-2, learning_rate=1e-4, betas=(0.9, 0.95), device_type=device_type) # ağırlık güncellemelerini yapan AdamW optimize edicisi

if compile:
    print("Compiling model...")
    model = torch.compile(model) # pytorch 2.0

if profile:
    # pytorch profiler hakkında faydalı belgeler:
    # - eğitim: https://pytorch.org/tutorials/intermediate/tensorboard_profiler_tutorial.html
    # - api: https://pytorch.org/docs/stable/profiler.html#torch.profiler.profile
    wait, warmup, active = 5, 5, 5 # profiler aşamaları: bekleme, ısınma ve aktif kayıt adım sayıları
    num_steps = wait + warmup + active # profiler döngüsünde çalıştırılacak toplam adım sayısı
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        schedule=torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=1),
        on_trace_ready=torch.profiler.tensorboard_trace_handler('./bench_log'),
        record_shapes=False,
        profile_memory=False,
        with_stack=False, # ek yük getirir, gerekmiyorsa devre dışı bırakın
        with_flops=True,
        with_modules=False, # şimdilik yalnızca torchscript modelleri için
    ) as prof:

        X, Y = get_batch('train') # ilk eğitim yığını: X girdileri, Y hedefleri tutar
        for k in range(num_steps):
            with ctx:
                logits, loss = model(X, Y) # logits: ham tahmin skorları, loss: hesaplanan çapraz entropi kaybı
            X, Y = get_batch('train')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            lossf = loss.item() # kaybın CPU üzerindeki skaler float değeri
            print(f"{k}/{num_steps} loss: {lossf:.4f}")

            prof.step() # her adımın sonunda profiler'a bildirim gönder

else:

    # basit kıyaslama
    torch.cuda.synchronize()
    for stage, num_steps in enumerate([10, 20]): # stage 0: ısınma (burnin), stage 1: kıyaslama (benchmark) adım sayısı
        t0 = time.time() # aşamanın başlangıç zamanı (saniye)
        X, Y = get_batch('train') # ilk eğitim yığını: X girdileri, Y hedefleri tutar
        for k in range(num_steps):
            with ctx:
                logits, loss = model(X, Y) # logits: ham tahmin skorları, loss: hesaplanan çapraz entropi kaybı
            X, Y = get_batch('train')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            lossf = loss.item() # kaybın CPU üzerindeki skaler float değeri
            print(f"{k}/{num_steps} loss: {lossf:.4f}")
        torch.cuda.synchronize()
        t1 = time.time() # aşamanın bitiş zamanı (saniye)
        dt = t1-t0 # aşamanın toplam geçen süresi (saniye)
        mfu = model.estimate_mfu(batch_size * 1 * num_steps, dt) # model FLOPs kullanım oranı (Model FLOPs Utilization)
        if stage == 1:
            print(f"time per iteration: {dt/num_steps*1000:.4f}ms, MFU: {mfu*100:.2f}%")
