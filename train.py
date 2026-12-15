"""
Bu eğitim betiği hem hata ayıklama (debug) modunda tek bir GPU üzerinde,
hem de dağıtık veri paralelliği (DDP) ile daha büyük bir eğitim çalıştırmasında çalıştırılabilir.

Tek bir GPU üzerinde çalıştırmak için örnek:
$ python train.py --batch_size=32 --compile=False

1 düğümde 4 GPU ile DDP çalıştırmak için örnek:
$ torchrun --standalone --nproc_per_node=4 train.py

2 düğümde 4'er GPU ile DDP çalıştırmak için örnek:
- Örnek IP 123.456.123.456 ile ilk (ana/master) düğümde çalıştırın:
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=123.456.123.456 --master_port=1234 train.py
- Çalışan (worker) düğümde çalıştırın:
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 --master_addr=123.456.123.456 --master_port=1234 train.py
(Kümenizde Infiniband ara bağlantısı yoksa başına NCCL_IB_DISABLE=1 ekleyin)
"""

import os
import time
import math
import pickle
from contextlib import nullcontext

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from model import GPTConfig, GPT

# -----------------------------------------------------------------------------
# OpenWebText üzerinde bir gpt2 (124M) eğitmek için tasarlanmış varsayılan yapılandırma değerleri
# G/Ç (I/O)
out_dir = 'out' # kontrol noktalarının (checkpoint) ve çıktıların kaydedileceği dizin
eval_interval = 2000 # kaç iterasyonda bir doğrulama kaybı (eval) hesaplanacağı
log_interval = 1 # kaç iterasyonda bir eğitim kaybının ekrana yazdırılacağı
eval_iters = 200 # kayıp tahmini için her değerlendirmede kullanılacak yığın sayısı
eval_only = False # True ise, betik ilk değerlendirmeden hemen sonra sonlanır
always_save_checkpoint = True # True ise, her değerlendirmeden sonra her zaman bir kontrol noktası (checkpoint) kaydeder
init_from = 'scratch' # modelin nereden başlatılacağı: 'scratch' (sıfırdan), 'resume' (devam et) veya 'gpt2*'
# wandb günlüğü (logging)
wandb_log = False # Weights & Biases günlüğünün açık olup olmayacağı (varsayılan olarak devre dışı)
wandb_project = 'owt' # Weights & Biases proje adı
wandb_run_name = 'gpt2' # Weights & Biases çalıştırma (run) adı; örn. 'run' + str(time.time())
# veri
dataset = 'openwebtext' # data/ altındaki veri seti klasör adı
gradient_accumulation_steps = 5 * 8 # daha büyük yığın (batch) boyutlarını simüle etmek için gradyan biriktirme adım sayısı
batch_size = 12 # gradient_accumulation_steps > 1 ise, bu mikro-yığın (micro-batch) boyutudur
block_size = 1024 # modelin tek seferde görebileceği maksimum bağlam (token) uzunluğu
# model
n_layer = 12 # Transformer blok (katman) sayısı
n_head = 12 # her dikkat katmanındaki başlık (attention head) sayısı
n_embd = 768 # token gömme (embedding) vektör boyutu
dropout = 0.0 # ön-eğitim (pretraining) için 0 iyidir, ince ayar (finetuning) için 0.1+ deneyin
bias = False # LayerNorm ve Linear katmanlarının içinde bias kullanalım mı?
# adamw optimize edicisi
learning_rate = 6e-4 # maksimum öğrenme oranı
max_iters = 600000 # toplam eğitim iterasyonu sayısı
weight_decay = 1e-1 # ağırlık azaltımı (L2 düzenlileştirme) katsayısı
beta1 = 0.9 # AdamW birinci moment (momentum) katsayısı
beta2 = 0.95 # AdamW ikinci moment (RMSProp) katsayısı
grad_clip = 1.0 # gradyanları bu değerde kırp veya == 0.0 ise devre dışı bırak
# öğrenme oranı düşüş (decay) ayarları
decay_lr = True # öğrenme oranının düşürülüp düşürülmeyeceği
warmup_iters = 2000 # ısınma (warmup) için kaç adım atılacağı
lr_decay_iters = 600000 # öğrenme oranının düşürüleceği toplam adım sayısı (Chinchilla'ya göre ~= max_iters olmalıdır)
min_lr = 6e-5 # minimum öğrenme oranı, Chinchilla'ya göre ~= learning_rate/10 olmalıdır
# DDP ayarları
backend = 'nccl' # dağıtık iletişim arka ucu: 'nccl', 'gloo', vb.
# sistem
device = 'cuda' # örnekler: 'cpu', 'cuda', 'cuda:0', 'cuda:1' vb. veya macbook'larda 'mps' deneyin
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16' # 'float32', 'bfloat16' veya 'float16', sonuncusu otomatik olarak bir GradScaler uygular
compile = True # modeli hızlandırmak için PyTorch 2.0 ile derle
# -----------------------------------------------------------------------------
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))] # günlükleme için izlenecek skaler yapılandırma anahtarları listesi
exec(open('configurator.py').read()) # komut satırı veya yapılandırma dosyasından geçersiz kılmalar
config = {k: globals()[k] for k in config_keys} # son yapılandırma değerlerini tutan sözlük (günlükleme için faydalı olacaktır)
# -----------------------------------------------------------------------------

# çeşitli başlatmalar, türetilmiş öznitelikler, G/Ç kurulumu
ddp = int(os.environ.get('RANK', -1)) != -1 # bu çalıştırmanın Dağıtık Veri Paralelliği (DDP) kullanıp kullanmadığı
if ddp:
    init_process_group(backend=backend)
    ddp_rank = int(os.environ['RANK']) # kümedeki tüm işlemler arasında bu işlemin genel sıra numarası
    ddp_local_rank = int(os.environ['LOCAL_RANK']) # bu makine (node) üzerindeki yerel GPU sıra numarası
    ddp_world_size = int(os.environ['WORLD_SIZE']) # eğitimdeki toplam GPU/işlem sayısı
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0 # bu işlem günlükleme, kontrol noktası kaydetme vb. işleri yapacak
    seed_offset = ddp_rank # her işlem farklı bir rastgele tohum (seed) alır
    # world_size sayıda işlem eşzamanlı olarak eğitim yapacaktır, bu nedenle
    # işlem başına istenen gradyan biriktirme iterasyonlarını orantılı olarak azaltabiliriz
    assert gradient_accumulation_steps % ddp_world_size == 0
    gradient_accumulation_steps //= ddp_world_size
else:
    # ddp değilse, tek bir GPU ve tek bir işlem üzerinde çalışıyoruz
    master_process = True
    seed_offset = 0
    ddp_world_size = 1
tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size # her optimizasyon adımında işlenen toplam token sayısı
print(f"tokens per iteration will be: {tokens_per_iter:,}")

if master_process:
    os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(1337 + seed_offset)
torch.backends.cuda.matmul.allow_tf32 = True # matmul üzerinde tf32'ye izin ver
torch.backends.cudnn.allow_tf32 = True # cudnn üzerinde tf32'ye izin ver
device_type = 'cuda' if 'cuda' in device else 'cpu' # daha sonra torch.autocast içinde kullanılmak üzere
# not: float16 veri türü otomatik olarak bir GradScaler kullanacaktır
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype] # string dtype değerinin karşılık geldiği PyTorch veri tipi
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype) # otomatik karma hassasiyet (AMP) bağlam yöneticisi

# basit veri yükleyici (poor man's data loader)
data_dir = os.path.join('data', dataset) # eğitim ve doğrulama ikili dosyalarının bulunduğu dizin
def get_batch(split):
    # Bellek sızıntısını önlemek için her yığında (batch) np.memmap'i yeniden oluşturuyoruz, bkz:
    # https://stackoverflow.com/questions/45132940/numpy-memmap-memory-usage-want-to-iterate-once/61472122#61472122
    if split == 'train':
        data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r') # bellek eşlemeli (memmap) veri dizisi
    else:
        data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')
    ix = torch.randint(len(data) - block_size, (batch_size,)) # yığın için rastgele başlangıç indeksleri
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix]) # girdi token dizileri yığını
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix]) # bir token kaydırılmış hedef token dizileri yığını
    if device_type == 'cuda':
        # x,y dizilerini sabitle (pin), bu da onları GPU'ya eşzamansız olarak taşımamızı sağlar (non_blocking=True)
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

# bunları burada başlat, init_from='resume' ise (yani bir kontrol noktasından) üzerine yazılabilir
iter_num = 0 # mevcut eğitim iterasyonu sayacı
best_val_loss = 1e9 # şimdiye kadar görülen en iyi (en düşük) doğrulama kaybı

# veri setinden vocab_size değerini türetmeyi dene
meta_path = os.path.join(data_dir, 'meta.pkl') # veri setine ait meta verisinin dosya yolu
meta_vocab_size = None # meta.pkl içinden okunacak sözlük boyutu (varsa)
if os.path.exists(meta_path):
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f) # veri seti sözlük bilgilerini içeren sözlük
    meta_vocab_size = meta['vocab_size']
    print(f"found vocab_size = {meta_vocab_size} (inside {meta_path})")

# model başlatma
model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
                  bias=bias, vocab_size=None, dropout=dropout) # GPTConfig için temel model argümanları sözlüğü
if init_from == 'scratch':
    # sıfırdan yeni bir model başlat
    print("Initializing a new model from scratch")
    # sıfırdan eğitim için kullanacağımız sözlük (vocab) boyutunu belirle
    if meta_vocab_size is None:
        print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)")
    model_args['vocab_size'] = meta_vocab_size if meta_vocab_size is not None else 50304
    gptconf = GPTConfig(**model_args) # model yapılandırma nesnesi
    model = GPT(gptconf) # eğitilecek GPT model örneği
elif init_from == 'resume':
    print(f"Resuming training from {out_dir}")
    # eğitime bir kontrol noktasından devam et.
    ckpt_path = os.path.join(out_dir, 'ckpt.pt') # devam edilecek kontrol noktası dosyasının yolu
    checkpoint = torch.load(ckpt_path, map_location=device) # diskten yüklenen kontrol noktası sözlüğü
    checkpoint_model_args = checkpoint['model_args'] # kontrol noktasında kayıtlı model mimari ayarları
    # bu yapılandırma özniteliklerini eşit olmaya zorla, aksi halde eğitime devam bile edemeyiz
    # diğer öznitelikler (örn. dropout) komut satırından istendiği gibi kalabilir
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = checkpoint_model_args[k]
    # modeli oluştur
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    state_dict = checkpoint['model'] # modelin kayıtlı ağırlık sözlüğü
    # durum sözlüğünün (state dictionary) anahtarlarını düzelt :(
    # açıkçası kontrol noktalarının bazen bu öneki nasıl aldığına dair hiçbir fikrim yok, daha fazla hata ayıklama gerekiyor
    unwanted_prefix = '_orig_mod.' # torch.compile kaynaklı istenmeyen anahtar öneki
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    iter_num = checkpoint['iter_num']
    best_val_loss = checkpoint['best_val_loss']
elif init_from.startswith('gpt2'):
    print(f"Initializing from OpenAI GPT-2 weights: {init_from}")
    # OpenAI GPT-2 ağırlıklarından başlat
    override_args = dict(dropout=dropout) # ön-eğitimli modelde geçersiz kılınacak argümanlar
    model = GPT.from_pretrained(init_from, override_args)
    # oluşturulan yapılandırma parametrelerini oku, böylece kontrol noktasına doğru şekilde kaydedebiliriz
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = getattr(model.config, k)
# istenirse model cerrahisi kullanarak model blok boyutunu kırp
if block_size < model.config.block_size:
    model.crop_block_size(block_size)
    model_args['block_size'] = block_size # böylece kontrol noktası doğru değere sahip olacaktır
model.to(device)

# bir GradScaler başlat. enabled=False ise scaler etkisiz (no-op) olur
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16')) # float16 eğitiminde gradyan taşmasını (underflow) önleyen ölçekleyici

# optimize edici
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type) # ağırlık güncellemelerini yapan AdamW optimize edicisi
if init_from == 'resume':
    optimizer.load_state_dict(checkpoint['optimizer'])
checkpoint = None # belleği boşalt

# modeli derle
if compile:
    print("compiling the model... (takes a ~minute)")
    unoptimized_model = model # derlenmemiş orijinal model referansı
    model = torch.compile(model) # PyTorch 2.0 gerektirir

# modeli DDP kapsayıcısına sar
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])

# birçok yığın kullanarak her iki bölüm (split) üzerinde keyfi olarak doğru bir kayıp tahmin etmeye yardımcı olur
@torch.no_grad()
def estimate_loss():
    out = {} # train ve val bölümleri için ortalama kayıpları tutan sözlük
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters) # her değerlendirme adımındaki kayıpları tutan tensör
        for k in range(eval_iters):
            X, Y = get_batch(split) # değerlendirme yığını: X girdiler, Y hedefler
            with ctx:
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# öğrenme oranı düşüş zamanlayıcısı (ısınmalı kosinüs / cosine with warmup)
def get_lr(it):
    # 1) warmup_iters adım için doğrusal ısınma
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    # 2) it > lr_decay_iters ise minimum öğrenme oranını döndür
    if it > lr_decay_iters:
        return min_lr
    # 3) arada, minimum öğrenme oranına kadar kosinüs düşüşü kullan
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters) # düşüş aşamasındaki ilerleme oranı (0..1)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # kosinüs düşüş katsayısı (0..1 aralığındadır)
    return min_lr + coeff * (learning_rate - min_lr)

# günlükleme (logging)
if wandb_log and master_process:
    import wandb
    wandb.init(project=wandb_project, name=wandb_run_name, config=config)

# eğitim döngüsü
X, Y = get_batch('train') # ilk eğitim yığınını getir (X: girdiler, Y: hedefler)
t0 = time.time() # iterasyon süresi ölçümü için başlangıç zamanı
local_iter_num = 0 # bu işlemin yaşam döngüsündeki iterasyon sayısı
raw_model = model.module if ddp else model # gerekirse DDP kapsayıcısını aç
running_mfu = -1.0 # model FLOPs kullanımının (MFU) hareketli ortalaması
while True:

    # bu iterasyon için öğrenme oranını belirle ve ayarla
    lr = get_lr(iter_num) if decay_lr else learning_rate # bu iterasyonda kullanılacak öğrenme oranı
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # train/val kümeleri üzerindeki kaybı değerlendir ve kontrol noktalarını yaz
    if iter_num % eval_interval == 0 and master_process:
        losses = estimate_loss() # hesaplanan ortalama train ve val kayıpları
        print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        if wandb_log:
            wandb.log({
                "iter": iter_num,
                "train/loss": losses['train'],
                "val/loss": losses['val'],
                "lr": lr,
                "mfu": running_mfu*100, # yüzdeye dönüştür
            })
        if losses['val'] < best_val_loss or always_save_checkpoint:
            best_val_loss = losses['val']
            if iter_num > 0:
                checkpoint = { # diske kaydedilecek model ve eğitim durumu sözlüğü
                    'model': raw_model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'model_args': model_args,
                    'iter_num': iter_num,
                    'best_val_loss': best_val_loss,
                    'config': config,
                }
                print(f"saving checkpoint to {out_dir}")
                torch.save(checkpoint, os.path.join(out_dir, 'ckpt.pt'))
    if iter_num == 0 and eval_only:
        break

    # ileri-geri güncelleme, daha büyük yığın boyutunu simüle etmek için isteğe bağlı gradyan biriktirme ile
    # ve veri türü float16 ise GradScaler kullanarak
    for micro_step in range(gradient_accumulation_steps):
        if ddp:
            # DDP eğitiminde gradyanları yalnızca son mikro adımda senkronize etmemiz gerekir.
            # bunu yapmanın resmi yolu model.no_sync() bağlam yöneticisidir, ancak
            # bunun kodu şişirmesinden ve bizi kodu tekrar etmeye zorlamasından gerçekten hoşlanmıyorum
            # bu bağlam yöneticisinin kaynağına bakıldığında, yalnızca bu değişkeni değiştiriyor
            model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)
        with ctx:
            logits, loss = model(X, Y) # logits: ham tahmin skorları, loss: mikro-yığın kaybı
            loss = loss / gradient_accumulation_steps # gradyan biriktirmeyi hesaba katmak için kaybı ölçekle
        # model GPU'da ileri geçişi yaparken bir sonraki yığını hemen eşzamansız olarak önceden getir
        X, Y = get_batch('train')
        # fp16'da eğitim yapılıyorsa gradyan ölçekleme ile geri geçiş (backward pass)
        scaler.scale(loss).backward()
    # gradyanı kırp
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    # fp16'da eğitim yapılıyorsa optimize ediciyi ve ölçekleyiciyi (scaler) bir adım ilerlet
    scaler.step(optimizer)
    scaler.update()
    # gradyanları olabildiğince çabuk temizle, artık bu belleğe ihtiyaç yok
    optimizer.zero_grad(set_to_none=True)

    # zamanlama ve günlükleme
    t1 = time.time() # iterasyon bitiş zamanı
    dt = t1 - t0 # bir iterasyonun geçen süresi (saniye)
    t0 = t1
    if iter_num % log_interval == 0 and master_process:
        # kaybı float olarak al. not: bu bir CPU-GPU senkronizasyon noktasıdır
        # yukarıdaki bölmeyi geri almak için ölçekle, gerçek toplam kaybı yaklaşık olarak hesapla (kesin olanı bir toplam olurdu)
        lossf = loss.item() * gradient_accumulation_steps # günlükleme için ölçeklenmemiş yaklaşık toplam kayıp
        if local_iter_num >= 5: # eğitim döngüsünün biraz oturmasına izin ver
            mfu = raw_model.estimate_mfu(batch_size * gradient_accumulation_steps, dt) # anlık model FLOPs kullanım oranı
            running_mfu = mfu if running_mfu == -1.0 else 0.9*running_mfu + 0.1*mfu
        print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, mfu {running_mfu*100:.2f}%")
    iter_num += 1
    local_iter_num += 1

    # sonlandırma koşulları
    if iter_num > max_iters:
        break

if ddp:
    destroy_process_group()
