"""
Eğitilmiş bir modelden örnek (metin) üretme
"""
import os
import pickle
from contextlib import nullcontext
import torch
import tiktoken
from model import GPTConfig, GPT

# -----------------------------------------------------------------------------
init_from = 'resume' # modelin nereden başlatılacağı: 'resume' (out_dir dizininden) veya bir gpt2 varyantı (örn. 'gpt2-xl')
out_dir = 'out' # kontrol noktası (checkpoint) dizini; init_from 'resume' değilse yok sayılır
start = "\n" # metin üretimi için başlangıç istemi (prompt) veya "FILE:prompt.txt" şeklinde dosya yolu
num_samples = 10 # üretilecek bağımsız metin örneği sayısı
max_new_tokens = 500 # her örnekte üretilecek maksimum yeni token sayısı
temperature = 0.8 # örnekleme sıcaklığı: 1.0 = değişiklik yok, < 1.0 = daha deterministik, > 1.0 = daha rastgele
top_k = 200 # yalnızca en olası top_k token'ı tut, diğerlerinin olasılığını 0'a sabitle
seed = 1337 # tekrarlanabilirlik için rastgele sayı üreteci tohumu (seed)
device = 'cuda' # hesaplamanın çalışacağı cihaz: 'cpu', 'cuda', 'cuda:0', 'cuda:1', vb.
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16' # kullanılacak kayan nokta veri tipi: 'float32', 'bfloat16' veya 'float16'
compile = False # modeli hızlandırmak için PyTorch 2.0 torch.compile ile derlenip derlenmeyeceği
exec(open('configurator.py').read()) # komut satırı veya yapılandırma dosyasından geçersiz kılmalar
# -----------------------------------------------------------------------------

torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cuda.matmul.allow_tf32 = True # matmul üzerinde tf32'ye izin ver
torch.backends.cudnn.allow_tf32 = True # cudnn üzerinde tf32'ye izin ver
device_type = 'cuda' if 'cuda' in device else 'cpu' # torch.autocast içinde kullanılacak genel cihaz türü ('cuda' veya 'cpu')
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype] # string dtype değerinin karşılık geldiği PyTorch veri tipi
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype) # otomatik karma hassasiyet (AMP) bağlam yöneticisi

# model
if init_from == 'resume':
    # belirli bir dizinde kaydedilmiş bir modelden başlat
    ckpt_path = os.path.join(out_dir, 'ckpt.pt') # yüklenecek kontrol noktası dosyasının tam yolu
    checkpoint = torch.load(ckpt_path, map_location=device) # diskten yüklenen model ağırlıkları ve eğitim durumu sözlüğü
    gptconf = GPTConfig(**checkpoint['model_args']) # kontrol noktasından okunan model yapılandırma nesnesi
    model = GPT(gptconf) # yapılandırmaya göre oluşturulan GPT model örneği
    state_dict = checkpoint['model'] # modelin kayıtlı ağırlık sözlüğü
    unwanted_prefix = '_orig_mod.' # torch.compile kaynaklı istenmeyen anahtar öneki
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
elif init_from.startswith('gpt2'):
    # belirli bir GPT-2 modelinden başlat
    model = GPT.from_pretrained(init_from, dict(dropout=0.0))

model.eval()
model.to(device)
if compile:
    model = torch.compile(model) # PyTorch 2.0 gerektirir (isteğe bağlı)

# veri seti klasöründe varsa meta pickle dosyasını ara
load_meta = False # özel karakter/kelime eşleme (meta.pkl) dosyasının yüklenip yüklenmeyeceği bayrağı
if init_from == 'resume' and 'config' in checkpoint and 'dataset' in checkpoint['config']: # eski kontrol noktalarında bunlar olmayabilir...
    meta_path = os.path.join('data', checkpoint['config']['dataset'], 'meta.pkl') # veri setine ait meta.pkl dosyasının yolu
    load_meta = os.path.exists(meta_path)
if load_meta:
    print(f"Loading meta from {meta_path}...")
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f) # sözlük ve karakter/token eşlemelerini içeren meta verisi
    # YAPILACAK: bunu rastgele kodlayıcı/kod çözücü şemaları için daha genel hale getir
    stoi, itos = meta['stoi'], meta['itos'] # stoi: karakterden indekse, itos: indeksten karaktere eşleme sözlükleri
    encode = lambda s: [stoi[c] for c in s] # metni token ID listesine dönüştüren kodlayıcı fonksiyon
    decode = lambda l: ''.join([itos[i] for i in l]) # token ID listesini metne dönüştüren kod çözücü fonksiyon
else:
    # tamam, varsayılan olarak gpt-2 kodlamalarını varsayalım
    print("No meta.pkl found, assuming GPT-2 encodings...")
    enc = tiktoken.get_encoding("gpt2") # varsayılan GPT-2 BPE tokenizer nesnesi
    encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"}) # metni GPT-2 token ID listesine dönüştüren fonksiyon
    decode = lambda l: enc.decode(l) # GPT-2 token ID listesini metne dönüştüren fonksiyon

# istemin (prompt) başlangıcını kodla
if start.startswith('FILE:'):
    with open(start[5:], 'r', encoding='utf-8') as f:
        start = f.read()
start_ids = encode(start) # başlangıç isteminin token ID listesi
x = (torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]) # modele verilecek (1, T) şekilli başlangıç girdi tensörü

# üretimi çalıştır
with torch.no_grad():
    with ctx:
        for k in range(num_samples):
            y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k) # model tarafından üretilen tam token ID dizisi
            print(decode(y[0].tolist()))
            print('---------------')
