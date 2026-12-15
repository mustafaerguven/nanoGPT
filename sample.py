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
init_from = 'resume' # 'resume' (bir out_dir dizininden) veya bir gpt2 varyantı (örn. 'gpt2-xl')
out_dir = 'out' # init_from 'resume' değilse yok sayılır
start = "\n" # veya "<|endoftext|>" vb. Ayrıca bir dosya da belirtilebilir, şu şekilde kullanın: "FILE:prompt.txt"
num_samples = 10 # üretilecek örnek sayısı
max_new_tokens = 500 # her örnekte üretilecek token sayısı
temperature = 0.8 # 1.0 = değişiklik yok, < 1.0 = daha az rastgele, > 1.0 = daha rastgele tahminler
top_k = 200 # yalnızca en olası top_k token'ı tut, diğerlerinin olasılığını 0'a sabitle
seed = 1337
device = 'cuda' # örnekler: 'cpu', 'cuda', 'cuda:0', 'cuda:1', vb.
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16' # 'float32' veya 'bfloat16' veya 'float16'
compile = False # modeli hızlandırmak için PyTorch 2.0 ile derle
exec(open('configurator.py').read()) # komut satırı veya yapılandırma dosyasından geçersiz kılmalar
# -----------------------------------------------------------------------------

torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cuda.matmul.allow_tf32 = True # matmul üzerinde tf32'ye izin ver
torch.backends.cudnn.allow_tf32 = True # cudnn üzerinde tf32'ye izin ver
device_type = 'cuda' if 'cuda' in device else 'cpu' # daha sonra torch.autocast içinde kullanılmak üzere
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# model
if init_from == 'resume':
    # belirli bir dizinde kaydedilmiş bir modelden başlat
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, map_location=device)
    gptconf = GPTConfig(**checkpoint['model_args'])
    model = GPT(gptconf)
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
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
load_meta = False
if init_from == 'resume' and 'config' in checkpoint and 'dataset' in checkpoint['config']: # eski kontrol noktalarında bunlar olmayabilir...
    meta_path = os.path.join('data', checkpoint['config']['dataset'], 'meta.pkl')
    load_meta = os.path.exists(meta_path)
if load_meta:
    print(f"Loading meta from {meta_path}...")
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    # YAPILACAK: bunu rastgele kodlayıcı/kod çözücü şemaları için daha genel hale getir
    stoi, itos = meta['stoi'], meta['itos']
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join([itos[i] for i in l])
else:
    # tamam, varsayılan olarak gpt-2 kodlamalarını varsayalım
    print("No meta.pkl found, assuming GPT-2 encodings...")
    enc = tiktoken.get_encoding("gpt2")
    encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
    decode = lambda l: enc.decode(l)

# istemin (prompt) başlangıcını kodla
if start.startswith('FILE:'):
    with open(start[5:], 'r', encoding='utf-8') as f:
        start = f.read()
start_ids = encode(start)
x = (torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...])

# üretimi çalıştır
with torch.no_grad():
    with ctx:
        for k in range(num_samples):
            y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
            print(decode(y[0].tolist()))
            print('---------------')
