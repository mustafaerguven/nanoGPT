import os
import requests
import tiktoken
import numpy as np

# tiny shakespeare veri setini indir
input_file_path = os.path.join(os.path.dirname(__file__), 'input.txt') # ham metin dosyasının yerel disk yolu
if not os.path.exists(input_file_path):
    data_url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt' # veri setinin indirileceği kaynak URL
    with open(input_file_path, 'w', encoding='utf-8') as f:
        f.write(requests.get(data_url).text)

with open(input_file_path, 'r', encoding='utf-8') as f:
    data = f.read() # tüm Shakespeare metnini tutan ham karakter dizisi
n = len(data) # metnin toplam karakter uzunluğu
train_data = data[:int(n*0.9)] # ilk %90'lık eğitim bölümü metni
val_data = data[int(n*0.9):] # son %10'luk doğrulama bölümü metni

# tiktoken gpt2 bpe ile kodla
enc = tiktoken.get_encoding("gpt2") # GPT-2 BPE tokenizer nesnesi
train_ids = enc.encode_ordinary(train_data) # eğitim metninin token ID listesi
val_ids = enc.encode_ordinary(val_data) # doğrulama metninin token ID listesi
print(f"train has {len(train_ids):,} tokens")
print(f"val has {len(val_ids):,} tokens")

# bin dosyalarına aktar
train_ids = np.array(train_ids, dtype=np.uint16)
val_ids = np.array(val_ids, dtype=np.uint16)
train_ids.tofile(os.path.join(os.path.dirname(__file__), 'train.bin'))
val_ids.tofile(os.path.join(os.path.dirname(__file__), 'val.bin'))

# train.bin 301,966 token içerir
# val.bin 36,059 token içerir
