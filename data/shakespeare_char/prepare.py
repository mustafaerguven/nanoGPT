"""
Shakespeare veri setini karakter düzeyinde dil modellemesi için hazırla.
Yani GPT-2 BPE token'ları ile kodlamak yerine karakterleri doğrudan tam sayılara eşliyoruz.
Kimlikleri (ids) içeren train.bin, val.bin dosyalarını ve kodlayıcı/kod çözücü ile
diğer ilgili bilgileri içeren meta.pkl dosyasını kaydeder.
"""
import os
import pickle
import requests
import numpy as np

# tiny shakespeare veri setini indir
input_file_path = os.path.join(os.path.dirname(__file__), 'input.txt') # ham metin dosyasının yerel disk yolu
if not os.path.exists(input_file_path):
    data_url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt' # veri setinin indirileceği kaynak URL
    with open(input_file_path, 'w', encoding='utf-8') as f:
        f.write(requests.get(data_url).text)

with open(input_file_path, 'r', encoding='utf-8') as f:
    data = f.read() # tüm Shakespeare metnini tutan ham karakter dizisi
print(f"length of dataset in characters: {len(data):,}")

# bu metinde geçen tüm benzersiz karakterleri al
chars = sorted(list(set(data))) # veri setindeki benzersiz karakterlerin sıralı listesi
vocab_size = len(chars) # sözlükteki toplam benzersiz karakter sayısı
print("all the unique characters:", ''.join(chars))
print(f"vocab size: {vocab_size:,}")

# karakterlerden tam sayılara bir eşleme (mapping) oluştur
stoi = { ch:i for i,ch in enumerate(chars) } # karakterden tam sayı ID'sine eşleme sözlüğü
itos = { i:ch for i,ch in enumerate(chars) } # tam sayı ID'sinden karaktere eşleme sözlüğü
def encode(s):
    return [stoi[c] for c in s] # kodlayıcı (encoder): bir string alır, tam sayı listesi döndürür
def decode(l):
    return ''.join([itos[i] for i in l]) # kod çözücü (decoder): bir tam sayı listesi alır, string döndürür

# eğitim ve test (doğrulama) bölümlerini oluştur
n = len(data) # metnin toplam karakter uzunluğu
train_data = data[:int(n*0.9)] # ilk %90'lık eğitim bölümü metni
val_data = data[int(n*0.9):] # son %10'luk doğrulama bölümü metni

# her ikisini de tam sayılara kodla
train_ids = encode(train_data) # eğitim metninin karakter ID listesi
val_ids = encode(val_data) # doğrulama metninin karakter ID listesi
print(f"train has {len(train_ids):,} tokens")
print(f"val has {len(val_ids):,} tokens")

# bin dosyalarına aktar
train_ids = np.array(train_ids, dtype=np.uint16)
val_ids = np.array(val_ids, dtype=np.uint16)
train_ids.tofile(os.path.join(os.path.dirname(__file__), 'train.bin'))
val_ids.tofile(os.path.join(os.path.dirname(__file__), 'val.bin'))

# daha sonra kodlama/kod çözme işlemlerinde yardımcı olması için meta bilgileri de kaydet
meta = { # eğitim ve örnekleme sırasında kullanılacak sözlük meta verisi
    'vocab_size': vocab_size,
    'itos': itos,
    'stoi': stoi,
}
with open(os.path.join(os.path.dirname(__file__), 'meta.pkl'), 'wb') as f:
    pickle.dump(meta, f)

# karakter cinsinden veri seti uzunluğu:  1115394
# tüm benzersiz karakterler:
#  !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz
# sözlük boyutu (vocab size): 65
# train 1003854 token içerir
# val 111540 token içerir
