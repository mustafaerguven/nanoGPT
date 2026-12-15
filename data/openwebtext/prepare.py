# openwebtext veri setini eğitim için ikili (binary) bir dosyaya kaydeder. aşağıdakiler faydalı oldu:
# https://github.com/HazyResearch/flash-attention/blob/main/training/src/datamodules/language_modeling_hf.py

import os
from tqdm import tqdm
import numpy as np
import tiktoken
from datasets import load_dataset # huggingface datasets

# .map() çağrısındaki çalışan (worker) sayısı
# kullanmak için iyi bir sayı yaklaşık cpu çekirdek sayısı // 2'dir
num_proc = 8 # tokenizasyon ve haritalama işlemleri için paralel işlemci sayısı

# load_dataset() çağrısındaki çalışan (worker) sayısı
# en iyi sayı ağ hızına da bağlı olduğu için yukarıdaki num_proc değerinden farklı olabilir.
# yine de genellikle 1'den iyidir
num_proc_load_dataset = num_proc # veri seti indirme/yükleme işlemi için paralel işlemci sayısı

enc = tiktoken.get_encoding("gpt2") # GPT-2 BPE tokenizer nesnesi

if __name__ == '__main__':
    # huggingface .cache dizininde 54GB yer kaplar, yaklaşık 8M belge (8,013,769)
    dataset = load_dataset("openwebtext", num_proc=num_proc_load_dataset) # Hugging Face'ten yüklenen ham OpenWebText veri seti

    # owt varsayılan olarak yalnızca 'train' bölümünü içerir, bu nedenle bir test bölümü oluşturun
    split_dataset = dataset["train"].train_test_split(test_size=0.0005, seed=2357, shuffle=True) # eğitim ve test bölümlerine ayrılmış veri seti sözlüğü
    split_dataset['val'] = split_dataset.pop('test') # test bölümünü val olarak yeniden adlandır

    # bu şununla sonuçlanır:
    # >>> split_dataset
    # DatasetDict({
    #     train: Dataset({
    #         features: ['text'],
    #         num_rows: 8009762
    #     })
    #     val: Dataset({
    #         features: ['text'],
    #         num_rows: 4007
    #     })
    # })

    # şimdi veri setini token'lara ayırmak istiyoruz. önce kodlama fonksiyonunu tanımla (gpt2 bpe)
    def process(example):
        ids = enc.encode_ordinary(example['text']) # metnin token ID listesi (encode_ordinary özel token'ları yok sayar)
        ids.append(enc.eot_token) # metin sonu (end of text) token'ını ekle, örn. gpt2 bpe için 50256
        # not: bence eot sona değil başa eklenmeli... hmm. ama adı "eot"...
        out = {'ids': ids, 'len': len(ids)} # token ID'lerini ve dizi uzunluğunu içeren çıktı sözlüğü
        return out

    # veri setini token'lara ayır
    tokenized = split_dataset.map( # tüm bölümleri token'lara dönüştürülmüş veri seti
        process,
        remove_columns=['text'],
        desc="tokenizing the splits",
        num_proc=num_proc,
    )

    # her veri setindeki tüm kimlikleri (ids) eğitim için kullanabileceğimiz tek bir büyük dosyada birleştir
    for split, dset in tokenized.items():
        arr_len = np.sum(dset['len'], dtype=np.uint64) # bu bölümdeki toplam token sayısı
        filename = os.path.join(os.path.dirname(__file__), f'{split}.bin') # oluşturulacak ikili (binary) dosyanın yolu
        dtype = np.uint16 # her token ID için kullanılacak veri tipi (enc.max_token_value == 50256 < 2**16 olduğu için yapılabilir)
        arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(arr_len,)) # diske yazılacak bellek eşlemeli (memmap) dizi
        total_batches = 1024 # diske parça parça yazma için toplam parça (shard) sayısı

        idx = 0 # memmap dizisindeki mevcut yazma imleci (indeks)
        for batch_idx in tqdm(range(total_batches), desc=f'writing {filename}'):
            # Daha hızlı yazmak için örnekleri yığın (batch) halinde birleştir
            batch = dset.shard(num_shards=total_batches, index=batch_idx, contiguous=True).with_format('numpy') # mevcut parçadaki örnekler yığını
            arr_batch = np.concatenate(batch['ids']) # parçadaki tüm token ID'lerinin birleştirilmiş tek boyutlu dizisi
            # mmap içine yaz
            arr[idx : idx + len(arr_batch)] = arr_batch
            idx += len(arr_batch)
        arr.flush()

    # train.bin ~17GB, val.bin ~8.5MB boyutundadır
    # train ~9B token'a sahiptir (9,035,582,198)
    # val ~4M token'a sahiptir (4,434,897)

    # bin dosyalarını daha sonra okumak için, örn. numpy ile:
    # m = np.memmap('train.bin', dtype=np.uint16, mode='r')
