# nanoGPT Kavramlar Rehberi

Bu doküman, [README.md](README.md) ve kod tabanında (`model.py`, `train.py`, `sample.py`, `bench.py`) geçen teknik kavramları **en temel ve en sık kullanılandan daha az geçen ve ileri düzeye doğru** sıralı bir şekilde açıklar.

---

## 1. En Temel ve En Sık Geçen Kavramlar (Veri ve Modelin Yapı Taşları)

### 1. Tensör (`torch.Tensor`, `shape`)
En basit tanımıyla **farklı boyutlardaki sayı dizilerinin genel adıdır**. PyTorch ve `nanoGPT` içinde hem verilerin hem de model ağırlıklarının tutulduğu temel veri yapısıdır.

| Boyut | Matematikteki Adı | `nanoGPT` İçinden Örnek | Şekil (`shape`) |
| :--- | :--- | :--- | :--- |
| **0B** | **Skaler** (tek sayı) | Eğitim kaybı (`loss`) | `()` |
| **1B** | **Vektör** (sayı listesi) | Tek bir tokenın gömme vektörü | `(768,)` |
| **2B** | **Matris** (satır × sütun tablo) | `wte` gömme tablosu veya girdi `X` | `(50304, 768)` veya `(12, 1024)` |
| **3B** | **3B Tensör** (matris yığını) | Gömme sonrası akan veri (`x`) | `(12, 1024, 768)` |
| **4B** | **4B Tensör** | `CausalSelfAttention` içindeki `Q, K, V` | `(12, 12, 1024, 64)` |

- **Neden Python listesi yerine Tensör kullanılır?** Doğrudan GPU belleğine (`cuda`) taşınarak milyonlarca işlemi paralel yapabilir ve eğitim sırasında `loss.backward()` için otomatik türev (autograd) hesaplayabilir.

### 2. Token ve Tokenizasyon (`token`, `BPE`, `tiktoken`, `stoi`/`itos`)
Dil modelleri ham metni doğrudan değil, sayısal kimliklere (token ID) dönüştürülmüş dizileri işler.
- **Karakter Düzeyi (`stoi` / `itos`):** Her benzersiz karakter bir tam sayıya eşlenir (`stoi`: string-to-int, `itos`: int-to-string). `shakespeare_char` veri setinde kullanılır ve `meta.pkl` dosyasında saklanır.
- **BPE (Byte-Pair Encoding) / `tiktoken`:** Sık geçen karakter gruplarını veya alt-kelimeleri tek bir token olarak birleştiren verimli yöntemdir. OpenAI'ın GPT-2 modelleri ve `openwebtext` veri seti `tiktoken` kütüphanesi ile GPT-2 BPE kodlamasını kullanır.

### 3. Sözlük Boyutu (`vocab_size`)
Modelin tanıyabildiği toplam benzersiz token sayısıdır.
- Karakter düzeyindeki küçük veri setlerinde birkaç onluk bir değerken, GPT-2 BPE için gerçek değer `50257`'dir.
- `model.py` ve `train.py` içinde sıfırdan eğitim yapılırken GPU donanım verimliliği (tensör çekirdeklerinin 64'ün katlarıyla daha hızlı çalışması) için `50304` değerine yuvarlanır.
- **Sayısal ID Aralığı:** İndeksleme `0`'dan başladığı için bir tokenın sayısal ID'si en fazla `vocab_size - 1` olabilir (ör. GPT-2'de `0`–`50256`, `shakespeare_char`'da `0`–`64`). `50304`'e yuvarlama yapıldığında `50257`–`50303` arasındaki ek satırlar yalnızca donanım hizalaması (padding) içindir, gerçek bir tokene karşılık gelmez.
- **Diğer modellerden örnekler:** Modern modellerde çok dilli desteği ve kod verimliliğini artırmak için sözlük boyutları giderek büyümüştür:

| Model / Aile | `vocab_size` | Tokenizasyon Yöntemi |
| :--- | :--- | :--- |
| `shakespeare_char` (nanoGPT) | `65` | Karakter düzeyi |
| BERT (`bert-base-uncased`) | `30.522` | WordPiece |
| LLaMA / LLaMA 2 & Mistral 7B | `32.000` | BPE (SentencePiece) |
| GPT-2 / GPT-3 | `50.257` | Bayt düzeyi BPE (`gpt2`) |
| GPT-3.5 / GPT-4 | `100.277` | Bayt düzeyi BPE (`cl100k_base`) |
| Llama 3 / 3.1 / 3.2 | `128.256` | BPE (`tiktoken` tabanlı) |
| **Bilge-9B-Base** *(TÜBİTAK BİLGEM)* | `144.000` | Türkçe odaklı özel BPE (`PreTrainedTokenizerFast`) |
| Qwen 2 / Qwen 2.5 | `~151.936` | Bayt düzeyi BPE |
| GPT-4o | `~200.019` | Bayt düzeyi BPE (`o200k_base`) |
| Gemma / Gemma 2 | `256.000` | BPE (SentencePiece) |
| **Bilge-27B / Translate** *(Gemma 3 tabanlı)* | `262.208` | BPE (SentencePiece — Gemma 3 tokenizer) |

*(Büyük sözlük aynı metni daha az tokenla ifade ederek çıkarımı hızlandırır; ancak gömme `wte` ve çıkış `lm_head` katmanlarındaki parametre/VRAM maliyetini artırır.)*

### 4. Bağlam Uzunluğu / Blok Boyutu (`block_size`)
Modelin tek bir ileri geçişte aynı anda görebildiği ve bir sonraki tokenı tahmin ederken dikkate alabildiği maksimum token sayısıdır (bağlam penceresi).
- Varsayılan GPT-2 ayarında `1024`, hızlı Shakespeare denemelerinde `256` (CPU'da `64`) olarak ayarlanır.
- Bellek ve hesaplama maliyeti `block_size` ile karesel olarak ($O(T^2)$) artar.
- **Diğer modellerden örnekler:** Konum kodlama yöntemlerinin gelişmesiyle (ör. öğrenilen konum gömmeden RoPE ve YaRN ölçeklemeye geçiş) bağlam uzunlukları yüz binlerce tokena ulaşmıştır:

| Model / Aile | Bağlam Uzunluğu (Token) | Konum Kodlama / Not |
| :--- | :--- | :--- |
| `shakespeare_char` (nanoGPT) | `256` *(CPU: `64`)* | Öğrenilen konum gömmesi (`wpe`) |
| BERT (`bert-base-uncased`) | `512` | Öğrenilen konum gömmesi |
| GPT-2 / GPT-3 | `1.024` / `2.048` | Öğrenilen konum gömmesi |
| LLaMA / LLaMA 2 | `2.048` / `4.096` | RoPE |
| Mistral 7B | `8.192` *(v0.2: `32.768`)* | RoPE (Sliding Window Attention) |
| Gemma / Gemma 2 | `8.192` | RoPE |
| GPT-3.5 / GPT-4 | `4.096`–`32.768` *(Turbo: `128.000`)* | Uzun bağlam sürümleriyle genişletildi |
| **Bilge-9B-Base** *(TÜBİTAK BİLGEM)* | `40.960` *(~40K)* | RoPE (türev modellerde YaRN ile `163.840`'a çıkarılabiliyor) |
| Llama 3 / 3.1 & 3.2 | `8.192` / `131.072` *(128K)* | RoPE (Llama 3.1+ ile 128K'ya çıkarıldı) |
| Qwen 2 / Qwen 2.5 | `32.768`–`131.072` *(128K)* | RoPE + YARN / Dual Chunk Attention |
| GPT-4o | `128.000` | Tek seferde ~300 sayfa metin kapasitesi |
| **Bilge-27B / Translate** *(Gemma 3 tabanlı)* | `131.072` *(128K)* | RoPE (Gemma 3 mimarisi) |

### 5. Gömme (`Embedding`, `wte`, `wpe`, `n_embd`)
Ayrık token kimliklerini (sözlükteki her parçaya karşılık gelen benzersiz sayısal ID'ler; ör. `"merhaba"` → `1542`) ve sıra konumlarını (tokenın dizi içindeki kaçıncı pozisyonda yer aldığı; `0, 1, 2, ...`) modelin işleyebileceği sürekli vektör uzayına dönüştürür:
- **`wte` (Word Token Embedding):** Her token ID'sini `n_embd` boyutlu bir vektöre eşleyen arama tablosu (`nn.Embedding(vocab_size, n_embd)`).
- **`wpe` (Word Position Embedding):** Dizideki her pozisyonu (`0` ile `block_size - 1` arası) `n_embd` boyutlu bir vektöre eşler; böylece model kelimelerin sırasını öğrenir.
- **`n_embd`:** Her token temsilinin vektör uzunluğudur (ör. GPT-2 124M için `768`).
- **Neden ikisi de gereklidir?** Transformer tüm tokenları aynı anda (paralel) işlediği için doğal olarak sıra bilgisinden yoksundur. Token ID kelimenin sözlükteki sabit *"kimliği"*, sıra konumu ise cümledeki *"adresi"*dir. Konum bilgisi olmasaydı model `"Ali Veli'yi aradı"` ile `"Veli Ali'yi aradı"` cümlelerini ayırt edemezdi. `model.py` içinde `tok_emb + pos_emb` toplanarak modele hem *ne* söylendiği hem de *hangi sırayla* söylendiği birlikte verilir.
- **Modellere göre vektör uzunlukları (`n_embd` / `hidden_size`):** Modelin kapasitesi büyüdükçe her tokenı temsil eden vektörün boyutu da büyür:

| Model / Aile | Vektör Uzunluğu (`n_embd`) | Not |
| :--- | :--- | :--- |
| `shakespeare_char` (nanoGPT) | `384` *(CPU: `128`)* | Hızlı denemeler için küçük boyut |
| BERT (`bert-base-uncased`) | `768` | Base kodlayıcı boyutu |
| GPT-2 (`124M` / `Medium` / `Large` / `XL`) | `768` / `1.024` / `1.280` / `1.600` | `model.py` içinde tanımlı 4 varyant |
| Qwen 2.5 (`7B`) | `3.584` | `Qwen2.5-7B` (`Qwen3-8B`: `4.096`) |
| Gemma 2 (`9B` / `27B`) | `3.584` / `4.608` | `Gemma 2` ailesi |
| LLaMA / LLaMA 2 (`7B` / `13B` / `70B`) | `4.096` / `5.120` / `8.192` | `Mistral 7B`: `4.096` |
| Llama 3 (`8B` / `70B` / `405B`) | `4.096` / `8.192` / `16.384` | Açık ağırlıklı büyük ölçekler |
| **Bilge-9B-Base** *(TÜBİTAK BİLGEM)* | `4.096` | `144.000 × 4.096` gömme matrisi |
| **Bilge-27B / Translate** *(Gemma 3 tabanlı)* | `5.376` | Gemma 3 27B mimarisi |
| GPT-3 (`175B`) | `12.288` | Büyük ölçekli klasik GPT |

- **`nanoGPT` içinde vektör, matris ve tensör olarak nasıl görünür?** (`n_embd = 768` örneğiyle):
  - **Tek bir token:** `(768,)` şeklinde **1 boyutlu bir vektördür**.
  - **Gömme tablosu (`wte`):** `50.304` tokenın her biri için `768` uzunluğunda bir vektör sakladığından `(50304, 768)` boyutunda **2 boyutlu bir matristir**.
  - **Doğrusal katmanlar (`c_proj`, `c_fc`):** `768` uzunluğundaki vektörle çarpılabilmeleri için `(768, 768)` veya `(768, 3072)` boyutunda **ağırlık matrisleridir**.
  - **Eğitim sırasındaki veri (`x`):** `batch_size = 12` ve `block_size = 1024` olduğunda, modelin içinde akan veri `(12, 1024, 768)` boyutunda **3 boyutlu bir tensördür**.

### 6. Ağırlık ve Parametre (`weight`, `parameter`)
Yapay sinir ağının katmanlarındaki öğrenilebilir sayısal katsayılardır; modelin *"öğrendiği"* tüm bilgi bu sayıların (matris ve vektörlerin) değerlerinde saklanır.
- **Parametre Sayısı:** Modeldeki tüm ağırlıkların (ve varsa `bias` değerlerinin) toplam adedidir (`model.py` içindeki `get_num_params()`). Örneğin **GPT-2 (124M)** dendiğinde modelin içinde yaklaşık 124 milyon adet ayarlanabilir sayı bulunur.
- **Eğitim Süreci:** Başlangıçta rastgele küçük değerlerle başlatılırlar (`_init_weights`); eğitim sırasında her adımda modelin yaptığı hataya (kayıp) göre bu ağırlıklar güncellenir.

### 7. Yığın ve Yığın Boyutu (`batch`, `batch_size`, `micro-batch`)
Modelin ağırlıkları güncellemeden önce tek bir adımda paralel olarak işlediği girdi-hedef dizi çifti sayısıdır. Tek seferde tek bir metin parçası yerine bir yığın (batch) işlemek hem GPU'nun paralel işlem gücünden tam yararlanmayı sağlar hem de gradyan güncellemelerini daha kararlı hale getirir.

- **`X` (Girdi) ve `Y` (Hedef) Nasıl Oluşur?**
  `train.py` içindeki `get_batch()` fonksiyonu veri akışından rastgele `batch_size` adet başlangıç noktası seçer ve her birinden `block_size` uzunluğunda bir girdi (`X`) ile onun **1 token sağa kaydırılmış** halini hedef (`Y`) olarak alır.
  - *Örnek (`batch_size = 2`, `block_size = 4`):* Veri akışımız `[10, 24, 53, 8, 91, 42, 7, ...]` olsun:
    - 1. örnek (`i = 0`): `X[0] = [10, 24, 53, 8]` → `Y[0] = [24, 53, 8, 91]`
    - 2. örnek (`i = 2`): `X[1] = [53, 8, 91, 42]` → `Y[1] = [8, 91, 42, 7]`
  - Böylece hem `X` hem `Y` `(2, 4)` boyutunda bir tensör olur ve model tek adımda toplam `2 × 4 = 8` adet "bir sonraki tokenı tahmin et" örneği üzerinden öğrenir.
- **`micro-batch` ve Efektif Yığın Boyutu:**
  GPU belleği (VRAM) büyük bir yığını tek seferde almaya yetmediğinde `gradient_accumulation_steps` kullanılır. Bu durumda `batch_size`, her mikro adımda GPU'ya giren **micro-batch** boyutunu ifade eder.
  - *`train.py` varsayılan GPT-2 örneği:* `batch_size = 12` (micro-batch), `block_size = 1024`, `gradient_accumulation_steps = 40` (`5 * 8`). Tek bir ağırlık güncellemesinde (`tokens_per_iter`) işlenen **efektif yığın boyutu**: `12 × 40 = 480` dizi, yani `480 × 1024 = 491.520` (~0,5 milyon) tokendir.
- **Denge:** `batch_size` büyüdükçe VRAM kullanımı artar ancak eğitim daha kararlı ilerler; küçüldükçe VRAM ihtiyacı azalır fakat kayıp eğrisi daha gürültülü olur (ör. CPU denemelerinde `batch_size = 12`, `block_size = 64` kullanılır).

### 8. Transformer Bloğu ve Katman Sayısı (`Block`, `n_layer`)
GPT mimarisinin temel tekrar eden yapı taşıdır (`model.py` içindeki `Block` sınıfı). Her blok sırasıyla bir `LayerNorm`, bir `CausalSelfAttention`, ikinci bir `LayerNorm` ve bir `MLP` katmanından oluşur. `n_layer`, modelde üst üste kaç adet `Block` bulunduğunu belirler (ör. GPT-2 124M'de `12`, GPT-2 XL'de `48`).

---

## 2. Mimari ve İleri Geçiş (Forward Pass) Kavramları

### 9. Nedensel Öz-Dikkat (`CausalSelfAttention`, `n_head`, `Q/K/V`)
Dizideki her tokenın kendisinden önceki tokenlarla ne kadar ilişki kuracağını hesaplayan mekanizmadır:
- **`Q` (Query - Sorgu), `K` (Key - Anahtar), `V` (Value - Değer):** Girdi vektörlerinden `c_attn` doğrusal katmanı ile üretilen üç projeksiyondur.
- **`n_head` (Dikkat Başlığı Sayısı):** `n_embd` boyutu `n_head` adet paralel başlığa bölünür; her başlık farklı dilsel ilişkilere odaklanabilir.
- **Nedensel Maske (Causal Mask):** Bir tokenın yalnızca kendisini ve solundaki (geçmişteki) tokenları görmesini sağlar; gelecekteki tokenların dikkat skorları `-inf` yapılarak sıfırlanır.

### 10. Çok Katmanlı Algılayıcı (`MLP`, `c_fc`, `GELU`, `c_proj`)
Dikkat katmanından sonra her token pozisyonuna bağımsız olarak uygulanan ileri beslemeli yapay sinir ağıdır:
- `c_fc` katmanı boyutu `n_embd` değerinden `4 * n_embd` değerine genişletir.
- **`GELU` (Gaussian Error Linear Unit):** Doğrusal olmayan aktivasyon fonksiyonu uygulanır.
- `c_proj` katmanı boyutu tekrar `n_embd` değerine indirir.

### 11. Katman Normalizasyonu ve Sapma (`LayerNorm`, `bias`)
- **`LayerNorm`:** Her token vektörünün kendi içindeki ortalama ve varyansını normalize ederek eğitimi kararlı hale getirir. nanoGPT, GPT-2 gibi **Pre-LN** (dikkat ve MLP'den *önce* normalizasyon) yapısını kullanır.
- **`bias`:** `Linear` ve `LayerNorm` katmanlarındaki öğrenilebilir kaydırma terimidir. `bias=False` yapmak modern modellerde biraz daha hızlı ve hafifçe daha iyi sonuç verir; ancak resmi GPT-2 ağırlıklarını yüklerken `bias=True` zorunludur.

### 12. Artık Bağlantılar (Residual Connections)
`Block.forward` içinde görülen `x = x + self.attn(...)` ve `x = x + self.mlp(...)` yapısıdır. Katman girdisinin doğrudan çıktıya eklenmesi, derin ağlarda gradyanların geriye doğru kaybolmadan akmasını sağlar.

### 13. Logitler ve Çıkış Katmanı (`logits`, `lm_head`)
- **`lm_head`:** Son Transformer bloğunun ve `ln_f` normalizasyonunun çıktısını `n_embd` boyutundan `vocab_size` boyutuna dönüştüren doğrusal katmandır.
- **`logits`:** Sözlükteki her token için üretilen ham, normalize edilmemiş tahmin skorlarıdır. Çıkarım sırasında optimizasyon için yalnızca dizinin en son pozisyonu (`x[:, [-1], :]`) için hesaplanır.

### 14. Ağırlık Paylaşımı (Weight Tying)
`model.py` içinde `self.transformer.wte.weight = self.lm_head.weight` satırıyla girişteki token gömme matrisi ile çıkıştaki `lm_head` ağırlık matrisi aynı belleği paylaşır. Bu yöntem toplam parametre sayısını azaltır ve genellikle dil modelleme performansını artırır.

---

## 3. Eğitim, Optimizasyon ve Kayıp Kavramları

### 15. Kayıp Fonksiyonu ve Çapraz Entropi (`loss`, `cross_entropy`, `train loss` / `val loss`)
Modelin ürettiği `logits` ile gerçek bir sonraki token (`targets`) arasındaki hatayı ölçmek için `F.cross_entropy` kullanılır.
- **`train loss`:** Eğitim verisi üzerindeki hata.
- **`val loss`:** Modelin eğitim sırasında görmediği doğrulama verisi (`val.bin`) üzerindeki hata; ezberlemeyi (overfitting) takip etmek için kullanılır.

### 16. İterasyon ve Eğitim Döngüsü (`iter_num`, `max_iters`, `eval_interval`, `eval_iters`)
- **`iter_num`:** Tamamlanan optimizasyon adımı sayacı (`max_iters` sınırına kadar devam eder).
- **`eval_interval`:** Kaç iterasyonda bir `estimate_loss()` çağrılarak `train` ve `val` kayıplarının ölçüleceğini belirler.
- **`eval_iters`:** Kayıp tahmininin gürültüsünü azaltmak için her değerlendirmede ortalaması alınan yığın sayısıdır.

### 17. Öğrenme Oranı ve Zamanlayıcı (`learning_rate`, `warmup_iters`, `lr_decay_iters`, `min_lr`)
`train.py` içindeki `get_lr()` fonksiyonu **Isınmalı Kosinüs Düşüşü (Cosine Decay with Warmup)** uygular:
- **`warmup_iters`:** İlk adımlarda öğrenme oranı `0`'dan `learning_rate` değerine doğrusal olarak çıkarılır (eğitimin başında ani sıçramaları önler).
- **`lr_decay_iters` & `min_lr`:** Isınma sonrasında öğrenme oranı bir kosinüs eğrisi boyunca `min_lr` değerine kadar kademeli olarak düşürülür.

### 18. AdamW Optimize Edicisi (`AdamW`, `weight_decay`, `beta1`, `beta2`, `fused`)
Ağırlıkları gradyanlara göre güncelleyen standart optimize edicidir (`configure_optimizers`):
- **`weight_decay`:** Aşırı büyüyen ağırlıkları cezalandıran L2 düzenlileştirme katsayısıdır. Yalnızca 2 boyutlu ve üzeri tensörlere (matris çarpımları ve gömmeler) uygulanır; 1 boyutlu `bias` ve `LayerNorm` parametrelerine uygulanmaz.
- **`beta1`, `beta2`:** Birinci (momentum) ve ikinci moment hareketli ortalama katsayıları (`0.9` ve `0.95`).
- **`fused`:** CUDA üzerinde birden fazla çekirdek işlemini tek bir hızlı çekirdekte birleştiren PyTorch optimizasyonu.

### 19. Düzenlileştirme (`dropout`)
Eğitim sırasında ağdaki nöron çıktılarının rastgele bir oranını sıfırlayarak modelin eğitim verisini ezberlemesini önler. Büyük veri setlerinde ön-eğitim yaparken genellikle `0.0`, küçük veri setlerinde ince ayar yaparken `0.1` veya `0.2` civarında kullanılır. Çıkarım (`model.eval()`) sırasında otomatik olarak devre dışı kalır.

### 20. Gradyan Biriktirme (`gradient_accumulation_steps`)
Tek bir GPU belleğine sığmayan büyük yığın boyutlarını simüle etmek için kullanılır. Ağırlıklar güncellenmeden önce `gradient_accumulation_steps` kadar mikro-adım boyunca ileri/geri geçiş yapılır ve gradyanlar toplanır (kayıp bu sayıya bölünerek ölçeklenir).

### 21. Gradyan Kırpma (`grad_clip`)
Eğitim sırasında nadiren oluşabilen aşırı büyük gradyanların (gradient explosion) ağırlıkları bozmasını önlemek için gradyanların toplam normunu belirli bir eşik değerle (varsayılan `1.0`) sınırlar (`clip_grad_norm_`).

### 22. Kontrol Noktası ve Durum Sözlüğü (`checkpoint`, `ckpt.pt`, `out_dir`, `init_from`, `state_dict`)
- **`state_dict`:** Modelin veya optimize edicinin tüm öğrenilebilir parametrelerini ve durumlarını içeren Python sözlüğü.
- **`ckpt.pt` / `out_dir`:** Eğitim sırasında en iyi doğrulama kaybı elde edildiğinde (veya `always_save_checkpoint=True` ise her değerlendirmede) `out_dir` dizinine kaydedilen kontrol noktası dosyası.
- **`init_from`:** Eğitimin veya örneklemenin başlangıç modunu belirler: `'scratch'` (sıfırdan), `'resume'` (`ckpt.pt` dosyasından devam) veya `'gpt2*'` (OpenAI ön-eğitimli ağırlıkları).

---

## 4. Ön-Eğitim, İnce Ayar ve Çıkarım (Örnekleme) Kavramları

### 23. Ön-Eğitim (`pretraining` / `scratch`) ve İnce Ayar (`finetuning`)
- **Ön-Eğitim:** Modelin OpenWebText gibi büyük ve genel bir metin derlemi üzerinde sıfırdan eğitilerek dilin yapısını öğrenmesi.
- **İnce Ayar:** Ön-eğitimli bir modelin (`init_from='gpt2*'`) daha küçük ve spesifik bir veri seti (ör. Shakespeare) üzerinde çok daha düşük bir öğrenme oranı ve daha az iterasyonla özelleştirilmesi.

### 24. Temel Değerler ve Alan Farkı (`baselines`, `domain gap`)
- **Baselines:** OpenAI'ın yayınladığı GPT-2 modellerinin (`124M`, `350M`, `774M`, `1558M`) OpenWebText üzerindeki değerlendirme kayıpları referans (temel değer) olarak kullanılır.
- **Domain Gap:** Orijinal GPT-2 kapalı *WebText* veri seti üzerinde eğitildiği için, açık yeniden üretim olan *OpenWebText* üzerinde doğrudan değerlendirildiğinde (`3.11` val loss) bir alan farkı görülür; kısa bir ince ayar ile bu kayıp `~2.85` seviyesine iner.

### 25. Çıkarım ve Otoregresif Üretim (`inference`, `sampling`, `generate`, `prompt`)
`sample.py` içinde yürütülen metin üretme sürecidir:
- Model `model.eval()` moduna alınır ve bellek tasarrufu için `torch.no_grad()` içinde çalıştırılır.
- Kullanıcıdan alınan başlangıç metni (`start` / `prompt`) kodlanır ve `model.generate()` her adımda tek bir yeni token tahmin edip dizinin sonuna ekleyerek (`max_new_tokens` kadar) otoregresif üretim yapar.

### 26. Softmax, Sıcaklık ve Top-K Örnekleme (`F.softmax`, `temperature`, `top_k`)
Üretim sırasında bir sonraki tokenın nasıl seçileceğini kontrol eden parametrelerdir:
- **`F.softmax`:** Ham `logits` değerlerini toplamı `1` olan olasılık dağılımına çevirir.
- **`temperature`:** Logitleri bölerek dağılımın keskinliğini ayarlar. `< 1.0` değerler modeli daha tutarlı/deterministik, `> 1.0` değerler daha yaratıcı/rastgele yapar.
- **`top_k`:** Yalnızca en yüksek olasılığa sahip `k` adet tokenı tutar, geri kalanların olasılığını sıfırlar (`-inf` atayarak); böylece modelin çok düşük olasılıklı anlamsız tokenlar seçmesini engeller.

---

## 5. Donanım, Performans ve İleri Düzey Sistem Kavramları

### 27. Hesaplama Cihazları (`device`: `cuda`, `cpu`, `mps`)
Modelin ve tensörlerin çalıştırılacağı donanımı seçer: NVIDIA GPU'lar için `'cuda'`, standart işlemci için `'cpu'`, Apple Silicon Mac'lerdeki GPU hızlandırması için `'mps'` (Metal Performance Shaders).

### 28. Karma Hassasiyet ve Veri Tipleri (`dtype`, `float32`, `bfloat16`, `float16`, `TF32`, `autocast`, `GradScaler`)
Eğitimi hızlandırmak ve VRAM kullanımını düşürmek için kullanılan sayısal hassasiyet ayarlarıdır:
- **`torch.amp.autocast`:** İşlemleri otomatik olarak uygun hassasiyette çalıştırır (`bfloat16` modern A100 gibi GPU'larda geniş dinamik aralık sunar; `float16` daha eski GPU'larda kullanılır).
- **`GradScaler`:** `float16` kullanılırken çok küçük gradyanların sıfıra yuvarlanmasını (underflow) önlemek için kaybı ölçekler.
- **`TF32`:** Ampere ve sonrası NVIDIA GPU'larda matris çarpımlarını hızlandıran donanım formatıdır.

### 29. PyTorch 2.0 Derleme (`torch.compile`)
PyTorch 2.0 ile gelen bu özellik, Python model kodunu optimize edilmiş düşük seviyeli makine/GPU koduna derleyerek tek satırla önemli bir hız artışı sağlar (ör. iterasyon süresini ~250ms'den ~135ms'ye düşürür). Desteklenmeyen ortamlarda `--compile=False` ile kapatılabilir.

### 30. Flash Attention (`scaled_dot_product_attention`)
PyTorch 2.0+ içinde yer alan `F.scaled_dot_product_attention` fonksiyonunu kullanarak dikkat matrisini GPU'nun yavaş ana belleğine (HBM) yazmadan hızlı SRAM üzerinde hesaplar; hem hızı artırır hem de bellek kullanımını ciddi ölçüde düşürür.

### 31. Dağıtık Veri Paralelliği (`DDP`, `torchrun`, `nccl`, `RANK`, `WORLD_SIZE`)
Modeli birden fazla GPU veya birden fazla sunucu düğümü (node) üzerinde paralel eğitmek için kullanılır:
- **`torchrun`:** Çoklu GPU/düğüm süreçlerini başlatan araçtır.
- **`nccl`:** NVIDIA GPU'lar arası hızlı iletişim arka ucudur (`backend`). Infiniband olmayan sistemlerde `NCCL_IB_DISABLE=1` gerekebilir.
- **`RANK` / `LOCAL_RANK` / `WORLD_SIZE`:** Sırasıyla işlemin genel numarası, makinedeki yerel GPU numarası ve toplam GPU sayısıdır. Günlükleme ve checkpoint kaydetme işlerini yalnızca `ddp_rank == 0` olan `master_process` yapar.

### 32. Bellek Eşlemeli Veri Okuma (`np.memmap`, `uint16`, `train.bin` / `val.bin`)
OpenWebText gibi gigabaytlarca yer kaplayan veri setlerini RAM'e tamamen yüklemek yerine `np.memmap` ile doğrudan diskteki ikili dosyalardan (`uint16` tipinde) yalnızca ihtiyaç duyulan parçaları anlık olarak okur.

### 33. Model FLOPs Kullanım Oranı (`MFU`, `estimate_mfu`)
Modelin eğitim sırasında donanımın teorik maksimum işlem gücünün (örneğin NVIDIA A100 için `312 TFLOPS` bfloat16) yüzde kaçını verimli kullanabildiğini ölçen performans metriğidir.

### 34. Model Cerrahisi ve Ağırlık Dönüşümü (`crop_block_size`, `Conv1D` → `Linear`)
- **`crop_block_size`:** `1024` bağlam boyutuna sahip ön-eğitimli bir GPT-2 modelinin konum gömmelerini (`wpe`) ve dikkat maskelerini keserek daha küçük bir `block_size` ile çalışacak şekilde uyarlanmasıdır.
- **`Conv1D` → `Linear` Transpozu:** Hugging Face/OpenAI GPT-2 ağırlıkları `Conv1D` formatında saklandığı için `from_pretrained` sırasında bu ağırlıkların transpozu (`.t()`) alınarak standart PyTorch `nn.Linear` katmanlarına kopyalanır.

### 35. Profilleme ve Günlükleme (`torch.profiler`, `wandb`, `bench.py`)
- **`bench.py` ve `torch.profiler`:** Eğitim döngüsünün karmaşıklığı olmadan modelin iterasyon hızını, MFU değerini ve CPU/CUDA darboğazlarını ölçmek için kullanılır.
- **`wandb` (Weights & Biases):** Eğitim boyunca `train/loss`, `val/loss`, öğrenme oranı (`lr`) ve `mfu` gibi metrikleri görselleştirmek için isteğe bağlı kullanılan izleme aracıdır.
