# nanoGPT Algoritmalar ve Akış Rehberi

Bu doküman, `nanoGPT` kod tabanında ([`model.py`](model.py), [`train.py`](train.py), [`sample.py`](sample.py), [`bench.py`](bench.py) ve `data/*/prepare.py`) kullanılan tüm algoritmaları, bunların literatürdeki **bilinen standart isimlerini**, çalışma mantıklarını ve **Mermaid akış diyagramlarıyla** görselleştirmelerini bir araya getirir.

> Temel terimler için ayrıca [KAVRAMLAR.md](KAVRAMLAR.md) rehberine göz atabilirsiniz.

---

## 1. Uçtan Uca Sistem Akışı

`nanoGPT` üç ana aşamadan oluşur:
1. **Veri Hazırlama (`prepare.py`):** Ham metinler token ID'lerine dönüştürülüp `uint16` ikili (`train.bin`, `val.bin`) dosyalarına yazılır.
2. **Eğitim (`train.py`):** Bellek eşlemeli (`memmap`) dosyalardan rastgele bağlam pencereleri çekilir; GPT modeli karma hassasiyet (AMP), gradyan biriktirme ve çoklu GPU (DDP) desteğiyle eğitilir.
3. **Çıkarım / Metin Üretimi (`sample.py`):** Eğitilen kontrol noktası (`ckpt.pt`) yüklenerek başlangıç istemi (prompt) üzerinden adım adım yeni token'lar üretilir.

```mermaid
flowchart LR
    subgraph VeriHazirlama["1. Veri Hazırlama (prepare.py)"]
        Raw["Ham Metin / OpenWebText"] --> Tok{"Tokenizer Seçimi"}
        Tok -->|"GPT-2 BPE"| BPE["tiktoken BPE (vocab=50257)"]
        Tok -->|"Karakter Düzeyi"| Char["stoi / itos + meta.pkl"]
        BPE --> Bin["train.bin & val.bin (uint16 memmap)"]
        Char --> Bin
    end

    subgraph Egitim["2. Eğitim (train.py)"]
        Bin --> Loader["get_batch (Rastgele Pencere + pin_memory)"]
        Loader --> Model["GPT Modeli (Pre-LN Transformer)"]
        Model --> Opt["AdamW + Cosine LR + GradScaler"]
        Opt -->|"Checkpoint"| Ckpt["out/ckpt.pt"]
    end

    subgraph Uretim["3. Çıkarım / Üretim (sample.py)"]
        Ckpt --> LoadModel["Model & Tokenizer Yükle"]
        Prompt["Başlangıç İstemi (Prompt)"] --> Gen["Autoregressive Loop (Temp + Top-k)"]
        LoadModel --> Gen
        Gen --> OutText["Üretilen Metin"]
    end
```

---

## 2. Model Mimarisi Algoritmaları ([`model.py`](model.py))

`nanoGPT`, yalnızca kod çözücü bloklarından oluşan **GPT-2** mimarisini uygular. Kodda kullanılan temel mimari algoritmalar ve bilinen adları şunlardır:

| Kod İçi Bileşen | Bilinen Standart Adı | Referans / Açıklama |
| :--- | :--- | :--- |
| `GPT` | **Decoder-Only Transformer (GPT-2)** | Radford et al. (2019). Yalnızca nedensel (causal) dikkat katmanları içeren özbağlanımlı dil modeli. |
| `Block` | **Pre-LN Residual Transformer Block** | Xiong et al. (2020). `LayerNorm`, Attention ve MLP'den *önce* uygulanır (`x + Attn(LN(x))`). Bu yerleşim gradyan akışını kararlı hale getirir. |
| `CausalSelfAttention` (PyTorch >= 2.0) | **FlashAttention** | Dao et al. (2022). `F.scaled_dot_product_attention(..., is_causal=True)` ile GPU SRAM'ini verimli kullanan, bloklamalı (tiled) tam dikkat hesabı. |
| `CausalSelfAttention` (Fallback) | **Masked Scaled Dot-Product Multi-Head Attention** | Vaswani et al. (2017). Alt üçgensel (`torch.tril`) maske ile gelecekteki token'lara bakılmasını engelleyen klasik dikkat mekanizması: $\text{softmax}(QK^T/\sqrt{d_k} + M)V$. |
| `MLP` | **Position-wise FFN with GELU** | Hendrycks & Gimpel (2016). Gömme boyutunu 4 kat genişletip geri düşüren iki katmanlı ileri beslemeli ağ ve **Gaussian Error Linear Unit (GELU)** aktivasyonu. |
| `LayerNorm` | **Layer Normalization** | Ba et al. (2016). Her token'ın özellik vektörü boyunca ortalama ve varyans normalizasyonu (`bias=False` seçeneğiyle). |
| `wte.weight = lm_head.weight` | **Weight Tying (Parametre Paylaşımı)** | Press & Wolf (2017). Girdi token gömme tablosu ile çıkış projeksiyon katmanının aynı ağırlık matrisini paylaşması. |
| `_init_weights` + `c_proj` ölçekleme | **GPT-2 Scaled Residual Initialization** | Tüm ağırlıklar $\mathcal{N}(0, 0.02)$ ile başlatılır; derin ağlarda varyans patlamasını önlemek için artık projeksiyonlar (`c_proj`) $1/\sqrt{2 \cdot n_{\text{layer}}}$ ile ölçeklenir. |
| `GPT.forward` (kayıp hesabı) | **Cross-Entropy Loss (Next-Token Prediction)** | Bir sonraki token tahmini için çok sınıflı çapraz entropi (negatif log-olabilirlik) kaybı. |
| `GPT.estimate_mfu` | **Model FLOPs Utilization (MFU)** | PaLM (Chowdhery et al., 2022). Token başına $6N + 12LHQT$ FLOP yaklaşımıyla donanım (A100 312 TFLOPS) kullanım oranı ölçümü. |

### GPT İleri Geçiş ve Transformer Bloğu Akışı

```mermaid
flowchart TD
    Idx["Girdi Token ID'leri idx (B, T)"] --> WTE["wte: Token Embedding (V, C)"]
    Pos["Konum İndeksleri 0..T-1"] --> WPE["wpe: Position Embedding (block_size, C)"]
    WTE --> AddEmb["Toplama + Dropout"]
    WPE --> AddEmb

    AddEmb --> BlockLoop["N x Transformer Block"]

    subgraph TransformerBlock["Block (Pre-LN Residual)"]
        direction TB
        XIn["Girdi x"] --> LN1["LayerNorm (ln_1)"]
        LN1 --> QKV["c_attn: Linear (C -> 3C) -> Q, K, V"]
        QKV --> FlashCheck{"PyTorch >= 2.0 (Flash Attention)?"}
        FlashCheck -->|"Evet"| Flash["scaled_dot_product_attention (is_causal=True)"]
        FlashCheck -->|"Hayır"| Manual["(Q @ K^T / sqrt(d_k)) -> Tril Mask (-inf) -> Softmax -> Dropout -> @ V"]
        Flash --> Proj1["c_proj + resid_dropout"]
        Manual --> Proj1
        Proj1 --> Res1["Artık Bağlantı: x = x + Attn(LN1(x))"]
        XIn --> Res1

        Res1 --> LN2["LayerNorm (ln_2)"]
        LN2 --> FC["c_fc: Linear (C -> 4C)"]
        FC --> GELU["GELU Aktivasyonu"]
        GELU --> Proj2["c_proj: Linear (4C -> C) + Dropout"]
        Proj2 --> Res2["Artık Bağlantı: x = x + MLP(LN2(x))"]
        Res1 --> Res2
    end

    BlockLoop --> LNF["Son LayerNorm (ln_f)"]
    LNF --> ModeCheck{"Eğitim mi (targets != None)?"}
    ModeCheck -->|"Evet"| LMHeadTrain["lm_head (Weight Tied wte) -> Tüm T Konumları"]
    ModeCheck -->|"Hayır (Çıkarım)"| LMHeadInf["lm_head -> Yalnızca Son Konum ([:, -1, :])"]
    LMHeadTrain --> Loss["Cross-Entropy Loss"]
```

---

## 3. Optimizasyon ve Eğitim Algoritmaları ([`train.py`](train.py))

Büyük dil modellerini kararlı ve hızlı eğitmek için [`train.py`](train.py) içinde birden fazla standart optimizasyon ve sistem algoritması bir arada çalışır:

| Kod İçi Bileşen | Bilinen Standart Adı | Referans / Açıklama |
| :--- | :--- | :--- |
| `configure_optimizers` | **AdamW (Decoupled Weight Decay) + Selective Decay** | Loshchilov & Hutter (2017). Yalnızca 2B ve üzeri tensörlere (matris çarpımları ve gömmeler) ağırlık azaltımı uygulanır; bias ve LayerNorm parametreleri muaf tutulur. CUDA üzerinde destekleniyorsa **Fused AdamW** kullanılır. |
| `get_lr` | **Cosine Annealing with Linear Warmup** | Loshchilov & Hutter (2016). Başlangıçta doğrusal ısınma (`warmup_iters`), ardından `min_lr` değerine kadar kosinüs eğrisi boyunca düşüş. |
| `gradient_accumulation_steps` | **Gradient Accumulation** | Donanım belleğine sığmayan büyük yığın boyutlarını simüle etmek için kaybı adım sayısına bölerek birden fazla mikro-adım boyunca gradyan biriktirme. |
| `clip_grad_norm_` | **Global Gradient Norm Clipping** | Pascanu et al. (2013). Tüm model parametrelerinin toplam L2 gradyan normunu `grad_clip` eşiğiyle sınırlayarak ani gradyan patlamalarını engelleme. |
| `torch.amp.autocast` + `GradScaler` | **Automatic Mixed Precision (AMP) & Dynamic Loss Scaling** | Micikevicius et al. (2017). `bfloat16`/`float16` ile hesaplamayı hızlandırma ve `float16` kullanıldığında `GradScaler` ile sayısal taşmayı (underflow) önleme. |
| `DDP` + `require_backward_grad_sync` | **Distributed Data Parallel (DDP) & Deferred Sync** | Çoklu GPU/düğüm üzerinde veri paralelliği. Gradyan senkronizasyonu (AllReduce) yalnızca son mikro-adımda etkinleştirilerek iletişim maliyeti azaltılır. |
| `get_batch` | **Memory-Mapped I/O + Asynchronous Prefetching** | `np.memmap` ile diski RAM'e kopyalamadan okuma ve `pin_memory().to(device, non_blocking=True)` ile GPU hesaplaması sürerken bir sonraki yığını arka planda aktarma. |
| `running_mfu` | **Exponential Moving Average (EMA)** | Anlık MFU dalgalanmalarını yumuşatmak için `0.9 * running_mfu + 0.1 * mfu` üstel hareketli ortalaması. |
| `torch.compile` | **Graph Compilation (TorchDynamo / Inductor)** | PyTorch 2.0 ile model grafiğini derleyip çekirdekleri birleştirerek (kernel fusion) hızlandırma. |

### Dağıtık Eğitim Döngüsü Akışı

```mermaid
flowchart TD
    Start(["Eğitim İterasyonu Başlangıcı (iter_num)"]) --> LR["get_lr(iter_num): Linear Warmup + Cosine Decay"]
    LR --> EvalCheck{"iter_num % eval_interval == 0 ve master_process?"}
    EvalCheck -->|"Evet"| Eval["estimate_loss() (train & val)"]
    Eval --> SaveCheck{"val_loss < best_val_loss veya always_save?"}
    SaveCheck -->|"Evet"| Save["ckpt.pt Kaydet"]
    SaveCheck -->|"Hayır"| MicroStart
    Save --> MicroStart
    EvalCheck -->|"Hayır"| MicroStart

    MicroStart["Mikro-Adım Döngüsü (micro_step = 0 .. grad_accum - 1)"] --> SyncCheck{"DDP aktif mi?"}
    SyncCheck -->|"Evet"| SyncFlag["require_backward_grad_sync = (son mikro-adım mı?)"]
    SyncCheck -->|"Hayır"| Fwd
    SyncFlag --> Fwd["AMP autocast: logits, loss = model(X, Y)"]
    Fwd --> ScaleLoss["loss = loss / grad_accum"]
    ScaleLoss --> Prefetch["Eşzamansız Ön-Getirme: X, Y = get_batch('train')"]
    Prefetch --> Backward["scaler.scale(loss).backward()"]
    Backward --> MoreMicro{"Daha fazla mikro-adım var mı?"}
    MoreMicro -->|"Evet"| MicroStart

    MoreMicro -->|"Hayır"| ClipCheck{"grad_clip != 0.0?"}
    ClipCheck -->|"Evet"| UnscaleClip["scaler.unscale_(optimizer) -> clip_grad_norm_"]
    ClipCheck -->|"Hayır"| Step
    UnscaleClip --> Step["scaler.step(optimizer) -> AdamW (Fused)"]
    Step --> UpdateScaler["scaler.update() -> optimizer.zero_grad(set_to_none=True)"]
    UpdateScaler --> Log["MFU (EMA) & Kayıp Günlükleme"]
    Log --> DoneCheck{"iter_num > max_iters?"}
    DoneCheck -->|"Hayır"| Start
    DoneCheck -->|"Evet"| End(["Eğitim Bitişi / destroy_process_group"])
```

### Öğrenme Oranı Zamanlayıcısı (`get_lr`)

Öğrenme oranı, eğitim adımı `it` değerine göre 3 aşamalı bir politika izler:

```mermaid
flowchart LR
    Iter["İterasyon (it)"] --> Cond1{"it < warmup_iters?"}
    Cond1 -->|"Evet"| Phase1["Faz 1: Doğrusal Isınma (Linear Warmup)
    lr = max_lr * (it + 1) / (warmup_iters + 1)"]
    Cond1 -->|"Hayır"| Cond2{"it > lr_decay_iters?"}
    Cond2 -->|"Evet"| Phase3["Faz 3: Sabit Minimum
    lr = min_lr"]
    Cond2 -->|"Hayır"| Phase2["Faz 2: Kosinüs Düşüşü (Cosine Decay)
    coeff = 0.5 * (1 + cos(pi * decay_ratio))
    lr = min_lr + coeff * (max_lr - min_lr)"]
```

---

## 4. Metin Üretimi ve Veri Hazırlama Algoritmaları ([`sample.py`](sample.py) & `prepare.py`)

Model eğitildikten sonra metin üretimi ve veri ön-işleme süreçlerinde şu standart algoritmalar kullanılır:

| Kod İçi Bileşen | Bilinen Standart Adı | Referans / Açıklama |
| :--- | :--- | :--- |
| `GPT.generate` (döngü) | **Autoregressive Decoding (Sliding Window)** | Üretilen her yeni token diziye eklenir; dizi `block_size`'ı aşarsa son `block_size` token penceresi alınarak sonraki tahmin yapılır. |
| `logits / temperature` | **Temperature Scaling** | Ackley et al. (1985). Sıcaklık `< 1.0` dağılımı keskinleştirip daha deterministik, `> 1.0` ise daha yaratıcı/rastgele çıktılar üretir. |
| `torch.topk` maskeleme | **Top-k Sampling** | Fan et al. (2018). Yalnızca en yüksek olasılıklı $k$ token adayını tutup geri kalanları $-\infty$ ile eleyerek anlamsız düşük olasılıklı seçimleri engelleme. |
| `torch.multinomial` | **Multinomial (Categorical) Sampling** | Softmax ile elde edilen olasılık dağılımından rastgele bir sonraki token'ı çekme. |
| `tiktoken` (`openwebtext/prepare.py`) | **Byte Pair Encoding (BPE) & Sharded Streaming** | Sennrich et al. (2016) / GPT-2 BPE. Çoklu işlemci ile tokenize edilen belgeler 1024 parça (shard) halinde akışlı olarak `memmap` dosyasına yazılır. |
| `stoi` / `itos` (`shakespeare_char/prepare.py`) | **Character-Level Lookup Encoding** | Benzersiz karakter kümesini tam sayılara eşleyen birebir sözlük kodlaması. |

### Özbağlanımlı Metin Üretimi Akışı (`GPT.generate`)

```mermaid
flowchart TD
    InSeq["Başlangıç Token Dizisi idx (1, t)"] --> Loop{"step < max_new_tokens?"}
    Loop -->|"Evet"| Crop{"idx.size(1) > block_size?"}
    Crop -->|"Evet"| Slice["Kırp: idx_cond = idx[:, -block_size:]"]
    Crop -->|"Hayır"| Keep["idx_cond = idx"]
    Slice --> ModelFwd["model(idx_cond) -> Son Konum Logitleri"]
    Keep --> ModelFwd
    ModelFwd --> Temp["Temperature Scaling: logits = logits[:, -1, :] / temperature"]
    Temp --> TopKCheck{"top_k is not None?"}
    TopKCheck -->|"Evet"| TopK["Top-k Filtreleme: En iyi k dışındakileri -inf yap"]
    TopKCheck -->|"Hayır"| Softmax
    TopK --> Softmax["F.softmax(logits, dim=-1) -> probs"]
    Softmax --> Sample["torch.multinomial(probs, 1) -> idx_next"]
    Sample --> Concat["idx = torch.cat((idx, idx_next), dim=1)"]
    Concat --> Loop
    Loop -->|"Hayır"| Decode["decode(idx) -> Üretilen Metin"]
```
