"""
Bir GPT Dil Modelinin tam tanımı, tamamı bu tek dosyada yer almaktadır.
Referanslar:
1) OpenAI tarafından yayınlanan resmi GPT-2 TensorFlow uygulaması:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch uygulaması:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

class LayerNorm(nn.Module):
    """ İsteğe bağlı bias içeren LayerNorm. PyTorch doğrudan bias=False seçeneğini desteklemiyor """

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim)) # normalizasyon için öğrenilebilir ölçek (scale) ağırlığı
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None # isteğe bağlı öğrenilebilir kaydırma (bias) parametresi

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # tüm başlıklar (head) için toplu (batch) olarak key, query, value projeksiyonları
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # çıktı projeksiyonu: dikkat başlıklarının birleştirilmiş çıktısını gömme boyutuna dönüştürür
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # düzenlileştirme (regularization)
        self.attn_dropout = nn.Dropout(config.dropout) # dikkat ağırlıklarına uygulanan dropout katmanı
        self.resid_dropout = nn.Dropout(config.dropout) # artık (residual) bağlantıya uygulanan dropout katmanı
        self.n_head = config.n_head # dikkat başlığı (attention head) sayısı
        self.n_embd = config.n_embd # token gömme (embedding) vektör boyutu
        self.dropout = config.dropout # eğitim sırasında uygulanacak dropout oranı
        # flash attention GPU'yu çok hızlandırır ancak yalnızca PyTorch >= 2.0 sürümlerinde desteklenir
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') # Flash Attention desteğinin mevcut olup olmadığını tutar
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # dikkatin yalnızca girdi dizisinin sol tarafına uygulanmasını sağlayan nedensel (causal) maske
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size() # B: yığın boyutu (batch size), T: dizi uzunluğu, C: gömme boyutu (n_embd)

        # toplu işteki tüm başlıklar için query, key, values hesapla ve başlığı yığın (batch) boyutuna taşı
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2) # q: sorgu (query), k: anahtar (key), v: değer (value) tensörleri
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # nedensel öz-dikkat (causal self-attention); Öz-dikkat: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # Flash Attention CUDA çekirdeklerini kullanarak verimli dikkat hesaplaması
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True) # y: dikkat mekanizmasının çıktı tensörü
        else:
            # dikkatin manuel uygulanması
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1))) # att: ölçeklenmiş ham dikkat skorları matrisi
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # tüm başlık çıktılarını yan yana yeniden birleştir

        # çıktı projeksiyonu
        y = self.resid_dropout(self.c_proj(y))
        return y

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias) # gizli katmanı 4 kat genişleten doğrusal katman
        self.gelu    = nn.GELU() # doğrusal olmayan GELU aktivasyon fonksiyonu
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias) # genişletilmiş boyutu tekrar n_embd'ye düşüren projeksiyon katmanı
        self.dropout = nn.Dropout(config.dropout) # MLP çıktısına uygulanan dropout katmanı

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias) # dikkat katmanı öncesi LayerNorm
        self.attn = CausalSelfAttention(config) # nedensel öz-dikkat (causal self-attention) alt modülü
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias) # MLP katmanı öncesi LayerNorm
        self.mlp = MLP(config) # ileri beslemeli yapay sinir ağı (MLP) alt modülü

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

@dataclass
class GPTConfig:
    block_size: int = 1024 # modelin tek seferde işleyebileceği maksimum bağlam (token) uzunluğu
    vocab_size: int = 50304 # sözlükteki toplam token sayısı; GPT-2 vocab_size değeri 50257'dir, verimlilik için en yakın 64'ün katına tamamlandı
    n_layer: int = 12 # Transformer blok (katman) sayısı
    n_head: int = 12 # her dikkat katmanındaki başlık (attention head) sayısı
    n_embd: int = 768 # her token için gömme (embedding) vektör boyutu
    dropout: float = 0.0 # eğitim sırasında kullanılacak dropout oranı
    bias: bool = True # True: GPT-2 gibi Linear ve LayerNorm katmanlarında bias kullan. False: biraz daha iyi ve hızlı

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config # model mimari ayarlarını tutan GPTConfig nesnesi

        self.transformer = nn.ModuleDict(dict( # GPT gövdesini oluşturan alt modüller sözlüğü
            wte = nn.Embedding(config.vocab_size, config.n_embd), # token gömme (word token embedding) tablosu
            wpe = nn.Embedding(config.block_size, config.n_embd), # konum gömme (word position embedding) tablosu
            drop = nn.Dropout(config.dropout), # gömme toplamına uygulanan dropout katmanı
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]), # ardışık Transformer blokları listesi
            ln_f = LayerNorm(config.n_embd, bias=config.bias), # son çıktı öncesi uygulanan LayerNorm katmanı
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False) # gizli temsilleri sözlük boyutunda logitlere dönüştüren çıkış katmanı
        # torch.compile() kullanırken ağırlık paylaşımı (weight tying) ile bazı uyarılar üretilebilir:
        # "UserWarning: functional_call was passed multiple values for tied weights.
        # This behavior is deprecated and will be an error in future versions"
        # bunun tam olarak ne olduğundan %100 emin değilim, şimdilik zararsız görünüyor. YAPILACAK: araştır
        self.transformer.wte.weight = self.lm_head.weight # https://paperswithcode.com/method/weight-tying

        # tüm ağırlıkları başlat
        self.apply(self._init_weights)
        # GPT-2 makalesine göre artık (residual) projeksiyonlara özel ölçekli başlatma uygula
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        # parametre sayısını raporla
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self, non_embedding=True):
        """
        Modeldeki parametre sayısını döndürür.
        Gömme olmayan (non-embedding) sayım için (varsayılan), konum gömmeleri (position embeddings) çıkarılır.
        Token gömmeleri de çıkarılırdı, ancak parametre paylaşımı nedeniyle bu parametreler
        aslında son katmanda ağırlık olarak kullanıldığı için onları dahil ediyoruz.
        """
        n_params = sum(p.numel() for p in self.parameters()) # modeldeki toplam parametre sayısı
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device # girdi tensörünün bulunduğu cihaz ('cpu' veya 'cuda')
        b, t = idx.size() # b: yığın boyutu (batch size), t: girdi dizi uzunluğu
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device) # 0'dan t-1'e kadar konum indeksleri; şekil (t)

        # GPT modelinin kendisini ileri besle (forward)
        tok_emb = self.transformer.wte(idx) # (b, t, n_embd) şekilli token gömmeleri
        pos_emb = self.transformer.wpe(pos) # (t, n_embd) şekilli konum gömmeleri
        x = self.transformer.drop(tok_emb + pos_emb) # token ve konum gömmelerinin toplamından oluşan gizli durum tensörü
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            # istenen hedefler verilmişse kaybı (loss) da hesapla
            logits = self.lm_head(x) # her konum için sözlük boyutundaki ham tahmin skorları
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1) # hedeflerle karşılaştırılan çapraz entropi kaybı
        else:
            # çıkarım (inference) zamanı mini optimizasyon: lm_head'i yalnızca en son konum için çalıştır
            logits = self.lm_head(x[:, [-1], :]) # not: zaman boyutunu korumak için [-1] listesi kullanılıyor
            loss = None

        return logits, loss

    def crop_block_size(self, block_size):
        # gerekirse blok boyutunu küçültmek için model cerrahisi (model surgery)
        # örn. GPT2 ön-eğitimli model kontrol noktasını (blok boyutu 1024) yükleyebiliriz
        # ancak daha küçük, daha basit bir model için daha küçük bir blok boyutu kullanmak isteyebiliriz
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
        for block in self.transformer.h:
            if hasattr(block.attn, 'bias'):
                block.attn.bias = block.attn.bias[:,:,:block_size,:block_size]

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        override_args = override_args or {} # varsayılan olarak boş sözlük
        # yalnızca dropout geçersiz kılınabilir, aşağıdaki notlara bakın
        assert all(k == 'dropout' for k in override_args)
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head ve n_embd değerleri model_type'a göre belirlenir
        config_args = { # seçilen GPT-2 varyantına göre katman, başlık ve gömme boyutları sözlüğü
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M parametre
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M parametre
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M parametre
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M parametre
        }[model_type]
        print("forcing vocab_size=50257, block_size=1024, bias=True")
        config_args['vocab_size'] = 50257 # GPT model kontrol noktaları için her zaman 50257
        config_args['block_size'] = 1024 # GPT model kontrol noktaları için her zaman 1024
        config_args['bias'] = True # GPT model kontrol noktaları için her zaman True
        # istenirse dropout oranını geçersiz kılabiliriz
        if 'dropout' in override_args:
            print(f"overriding dropout rate to {override_args['dropout']}")
            config_args['dropout'] = override_args['dropout']
        # sıfırdan başlatılmış bir minGPT modeli oluştur
        config = GPTConfig(**config_args) # model yapılandırma nesnesi
        model = GPT(config) # ön-eğitimli ağırlıkların kopyalanacağı hedef GPT modeli
        sd = model.state_dict() # hedef modelin durum sözlüğü (state_dict)
        sd_keys = sd.keys() # hedef modeldeki parametre anahtarları
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # bu maskeyi / tamponu (buffer) at, bu bir parametre değil

        # bir huggingface/transformers modeli başlat
        model_hf = GPT2LMHeadModel.from_pretrained(model_type) # Hugging Face'ten indirilen kaynak GPT-2 modeli
        sd_hf = model_hf.state_dict() # kaynak Hugging Face modelinin durum sözlüğü

        # tüm parametrelerin hizalandığından ve adlar ile şekillerin eşleştiğinden emin olarak kopyala
        sd_keys_hf = sd_hf.keys() # kaynak modeldeki parametre anahtarları
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # bunları yok say, sadece bir tampon
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # aynı şekilde, sadece maske (tampon)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight'] # Conv1D -> Linear dönüşümü için transpozu alınacak katman adları
        # temelde openai kontrol noktaları bir "Conv1D" modülü kullanır, ancak biz yalnızca standart bir Linear kullanmak istiyoruz
        # bu da ağırlıkları içe aktarırken transpozunu almamız gerektiği anlamına gelir
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # transpozunu almamız gereken Conv1D ağırlıkları için özel işlem
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # diğer parametreleri doğrudan kopyala
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # tüm aday parametrelerle başla
        param_dict = {pn: p for pn, p in self.named_parameters()} # modeldeki tüm adlandırılmış parametrelerin sözlüğü
        # gradyan gerektirmeyenleri filtrele
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # optimizasyon grupları oluştur. 2B (2D) olan tüm parametrelere ağırlık azaltımı (weight decay) uygulanır, diğerlerine uygulanmaz.
        # yani matris çarpımlarındaki tüm ağırlık tensörleri + gömmeler azaltılır, tüm bias'lar ve layernorm'lar azaltılmaz.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2] # ağırlık azaltımı (weight decay) uygulanacak >= 2 boyutlu parametreler
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2] # ağırlık azaltımı uygulanmayacak < 2 boyutlu parametreler (bias, LayerNorm)
        optim_groups = [ # optimize ediciye verilecek parametre grupları listesi
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params) # ağırlık azaltımı uygulanacak toplam parametre sayısı
        num_nodecay_params = sum(p.numel() for p in nodecay_params) # ağırlık azaltımı uygulanmayacak toplam parametre sayısı
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # AdamW optimize edicisini oluştur ve mevcutsa birleştirilmiş (fused) sürümü kullan
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters # PyTorch AdamW'nin fused çekirdeğini destekleyip desteklemediği
        use_fused = fused_available and device_type == 'cuda' # CUDA üzerinde fused AdamW kullanılıp kullanılmayacağı
        extra_args = dict(fused=True) if use_fused else dict() # AdamW'ye eklenecek isteğe bağlı fused argümanı
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args) # yapılandırılmış AdamW optimize edici nesnesi
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """ model flops kullanımını (MFU) A100 bfloat16 tepe FLOPS birimi cinsinden tahmin et """
        # önce iterasyon başına yaptığımız flops sayısını tahmin et.
        # referans olarak PaLM makalesi Ek B'ye bakın: https://arxiv.org/abs/2204.02311
        N = self.get_num_params() # gömme dışı toplam parametre sayısı
        cfg = self.config # model yapılandırması kısayolu
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size # L: katman, H: başlık, Q: başlık boyutu, T: bağlam uzunluğu
        flops_per_token = 6*N + 12*L*H*Q*T # token başına ileri+geri geçiş için tahmini FLOP sayısı
        flops_per_fwdbwd = flops_per_token * T # tek bir ileri+geri geçişteki toplam FLOP sayısı
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter # bir iterasyondaki toplam FLOP sayısı
        # flops verimliliğimizi A100 bfloat16 tepe flops oranına göre ifade et
        flops_achieved = flops_per_iter * (1.0/dt) # saniye başına ulaşılan FLOP hızı
        flops_promised = 312e12 # A100 GPU bfloat16 tepe flops değeri 312 TFLOPS'tur
        mfu = flops_achieved / flops_promised # donanımın teorik tepe performansına göre kullanım oranı
        return mfu

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Koşullandırma indeks dizisi idx'i ((b,t) şekilli LongTensor) alın ve diziyi
        max_new_tokens kez tamamlayın; tahminleri her seferinde modele geri besleyin.
        Bunun için büyük olasılıkla model.eval() çalışma modunda olduğunuzdan emin olmak isteyeceksiniz.
        """
        for _ in range(max_new_tokens):
            # dizi bağlamı çok uzuyorsa block_size sınırında kırpmalıyız
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:] # modele verilecek kırpılmış bağlam penceresi
            # dizideki indeks için logitleri almak üzere modeli ileri besle
            logits, _ = self(idx_cond)
            # son adımdaki logitleri al ve istenen sıcaklık (temperature) ile ölçekle
            logits = logits[:, -1, :] / temperature
            # isteğe bağlı olarak logitleri yalnızca en iyi k seçeneğe kırp
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1))) # en yüksek k logit değeri
                logits[logits < v[:, [-1]]] = -float('Inf')
            # logitleri (normalize edilmiş) olasılıklara dönüştürmek için softmax uygula
            probs = F.softmax(logits, dim=-1) # sonraki token için normalize edilmiş olasılık dağılımı
            # dağılımdan örnekleme yap
            idx_next = torch.multinomial(probs, num_samples=1) # olasılık dağılımından örneklenen yeni token ID'si
            # örneklenen indeksi çalışan diziye ekle ve devam et
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
