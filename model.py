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
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # tüm başlıklar (head) için toplu (batch) olarak key, query, value projeksiyonları
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # çıktı projeksiyonu
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # düzenlileştirme (regularization)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # flash attention GPU'yu çok hızlandırır ancak yalnızca PyTorch >= 2.0 sürümlerinde desteklenir
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # dikkatin yalnızca girdi dizisinin sol tarafına uygulanmasını sağlayan nedensel (causal) maske
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size() # yığın boyutu (batch size), dizi uzunluğu, gömme boyutu (n_embd)

        # toplu işteki tüm başlıklar için query, key, values hesapla ve başlığı yığın (batch) boyutuna taşı
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # nedensel öz-dikkat (causal self-attention); Öz-dikkat: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # Flash Attention CUDA çekirdeklerini kullanarak verimli dikkat hesaplaması
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
        else:
            # dikkatin manuel uygulanması
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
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
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304 # GPT-2 vocab_size değeri 50257'dir, verimlilik için en yakın 64'ün katına tamamlandı
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True # True: GPT-2 gibi Linear ve LayerNorm katmanlarında bias kullan. False: biraz daha iyi ve hızlı

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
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
        n_params = sum(p.numel() for p in self.parameters())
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
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device) # şekil (t)

        # GPT modelinin kendisini ileri besle (forward)
        tok_emb = self.transformer.wte(idx) # (b, t, n_embd) şekilli token gömmeleri
        pos_emb = self.transformer.wpe(pos) # (t, n_embd) şekilli konum gömmeleri
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            # istenen hedefler verilmişse kaybı (loss) da hesapla
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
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
        config_args = {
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
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # bu maskeyi / tamponu (buffer) at, bu bir parametre değil

        # bir huggingface/transformers modeli başlat
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # tüm parametrelerin hizalandığından ve adlar ile şekillerin eşleştiğinden emin olarak kopyala
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # bunları yok say, sadece bir tampon
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # aynı şekilde, sadece maske (tampon)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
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
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # gradyan gerektirmeyenleri filtrele
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # optimizasyon grupları oluştur. 2B (2D) olan tüm parametrelere ağırlık azaltımı (weight decay) uygulanır, diğerlerine uygulanmaz.
        # yani matris çarpımlarındaki tüm ağırlık tensörleri + gömmeler azaltılır, tüm bias'lar ve layernorm'lar azaltılmaz.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # AdamW optimize edicisini oluştur ve mevcutsa birleştirilmiş (fused) sürümü kullan
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """ model flops kullanımını (MFU) A100 bfloat16 tepe FLOPS birimi cinsinden tahmin et """
        # önce iterasyon başına yaptığımız flops sayısını tahmin et.
        # referans olarak PaLM makalesi Ek B'ye bakın: https://arxiv.org/abs/2204.02311
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # flops verimliliğimizi A100 bfloat16 tepe flops oranına göre ifade et
        flops_achieved = flops_per_iter * (1.0/dt) # saniye başına
        flops_promised = 312e12 # A100 GPU bfloat16 tepe flops değeri 312 TFLOPS'tur
        mfu = flops_achieved / flops_promised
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
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            # dizideki indeks için logitleri almak üzere modeli ileri besle
            logits, _ = self(idx_cond)
            # son adımdaki logitleri al ve istenen sıcaklık (temperature) ile ölçekle
            logits = logits[:, -1, :] / temperature
            # isteğe bağlı olarak logitleri yalnızca en iyi k seçeneğe kırp
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # logitleri (normalize edilmiş) olasılıklara dönüştürmek için softmax uygula
            probs = F.softmax(logits, dim=-1)
            # dağılımdan örnekleme yap
            idx_next = torch.multinomial(probs, num_samples=1)
            # örneklenen indeksi çalışan diziye ekle ve devam et
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
