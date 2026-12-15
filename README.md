
# nanoGPT

> **Çatallama (Fork) Hakkında:** Bu depo, [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) projesinin Türkçe öğrenim ve inceleme amacıyla **15 Aralık 2026** tarihinde çatallanmış (fork) bir sürümüdür. Kod tabanının daha kolay anlaşılabilmesi için dokümantasyon, kod içi açıklamalar ve değişken tanımları Türkçeye çevrilmiş ve açıklayıcı Türkçe yorumlarla zenginleştirilmiştir.

![nanoGPT](assets/nanogpt.jpg)


---

**Kasım 2025 Güncellemesi:** nanoGPT'nin [nanochat](https://github.com/karpathy/nanochat) adında yeni ve geliştirilmiş bir kuzeni var. Büyük ihtimalle aradığınız ve kullanmak istediğiniz şey nanochat'tir. nanoGPT (bu depo) artık çok eski ve kullanımdan kaldırılmıştır (deprecated), ancak gelecek nesiller için burada bırakıyorum.

---

Orta ölçekli GPT'leri eğitmek ve ince ayar (finetuning) yapmak için en basit, en hızlı depo. [minGPT](https://github.com/karpathy/minGPT)'nin eğitimden ziyade hıza ve pratikliğe odaklanan yeniden yazılmış halidir. Hâlâ aktif geliştirme aşamasında, ancak şu anda `train.py` dosyası tek bir 8XA100 40GB düğümünde yaklaşık 4 günlük eğitimle OpenWebText üzerinde GPT-2 (124M) modelini yeniden üretebilmektedir. Kodun kendisi sade ve okunabilirdir: `train.py` ~300 satırlık standart bir eğitim döngüsü ve `model.py` isteğe bağlı olarak OpenAI'dan GPT-2 ağırlıklarını yükleyebilen ~300 satırlık bir GPT model tanımıdır. Hepsi bu kadar.

![repro124m](assets/gpt2_124M_loss.png)

Kod çok basit olduğu için ihtiyaçlarınıza göre uyarlamak, sıfırdan yeni modeller eğitmek veya ön-eğitimli kontrol noktalarına ince ayar yapmak (örneğin şu anda başlangıç noktası olarak mevcut en büyük model OpenAI'ın GPT-2 1.3B modelidir) çok kolaydır.

## kurulum

```
pip install torch numpy transformers datasets tiktoken wandb tqdm
```

Bağımlılıklar:

- [pytorch](https://pytorch.org) <3
- [numpy](https://numpy.org/install/) <3
- `transformers` huggingface transformers için <3 (GPT-2 kontrol noktalarını yüklemek için)
- `datasets` huggingface datasets için <3 (OpenWebText'i indirip ön işlemek isterseniz)
- `tiktoken` OpenAI'ın hızlı BPE kodu için <3
- `wandb` isteğe bağlı günlükleme (logging) için <3
- `tqdm` ilerleme çubukları için <3

## hızlı başlangıç

Derin öğrenme uzmanı değilseniz ve sadece büyüyü hissedip işe koyulmak istiyorsanız, başlamanın en hızlı yolu Shakespeare'in eserleri üzerinde karakter düzeyinde bir GPT eğitmektir. İlk olarak, tek bir (1MB) dosya olarak indirip ham metinden büyük bir tam sayı akışına dönüştürüyoruz:

```sh
python data/shakespeare_char/prepare.py
```

Bu işlem o veri dizininde `train.bin` ve `val.bin` dosyalarını oluşturur. Şimdi GPT'nizi eğitme zamanı. Boyutu büyük ölçüde sisteminizin hesaplama kaynaklarına bağlıdır:

**Bir GPU'm var**. Harika, [config/train_shakespeare_char.py](config/train_shakespeare_char.py) yapılandırma dosyasında sağlanan ayarlarla hızlıca bir bebek GPT eğitebiliriz:

```sh
python train.py config/train_shakespeare_char.py
```

İçine göz atarsanız, 256 karaktere kadar bağlam boyutuna, 384 özellik kanalına sahip bir GPT eğittiğimizi ve her katmanda 6 başlık (head) bulunan 6 katmanlı bir Transformer olduğunu göreceksiniz. Tek bir A100 GPU üzerinde bu eğitim çalıştırması yaklaşık 3 dakika sürer ve en iyi doğrulama kaybı (validation loss) 1.4697 olur. Yapılandırmaya göre model kontrol noktaları `--out_dir` dizini olan `out-shakespeare-char` içine yazılmaktadır. Yani eğitim bittiğinde örnekleme betiğini bu dizine yönlendirerek en iyi modelden örnekler üretebiliriz:

```sh
python sample.py --out_dir=out-shakespeare-char
```

Bu birkaç örnek üretir, örneğin:

```
ANGELO:
And cowards it be strawn to my bed,
And thrust the gates of my threats,
Because he that ale away, and hang'd
An one with him.

DUKE VINCENTIO:
I thank your eyes against it.

DUKE VINCENTIO:
Then will answer him to save the malm:
And what have you tyrannous shall do this?

DUKE VINCENTIO:
If you have done evils of all disposition
To end his power, the day of thrust for a common men
That I leave, to fight with over-liking
Hasting in a roseman.
```

lol `¯\_(ツ)_/¯`. GPU'da 3 dakikalık eğitimden sonra karakter düzeyinde bir model için fena değil. Bunun yerine bu veri seti üzerinde ön-eğitimli bir GPT-2 modeline ince ayar yaparak çok daha iyi sonuçlar elde etmek mümkündür (aşağıdaki ince ayar bölümüne bakın).

**Sadece bir macbook'um var** (veya başka ucuz bir bilgisayarım). Endişelenmeyin, yine de bir GPT eğitebiliriz ancak ayarları biraz kısmamız gerekir. Kodunuzu daha verimli hale getirme ihtimali yüksek olduğu için kurulum sırasında en güncel PyTorch nightly sürümünü ([buradan seçin](https://pytorch.org/get-started/locally/)) almanızı öneririm. Ama o olmadan da basit bir eğitim çalıştırması şöyle görünebilir:

```sh
python train.py config/train_shakespeare_char.py --device=cpu --compile=False --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0
```

Burada GPU yerine CPU üzerinde çalıştığımız için hem `--device=cpu` ayarlamalı hem de `--compile=False` ile PyTorch 2.0 derlemesini kapatmalıyız. Sonra değerlendirme yaptığımızda biraz daha gürültülü ama daha hızlı bir tahmin alırız (`--eval_iters=20`, 200'den düşürüldü), bağlam boyutumuz 256 yerine yalnızca 64 karakter ve yığın (batch) boyutumuz 64 değil iterasyon başına yalnızca 12 örnektir. Ayrıca çok daha küçük bir Transformer (4 katman, 4 başlık, 128 gömme boyutu) kullanacağız ve iterasyon sayısını 2000'e düşüreceğiz (ve buna karşılık genellikle `--lr_decay_iters` ile öğrenme oranını max_iters civarına kadar azaltırız). Ağımız çok küçük olduğu için düzenlileştirmeyi de azaltıyoruz (`--dropout=0.0`). Bu yine yaklaşık ~3 dakikada çalışır, ancak bize yalnızca 1.88 kayıp ve dolayısıyla daha kötü örnekler verir, yine de eğlencelidir:

```sh
python sample.py --out_dir=out-shakespeare-char --device=cpu
```
Şunun gibi örnekler üretir:

```
GLEORKEN VINGHARD III:
Whell's the couse, the came light gacks,
And the for mought you in Aut fries the not high shee
bot thou the sought bechive in that to doth groan you,
No relving thee post mose the wear
```

Doğru karakter havasını yakalamak için CPU'da ~3 dakika için fena değil. Daha uzun beklemeye istekliyseniz, hiperparametreleri ayarlamaktan, ağın boyutunu, bağlam uzunluğunu (`--block_size`), eğitim süresini vb. artırmaktan çekinmeyin.

Son olarak, Apple Silicon MacBook'larda ve güncel bir PyTorch sürümünde `--device=mps` ("Metal Performance Shaders" kısaltması) eklediğinizden emin olun; PyTorch bu durumda eğitimi *önemli ölçüde* (2-3 kat) hızlandırabilen ve daha büyük ağlar kullanmanıza olanak tanıyan çip içi GPU'yu kullanır. Daha fazla bilgi için [Issue 28](https://github.com/karpathy/nanoGPT/issues/28)'e bakın.

## GPT-2'yi yeniden üretme

Daha ciddi bir derin öğrenme uzmanı GPT-2 sonuçlarını yeniden üretmekle daha çok ilgilenebilir. Hadi başlayalım - önce veri setini token'lara ayırıyoruz; bu örnekte OpenAI'ın (özel) WebText'inin açık bir yeniden üretimi olan [OpenWebText](https://openwebtext2.readthedocs.io/en/latest/) kullanılıyor:

```sh
python data/openwebtext/prepare.py
```

Bu komut [OpenWebText](https://huggingface.co/datasets/openwebtext) veri setini indirir ve token'lara ayırır. GPT2 BPE token kimliklerini tek bir dizide ham uint16 baytları olarak tutan `train.bin` ve `val.bin` dosyalarını oluşturacaktır. Artık eğitimi başlatmaya hazırız. GPT-2'yi (124M) yeniden üretmek için en azından bir 8X A100 40GB düğümüne ihtiyacınız olacak ve şunu çalıştıracaksınız:

```sh
torchrun --standalone --nproc_per_node=8 train.py config/train_gpt2.py
```

Bu, PyTorch Dağıtık Veri Paralelliği (DDP) kullanarak yaklaşık 4 gün boyunca çalışacak ve ~2.85 kayıp değerine kadar inecektir. Sadece OWT üzerinde değerlendirilen bir GPT-2 modeli yaklaşık 3.11 val kaybı alır, ancak üzerinde ince ayar yaparsanız ~2.85 bölgesine iner (belirgin bir alan/domain farkı nedeniyle) ve iki model neredeyse eşleşir.

Bir küme (cluster) ortamındaysanız ve birden fazla GPU düğümüne sahipseniz, GPU'ları örneğin 2 düğüm arasında şu şekilde tam gaz çalıştırabilirsiniz:

```sh
# Örnek IP 123.456.123.456 ile ilk (ana/master) düğümde çalıştırın:
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=123.456.123.456 --master_port=1234 train.py
# Çalışan (worker) düğümde çalıştırın:
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 --master_addr=123.456.123.456 --master_port=1234 train.py
```

Ara bağlantınızı (ör. iperf3) kıyaslamak iyi bir fikirdir. Özellikle Infiniband'ınız yoksa yukarıdaki başlatmaların başına `NCCL_IB_DISABLE=1` ekleyin. Çok düğümlü eğitiminiz çalışacaktır, ancak büyük olasılıkla _çok yavaş_ ilerleyecektir. Varsayılan olarak kontrol noktaları periyodik olarak `--out_dir` dizinine yazılır. Modelden sadece `python sample.py` ile örnek alabiliriz.

Son olarak, tek bir GPU üzerinde eğitmek için sadece `python train.py` betiğini çalıştırın. Tüm argümanlarına göz atın; betik çok okunabilir, kolayca uyarlanabilir ve şeffaf olmaya çalışır. İhtiyaçlarınıza bağlı olarak büyük olasılıkla bu değişkenlerin birçoğunu ayarlamak isteyeceksiniz.

## temel değerler (baselines)

OpenAI GPT-2 kontrol noktaları openwebtext için bazı temel değerler elde etmemizi sağlar. Sayıları şu şekilde alabiliriz:

```sh
$ python train.py config/eval_gpt2.py
$ python train.py config/eval_gpt2_medium.py
$ python train.py config/eval_gpt2_large.py
$ python train.py config/eval_gpt2_xl.py
```

ve train ile val üzerinde şu kayıpları gözlemleyebiliriz:

| model | parametreler | train loss | val loss |
| ------| ------ | ---------- | -------- |
| gpt2 | 124M         | 3.11  | 3.12     |
| gpt2-medium | 350M  | 2.85  | 2.84     |
| gpt2-large | 774M   | 2.66  | 2.67     |
| gpt2-xl | 1558M     | 2.56  | 2.54     |

Ancak GPT-2'nin (kapalı, hiç yayınlanmamış) WebText üzerinde eğitildiğini, OpenWebText'in ise bu veri setinin yalnızca iyi niyetli bir açık yeniden üretimi olduğunu unutmamalıyız. Bu, bir veri seti alan farkı (domain gap) olduğu anlamına gelir. Nitekim GPT-2 (124M) kontrol noktasını alıp doğrudan OWT üzerinde bir süre ince ayar yapmak kaybı ~2.85'e kadar düşürür. Bu durum, yeniden üretim açısından daha uygun bir temel değer haline gelir.

## ince ayar (finetuning)

İnce ayar yapmanın eğitimden bir farkı yoktur, yalnızca ön-eğitimli bir modelden başlattığımızdan ve daha küçük bir öğrenme oranıyla eğittiğimizden emin oluruz. Yeni bir metin üzerinde bir GPT'ye nasıl ince ayar yapılacağına dair bir örnek için `data/shakespeare` dizinine gidin ve tiny shakespeare veri setini indirip OpenAI'ın GPT-2 BPE token'laştırıcısını kullanarak `train.bin` ve `val.bin` dosyalarına dönüştürmek için `prepare.py` betiğini çalıştırın. OpenWebText'in aksine bu saniyeler içinde çalışacaktır. İnce ayar çok kısa sürebilir, örneğin tek bir GPU'da yalnızca birkaç dakika. Şöyle bir ince ayar örneği çalıştırın:

```sh
python train.py config/finetune_shakespeare.py
```

Bu komut `config/finetune_shakespeare.py` içindeki yapılandırma parametresi geçersiz kılmalarını yükleyecektir (gerçi onları pek ayarlamadım). Temel olarak `init_from` ile bir GPT2 kontrol noktasından başlıyoruz ve normal şekilde eğitiyoruz; tek farkı daha kısa olması ve küçük bir öğrenme oranıyla çalışmasıdır. Bellek yetersizliği (out of memory) yaşıyorsanız model boyutunu (`{'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}`) veya muhtemelen `block_size` (bağlam uzunluğu) değerini küçültmeyi deneyin. En iyi kontrol noktası (en düşük doğrulama kaybı) yapılandırma dosyasına göre varsayılan olarak `out_dir` dizininde, örn. `out-shakespeare` içinde olacaktır. Ardından `sample.py --out_dir=out-shakespeare` kodunu çalıştırabilirsiniz:

```
THEODORE:
Thou shalt sell me to the highest bidder: if I die,
I sell thee to the first; if I go mad,
I sell thee to the second; if I
lie, I sell thee to the third; if I slay,
I sell thee to the fourth: so buy or sell,
I tell thee again, thou shalt not sell my
possession.

JULIET:
And if thou steal, thou shalt not sell thyself.

THEODORE:
I do not steal; I sell the stolen goods.

THEODORE:
Thou know'st not what thou sell'st; thou, a woman,
Thou art ever a victim, a thing of no worth:
Thou hast no right, no right, but to be sold.
```

Vay canına GPT, biraz karanlık yerlere giriyor. Yapılandırmadaki hiperparametreleri pek ayarlamadım, denemekten çekinmeyin!

## örnekleme / çıkarım (sampling / inference)

OpenAI tarafından yayınlanan ön-eğitimli GPT-2 modellerinden veya kendi eğittiğiniz bir modelden örnek üretmek için `sample.py` betiğini kullanın. Örneğin, mevcut en büyük `gpt2-xl` modelinden örnek üretmenin bir yolu şudur:

```sh
python sample.py \
    --init_from=gpt2-xl \
    --start="What is the answer to life, the universe, and everything?" \
    --num_samples=5 --max_new_tokens=100
```

Eğittiğiniz bir modelden örnek üretmek istiyorsanız, kodu uygun şekilde yönlendirmek için `--out_dir` kullanın. Ayrıca modele bir dosyadaki metinle de istem (prompt) verebilirsiniz, örn. ```python sample.py --start=FILE:prompt.txt```.

## verimlilik notları

Basit model kıyaslama ve profilleme (profiling) için `bench.py` faydalı olabilir. `train.py` dosyasının eğitim döngüsünün ana kısmında olanlarla aynıdır, ancak diğer karmaşıklıkların çoğunu içermez.

Kodun varsayılan olarak [PyTorch 2.0](https://pytorch.org/get-started/pytorch-2.0/) kullandığını unutmayın. Bu yazının yazıldığı tarihte (29 Ara 2022) bu, nightly sürümde `torch.compile()` işlevini kullanılabilir hale getirmektedir. Tek bir satır kodun sağladığı iyileştirme dikkate değerdir; örneğin iterasyon süresini ~250ms / iter'den 135ms / iter'e düşürür. Harika iş PyTorch ekibi!

## yapılacaklar (todos)

- DDP yerine FSDP'yi araştır ve ekle
- Standart değerlendirmelerde zero-shot perplexity değerlerini ölç (örn. LAMBADA? HELM? vb.)
- İnce ayar betiğine ince ayar yap, hiperparametrelerin pek iyi olmadığını düşünüyorum
- Eğitim sırasında doğrusal yığın boyutu artışı için zamanlama
- Diğer gömmeleri (rotary, alibi) entegre et
- Kontrol noktalarında optimizasyon tamponlarını model parametrelerinden ayır
- Ağ sağlığıyla ilgili ek günlükleme (örn. gradyan kırpma olayları, büyüklükler)
- Daha iyi başlatma vb. hakkında birkaç araştırma daha

## sorun giderme

Varsayılan olarak bu deponun PyTorch 2.0 (yani `torch.compile`) kullandığını unutmayın. Bu oldukça yeni ve deneyseldir ve henüz tüm platformlarda (örn. Windows) mevcut değildir. İlgili hata mesajlarıyla karşılaşıyorsanız `--compile=False` bayrağını ekleyerek bunu devre dışı bırakmayı deneyin. Bu, kodu yavaşlatacaktır ancak en azından çalışmasını sağlayacaktır.

Bu depo, GPT ve dil modellemesi hakkında biraz bağlam edinmek için [Zero To Hero serimi](https://karpathy.ai/zero-to-hero.html) izlemeniz faydalı olabilir. Özellikle önceden dil modelleme bilginiz varsa [GPT videosu](https://www.youtube.com/watch?v=kCc8FmEb1nY) oldukça popülerdir.

Daha fazla soru/tartışma için Discord'daki **#nanoGPT** kanalına uğramaktan çekinmeyin:

[![](https://dcbadge.vercel.app/api/server/3zy8kqD9Cp?compact=true&style=flat)](https://discord.gg/3zy8kqD9Cp)

## teşekkürler

Tüm nanoGPT deneyleri, favori Bulut GPU sağlayıcım olan [Lambda labs](https://lambdalabs.com) üzerindeki GPU'larla güçlendirilmiştir. nanoGPT'ye sponsor olduğu için Lambda labs'e teşekkürler!
