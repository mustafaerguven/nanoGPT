"""
Basit Yapılandırıcı (Poor Man's Configurator). Muhtemelen kötü bir fikir. Örnek kullanım:
$ python train.py config/override_file.py --batch_size=32
bu komut önce config/override_file.py dosyasını çalıştırır, ardından batch_size değerini 32 ile geçersiz kılar

Bu dosyadaki kod örneğin train.py içinden şu şekilde çalıştırılır:
>>> exec(open('configurator.py').read())

Yani bu bir Python modülü değildir, yalnızca bu kodu train.py dosyasından uzaklaştırmak içindir.
Bu betikteki kod daha sonra globals() sözlüğünü geçersiz kılar.

İnsanların bunu sevmeyeceğini biliyorum, ancak yapılandırma karmaşıklığından ve
her değişkenin başına config. eklemekten gerçekten hoşlanmıyorum. Biri daha iyi
ve basit bir Python çözümü bulursa dinlemeye hazırım.
"""

import sys
from ast import literal_eval

for arg in sys.argv[1:]:
    if '=' not in arg:
        # bunun bir yapılandırma dosyasının adı olduğunu varsay
        assert not arg.startswith('--')
        config_file = arg # komut satırından gelen yapılandırma dosyasının yolu
        print(f"Overriding config with {config_file}:")
        with open(config_file) as f:
            print(f.read())
        exec(open(config_file).read())
    else:
        # bunun bir --anahtar=değer argümanı olduğunu varsay
        assert arg.startswith('--')
        key, val = arg.split('=') # key: yapılandırma değişken adı, val: atanacak ham metin değeri
        key = key[2:]
        if key in globals():
            try:
                # değerlendirmeyi (eval) dene (örn. bool, sayı vb. ise)
                attempt = literal_eval(val) # val değerinin Python türüne (int, float, bool vb.) dönüştürülmüş hali
            except (SyntaxError, ValueError):
                # hata verirse, doğrudan string olarak kullan
                attempt = val
            # türlerin uyuştuğundan emin ol
            assert type(attempt) == type(globals()[key])
            # şansımızı deneyelim
            print(f"Overriding: {key} = {attempt}")
            globals()[key] = attempt
        else:
            raise ValueError(f"Unknown config key: {key}")
