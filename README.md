# Plaka — YOLO + OCR HTTP API

Görseldeki araç plakalarını bulan, Türk plaka metnini okuyan ve her tespit için
**10 piksel padding içeren PNG kırpımı** döndüren bir servis. Dosya HTTP üzerinden
yüklenir; sonuç JSON olarak alınır. Modeller CPU üzerinde çalışır.

## Mimari ve kullanılan modeller

| Bileşen | Teknoloji / model | Görevi |
| --- | --- | --- |
| Plaka tespiti | **YOLO11n**, plakaya uyarlanmış ONNX ağırlıkları | Çoklu plaka kutuları bulmak |
| Metin okuma | **RapidOCR / PP-OCRv4 recognition**, hazır ONNX modeli | Her kırpımı satır olarak okumak |
| Çıkarım | ONNX Runtime, CPUExecutionProvider | GPU olmadan model çalıştırmak |
| Görsel işleme | OpenCV + NumPy | Letterbox, kırpma, PNG üretme |
| HTTP | FastAPI + Uvicorn | Dosya yükleme, JSON yanıt, API belgesi |
| Analiz | Matplotlib | PNG, PDF, SVG bilimsel grafikler |

**CNN kullanılıyor mu?** YOLO11n evrişimli katmanlar kullanan bir nesne tespit
modelidir. Bu projede sıfırdan CNN veya YOLO eğitimi yapılmadı; hazır ONNX
ağırlıkları entegre edildi. Çalışma sırasında PyTorch/Ultralytics paketi gerekmez.

`src/plaka/models.py` içindeki eski deneysel model ise CNN değil, toplam
**94.784 parametreli iki MLP** ağıdır. Eğitim/video/kamera CLI akışına aittir;
varsayılan HTTP API bu modeli kullanmaz. CNN + BiLSTM + CTC okuyucu henüz uygulanmadı.

```mermaid
flowchart LR
    A[POST /read · görsel] --> B[OpenCV + letterbox]
    B --> C[YOLO11n ONNX · CPU]
    C --> D[Skor filtresi + NMS]
    D --> E[Orijinal görselde plaka kutuları]
    E --> F[Kırpım → PP-OCRv4 okuyucu]
    F --> G[Türk plaka biçimi kontrolü]
    E --> H[10 px padding → PNG]
    G --> I[JSON yanıt]
    H --> I
```

YOLO girdisi 640×640 letterbox görüntüdür. Okuma aşamasında RapidOCR'ın metin
tespiti/yön sınıflandırması kapalıdır (`use_det=False, use_cls=False`); plaka
kırpımı doğrudan okuyucuya verilir. Okunamayan adaylar da kırpımlarıyla döner.

## Docker ile çalıştırma

Docker Engine/Desktop ve Compose çalışır durumda olmalıdır.
`models/plate-detector.onnx` dosyası eksikse yerel kurulumdaki indirme komutunu
çalıştırın. Yaklaşık **10,5 MB** model, sabit sürüm ve SHA256 ile doğrulanır.
Servis çalışma sırasında indirme yapmaz.

```bash
# İlk kurulum veya kod güncellemesi
docker compose up --build -d

# Normal açılış: mevcut imajı kullan
docker compose up -d --no-build

curl --fail http://localhost:8001/health
curl --fail http://localhost:8001/read -F 'file=@araba.jpg'
```

**API belgesi:** http://localhost:8001/docs — `POST /read` → **Try it out** →
dosya seç → **Execute** ile tarayıcıdan da görsel gönderilebilir.

```bash
docker compose logs -f
docker compose down

# Port doluysa dış portu değiştir; build gerekmez
PLAKA_PORT=8002 docker compose up -d --no-build
```

Compose yalnızca `127.0.0.1` üzerinde dış port açar; konteynerin iç portu 8000'dir.
Dockerfile bağımlılıkları kaynak koddan önce ayrı katmanda kurar. Ayrı pip indirme
önbelleği tutulmaz; kurulum katmanı Docker tarafından önbelleğe alınır.
Kod değişince yalnız küçük uygulama paketi yeniden
kurulur. Bağımlılık/önceki katman değişiklikleri veya önbelleğin temizlenmesi
yeniden kurulum gerektirebilir.

### Docker disk alanı hatası

`No space left on device`, Docker'ın kurulum için alan bulamadığını gösterir.
Mac'teki boş disk ile Docker sanal diskinin sınırı farklıdır. Önce kullanımı
inceleyin ve kullanılmayan build önbelleğini temizleyin:

```bash
docker system df
docker builder prune
docker compose up --build -d
```

`docker builder prune` kullanılmayan build önbelleğini siler ve onay ister;
sonraki build bazı bağımlılıkları yeniden indirebilir. Volume/veritabanı silme
komutları bu işlem için gerekli değildir. Alan hâlâ yetmiyorsa Docker Desktop
**Settings → Resources → Advanced → Disk usage limit** ayarını, host diskteki
boş alanı da dikkate alarak kontrol edin. Docker disk dosyasını elle silmeyin.

## Yerel kurulum

Python 3.10+ gerekir; Docker imajı Python 3.11 kullanır.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test,analysis]'
.venv/bin/python scripts/download_detector.py
.venv/bin/uvicorn plaka.api:app --host 127.0.0.1 --port 8000
```

Yerel adres `http://localhost:8000`, Docker adresi `http://localhost:8001`'dir.
Farklı ONNX dosyası yolu `PLAKA_DETECTOR_MODEL` ile ayarlanabilir; detector
tek sınıflı YOLO `[1,5,anchors]` çıktısını bekler.

## API

### `POST /read`

`multipart/form-data` içinde tek **`file`** alanı bekler. Dosya sınırı **10 MiB**.
Örnek yanıtın skorları yuvarlanmış, Base64 içeriği kısaltılmıştır:

```json
{
  "plate": "35 WEB 001",
  "count": 1,
  "recognized_count": 1,
  "backend": "yolo",
  "plates": [{
    "plate": "35 WEB 001",
    "status": "recognized",
    "bbox": [199, 115, 333, 150],
    "crop_bbox": [189, 105, 343, 160],
    "detection_confidence": 0.781,
    "recognition_confidence": 0.910,
    "confidence": 0.910,
    "raw_text": "35WEB 001",
    "image": "data:image/png;base64,..."
  }]
}
```

| Alan | Anlamı |
| --- | --- |
| `count` | Tespit edilen aday sayısı; okunamayanlar dahil |
| `recognized_count` | Geçerli Türk plaka biçiminde okunabilenlerin sayısı |
| `plate` | İlk okunabilen plaka; yoksa `null` |
| `bbox` | Detector'ın orijinal görselde tahmin ettiği plaka kutusu |
| `crop_bbox` | Her yönde 10 piksel genişletilmiş kutu |
| `image` | HTML `<img src="...">` içinde kullanılabilen PNG data URL |

Koordinatlar `[sol, üst, sağ, alt]` biçimindedir; sağ/alt sınır dahil değildir.
Padding orijinal piksel ölçeğindedir ve görsel kenarında kesilir. Kırpım tahmin
kutusuna dayanır; fiziksel sınırın kusursuz bulunduğu garanti edilmez.
Okunamayan aday `plate:null`, `status:"unreadable"` ile döner.
`confidence`, `recognition_confidence` alanının uyumluluk adıdır; skorlar
kalibre edilmiş doğruluk olasılıkları değildir. Yüklemeler kalıcı saklanmaz.

Tespit yoksa HTTP 200 ile:

```json
{"plate":null,"count":0,"recognized_count":0,"backend":"yolo","plates":[]}
```

| HTTP | Durum |
| --- | --- |
| 400 | Boş veya çözülemeyen görsel |
| 413 | 10 MiB veya 50 megapiksel sınırını aşan görsel |
| 422 | Eksik dosya veya geçersiz parametre |
| 503 | Model dosyası bulunamadı veya sunucu 30 sn içinde boşalmadı (`Retry-After: 5`) |

`GET /health` → `{"status":"ok"}`. Detector modeli yüklenemiyorsa HTTP 503 döner;
Docker sağlık kontrolü bu yüzden eksik modeli yakalar. OCR doğruluğunu doğrulamaz.

`POST /read?backend=legacy`, önceki OCR-kutu birleştirme akışını karşılaştırma
için korur; eski yanıt sözleşmesini kullanır ve yalnız okunabilenleri sayar.

### Hafif yanıt ve doğrudan dosya indirme

`output` parametresiyle üç yanıt biçimi seçilebilir:

| Seçenek | İçerik | Önerilen kullanım |
| --- | --- | --- |
| `output=metadata` | Metin, sayaçlar, koordinatlar, skorlar; görsel yok | Yalnız plaka bilgisi gereken entegrasyon |
| `output=zip` | `sonuc.json` + her tespit için `plaka_001.png` vb. | Tüm kırpımları dosya olarak indirme |
| `output=json` | JSON içinde Base64 PNG; mevcut varsayılan | Görseli doğrudan JSON'dan kullanan istemci |

Metadata modunda PNG kodlaması ve Base64 dönüşümü atlanır. ZIP modu, zaten
sıkıştırılmış PNG dosyalarını yeniden sıkıştırmadan bir arşive koyar.
Arşiv **RAM'de hazırlanıp aynı HTTP yanıtında gönderilir**; sunucu diskinde sonuç
dosyası, indirme bağlantısı veya kalıcı görsel deposu oluşturulmaz. RAM kullanımı
istek ve yanıt boyutuna bağlıdır; sıfır bellek maliyeti anlamına gelmez.
Multipart yüklemelerin framework tarafından geçici dosyaya alınabilmesi bundan ayrıdır.

```bash
# Yalnız metin ve koordinatlar
curl --fail -sS 'http://localhost:8001/read?output=metadata' -F 'file=@araba.jpg'

# Tüm sonuçları dosya olarak indir
curl --fail -sS 'http://localhost:8001/read?output=zip' \
  -F 'file=@araba.jpg' -o plakalar.zip
unzip -o plakalar.zip -d plaka_sonuclari
```

ZIP içindeki `sonuc.json`, her tespitin PNG adını `image_file` alanında belirtir.
Okunamayan tespitlerin PNG'leri de korunur. Hiç plaka yoksa ZIP yalnız boş sonuç
listesini taşıyan `sonuc.json` içerir. ZIP yanıtı `application/zip`,
`Content-Disposition: attachment` ve `Cache-Control: no-store` başlıklarıyla döner.
Hatalar diğer modlardaki gibi JSON olarak döner; `curl --fail` hatalı yanıtı yakalar.
Mevcut parametresiz istekler Base64 JSON döndürmeye devam eder.

Docker üzerinde aynı `araba.jpg` ile, biçim başına 30 ısınmış sıralı HTTP isteği
ölçüldü. Biçim sırası her turda sabit tohumla karıştırıldı; 3'er ısınma isteği ve
istemci tarafı doğrulama/JSON çözümleme süresi hariç tutuldu:

| Yanıt biçimi | Yanıt boyutu | Ortalama süre | p95 |
| --- | ---: | ---: | ---: |
| Base64 JSON | 21.791 bayt | 103,5 ms | 129,3 ms |
| Metadata | 322 bayt | 102,9 ms | 170,8 ms |
| ZIP + PNG | 16.678 bayt | 104,0 ms | 143,6 ms |

ZIP yanıtı bu örnekte yaklaşık **%23 daha küçük**; metadata yaklaşık **%98,5 daha
küçük**. Ortalama süreler birbirine yakındır; küçük kırpımlarda Base64'ü kaldırmak
tek başına belirgin hızlanma sağlamadı. İnternet aktarımı, büyük/çoklu kırpımlar
ve yük altında sonuç farklı olabilir. Bu küçük, tek-görsellik ölçümden genel
hız garantisi çıkarılmaz; plaka tespiti ve OCR her modda çalışır.

[Ham karşılaştırma](evaluation/output_formats.json) · Tekrar ölçüm:

```bash
.venv/bin/python scripts/benchmark_outputs.py --requests 30
```

### Base64 yanıtındaki kırpımları dosyaya kaydetme

```bash
curl --fail -sS http://localhost:8001/read -F 'file=@araba.jpg' -o sonuc.json
python3 - <<'PY'
import base64
import json
from pathlib import Path

result = json.loads(Path('sonuc.json').read_text())
for index, item in enumerate(result['plates'], 1):
    encoded = item['image'].split(',', 1)[1]
    Path(f'plaka_{index}.png').write_bytes(base64.b64decode(encoded))
    print(index, item['plate'], item['status'])
PY
```

## Phatsa motoru

Servis, [Phatsa motor sözleşmesini](https://phatsa.com/engine-guide.md) aynı süreçte uygular;
mevcut `/read`, web paneli, motor ve kuyruk değişmez. Motor kimliği ve model kartı
[src/plaka/engine.json](src/plaka/engine.json) dosyasındadır; sürüm her model değişikliğinde artırılır.

| Uç | Davranış |
| --- | --- |
| `GET /v1/info` | `name`, `tasks` (`plate.read`; JPEG/PNG/WEBP), `card` |
| `POST /v1/tasks/plate.read` | Gövde ham görsel (en çok 15 MB) → `{"plates":[{"text","confidence","box","image"}]}` |

`box` `[x, y, genişlik, yükseklik]`, `image` 10 px paddingli PNG data URL'dir. Yalnız okunabilen
Türk plakaları döner; okunamayan adaylar listelenmez. Hatalar `{"error":{"message":"…"}}` biçimindedir;
meşgulken 30 sn sonra `503` + `Retry-After: 5` döner (Phatsa 60 sn'de keser, 5 kez yeniden dener).

```bash
PHATSA_ENGINE_KEY='uzun-rastgele-anahtar' docker compose up --build -d
curl -sS http://localhost:8001/v1/info -H "Authorization: Bearer uzun-rastgele-anahtar"
curl -sS http://localhost:8001/v1/tasks/plate.read -H "Authorization: Bearer uzun-rastgele-anahtar" \
  -H 'Content-Type: image/jpeg' --data-binary @araba.jpg
```

`PHATSA_ENGINE_KEY` boşsa `/v1/*` herkese açıktır (Phatsa örneğiyle aynı); dışarı açmadan önce ayarlayın.
Panelde: **Ayarlar → Motorlar → Kendi motorumu ekle** → herkese açık adres + anahtar. Phatsa Cloud iç ağ
adreslerine bağlanmaz.

**Doğrulama ZIP'i:** Eğitimde kullanılmamış en az 10 fotoğrafı `deneme/` klasörüne koyun ve yanına
`labels.json` yazın (`{"foto1.jpg": ["34 ABC 123"], "bos.jpg": []}`). Komut etiketleri denetler, motoru
aynı fotoğraflarda yerelde puanlar ve `phatsa-test.zip` üretir:

```bash
.venv/bin/python scripts/phatsa_test_zip.py
```

Bu motorda eğitim yapılmadığı için `train_hashes.txt` yoktur. Model kartı yalnız gerçekten ölçülen
tespit ve sentetik kırpım metriklerini taşır; uçtan uca doğruluğu Phatsa kendi testiyle ölçer.

**Mağaza:** Phatsa'da motor yayınlama "hazırlanıyor" durumundadır. npm'deki `phatsa` CLI 0.4.0 yalnız
eklenti komutlarını içerir; `phatsa engine check/test/publish` ve `engine.json` paket şeması henüz
yayımlanmadı. Şema çıktığında `engine.json` ona göre tamamlanmalıdır. Detector ağırlıkları
**AGPL-3.0** lisanslıdır; herkese açık hizmet olarak sunmak bu lisansın koşullarına tabidir.

## Yanıt süresi / response time

**22 Kasım 2026**, macOS ARM64, Python 3.12, CPU, yerel Uvicorn üzerinde gerçek
localhost HTTP istekleriyle ölçüldü. Her durum için 3 ısınma isteğinden sonra
**30 sıralı istek** gönderildi.

| Girdi | Ortalama | p50 | p95 |
| --- | ---: | ---: | ---: |
| `araba.jpg`, tek plaka | **89,0 ms** | 80,7 ms | 141,4 ms |
| Aynı fotoğrafın iki kez birleştirilmiş hali, iki plaka | **116,9 ms** | 106,0 ms | 164,2 ms |

Model başlatmasını içeren ilk tek araç isteği **378,3 ms** sürdü; ısınmış istek
istatistiklerine dahil edilmedi. Sunucu sürecinin açılışı ölçüm dışında kaldı.
Süreler yükleme, çıkarım, PNG/Base64 yanıt aktarımı ve JSON çözümlemeyi içerir.
p95, ölçülen isteklerin %95'inin altında kaldığı süredir.

Bu, **Docker veya eşzamanlı yük/üretim throughput testi değildir**. Donanım,
sistem yükü, çözünürlük ve plaka sayısı süreyi etkiler. İşlem hattındaki kilit
nedeniyle OCR işleri sırayla işlenir; yoğunlukta bekleme artar.

[Ham ölçümler](evaluation/response_time.json) · Yeniden ölçmek için:

```bash
.venv/bin/python scripts/benchmark_api.py --requests 30
```

## Doğruluk ve akademik grafikler

### YOLO detector

`keremberke/license-plate-object-detection` veri setinin `full/test` bölümünden
`seed=7` ile seçilen **50 görsel / 52 plaka** üzerinde ölçüldü. Sabit skor eşiği
0,25; eşleştirme IoU eşiği 0,50; NMS IoU eşiği 0,45'tir.

| Ölçüm | Sonuç |
| --- | ---: |
| Doğru / yanlış / kaçırılan tespit | 48 / 3 / 4 |
| Precision / Recall | %94,12 / %92,31 |
| AP101@0,50 | %93,84 |
| Ortalama AP101@0,50:0,95 | %62,76 |

AP, tek sınıflı skor sıralı eşleştirme ve 101 noktalı interpolasyonla hesaplanır;
resmi COCO evaluator sonucu değildir. Bunlar **yalnız tespit metrikleridir**;
bu veride plaka metni etiketi yoktur. Eğitim verisiyle örtüşme dışlanamadığı
için bağımsız genelleme kanıtı sayılmaz.

[Rapor](evaluation/detector/report.json) ·
[Precision–recall ve IoU grafiği](evaluation/detector/detection_metrics.pdf)

### Satır okuyucu tanı deneyi

`ahmetyaylalioglu/license_plates_fake_real` içindeki dosya adı etiketli PNG
havuzundan `seed=42` ile seçilen aynı 100 kırpım kullanıldı. İncelenen örnekler
sentetik plaka çizimleridir.

| Akış | Tam plaka doğruluğu | Karakter hata oranı (CER) |
| --- | ---: | ---: |
| Önceki legacy OCR + kutu birleştirme | %3 | %95,43 |
| Hazır kırpım → yalnız satır okuyucu | %96 | %4 |

İkinci deney tespit, yön sınıflandırması ve kutu birleştirmeyi birlikte atlar;
tek bir bileşenin etkisini izole etmez. **%96, YOLO API'sinin uçtan uca doğruluğu
değildir.** Yeni gerçek fotoğraflarda bağımsız ölçüm gerekir. CER, ekleme/silme/
değiştirme sayısının referans karakter sayısına oranıdır; okunamayanlar dahil edilir.

[Doğruluk grafiği](evaluation/figures/03_accuracy_comparison.pdf) ·
[Karakter confusion matrix](evaluation/figures/01_confusion_baseline.pdf) ·
[Tüm grafikler](evaluation/academic_figures.zip)

Eski grafiklerde “Current API” etiketi YOLO öncesi legacy akışı ifade eder.
Matrisler Levenshtein hizalamasıyla karakter düzeyinde hesaplanır; `∅` eksik/ek
karakteri gösterir. Gerçek negatif örnek ve eğitim kaydı olmadan ikili confusion
matrix, ROC/AUC veya loss/epoch eğrisi üretilmedi.

## Test ve tekrar üretilebilirlik

```bash
.venv/bin/python -m pytest -q

# Detector: ilk çalıştırmada örnekleri indir
.venv/bin/python scripts/evaluate_detector.py --download --limit 50 --seed 7
.venv/bin/python scripts/evaluate_detector.py

# Legacy OCR ve hazır kırpım tanı deneyi
.venv/bin/python scripts/evaluate_hf.py --download --limit 100 --seed 42
.venv/bin/python scripts/plot_evaluation.py --ablation
```

Son doğrulamada **55 test geçti**. GitHub Actions her push'ta testleri ve `plaka selfcheck` komutunu çalıştırır. Kapsam: kutu dönüşümü/NMS, çoklu plaka,
okunamayan aday, padding, geçersiz yükleme ve metrik hesapları. `araba.jpg`
gerçek HTTP isteğinde **35 WEB 001** olarak okundu. Docker Compose ile imaj
derlendi ve konteyner `healthy` durumunda doğrulandı. Docker API'sine gönderilen
tek araç, iki araçlı birleşik görsel ve boş görsel sırasıyla 1, 2 ve 0 tespit/okuma
ile HTTP 200 döndürdü. Örnek yanıt `outputs/docker-response.json` dosyasındadır. Grafikler PNG/PDF/SVG,
ölçümler ve örneklem listeleri JSON olarak saklanır. Yeni testler ZIP içindeki
PNG'nin Base64 sürümüyle aynı olduğunu, metadata modunun PNG kodlamadığını ve
çoklu/okunamayan/boş sonuçların dosya yanıtında korunduğunu doğrular.

## Proje düzeni

```text
src/plaka/    API, detector, OCR, işlem hattı ve deneysel CLI modülleri
models/       ONNX detector; kaynak, sürüm ve SHA256 bilgisi
scripts/      Model indirme, doğruluk, yanıt süresi ve grafik araçları
tests/        Otomatik testler
examples/     CLI öz kontrol görselleri ve üreticisi
evaluation/   Ölçüm raporları, örneklemler, test verisi ve grafikler
outputs/      Güncel YOLO örnek yanıtı ve kırpımı
araba.jpg     Örnek araç fotoğrafı
```

Eski build/wheel çıktıları, paket metadatası, önbellekler ve eski örnek yanıtlar
temizlendi. Yeniden oluşan geçici dosyalar `.gitignore` ile dışlanır.
`.venv`, yeniden bağımlılık indirmemek için korunan yerel çalışma ortamıdır.
Model ağırlıkları, test girdileri ve değerlendirme kanıtları korunur.

## Sınırlar ve sonraki adım

- Yalnız Türk plaka biçimi doğrulanır; detector aday kaçırabilir veya yanlış aday üretebilir.
- Gece, bulanık, eğik ve uzak çekimlerde bağımsız saha doğruluğu ölçülmedi.
- Perspektif düzeltme, yeni CNN eğitimi ve video/kamera için yeni YOLO hattı uygulanmadı.
- `plaka read FOTO` API ile aynı YOLO hattını kullanır; diğer CLI komutları (train/image/video/camera) deneysel MLP modelidir.
- 10 MiB / 50 MP sınırı ve 30 sn kuyruk beklemesi vardır; eşzamanlı yük testi yapılmadı.

Sonraki hedef: araç/çekim bazında ayrılmış, bbox + doğru metin içeren gerçek bir
test kümesinde uçtan uca ölçüm. CNN + BiLSTM + CTC adayı ancak aynı bağımsız test
üzerinde mevcut okuyucuyla karşılaştırılarak değerlendirilmelidir.

## Model kaynağı ve lisans

Detector: [morsetechlab/yolov11-license-plate-detection](https://huggingface.co/morsetechlab/yolov11-license-plate-detection),
`license-plate-finetune-v1n.onnx`, sürüm `251a30d7daedca065f56e04b0af04052c907c68f`.
Model lisansı **AGPL-3.0**'dır. Kaynak kartı eğitim/test sızıntısı bildirdiğinden
yayımladığı oranlar burada doğruluk kanıtı olarak kullanılmaz.

```text
SHA256: 693133a1db97a3ba1e90068986f80afb72c3fcddb681e57181a89a9a3dc351d6
```

Ayrıntılar [models/source.json](models/source.json) dosyasındadır. Test verisinin
kullanımı, ilgili veri setinin koşullarına tabidir.

Kaynaklar: [RapidOCR](https://github.com/RapidAI/RapidOCR),
[YOLO ONNX export](https://docs.ultralytics.com/modes/export/),
[CRNN makalesi](https://arxiv.org/abs/1507.05717),
[Docker build cache](https://docs.docker.com/build/cache/optimize/).

## Phatsa'da yayın (Ops sunucusunda barındırma)

`engine.json` yayın tanımıdır; `phatsa-engine.json` ise kendi makinede işçiyle çalıştırma içindir.
Master motoru Ops → Sunucular'daki hazır sunuculardan boş belleği en çok olana kurar.

1. `git tag v0.1.0 && git push --tags`: `image` iş akışı linux/amd64 imajı `ghcr.io/<hesap>/plaka-tr` olarak gönderir.
   GitHub → Packages'ta paketi **Public** yapın (Phatsa imajı anahtarsız indirir).
2. İş akışı özetindeki digest'i `engine.json` → `image` alanına yazın (`…/plaka-tr@sha256:…`).
3. Test verisi: `deneme/` klasörüne eğitimde kullanılmamış en az 10 gerçek fotoğraf + `labels.json`, sonra
   `python scripts/phatsa_test_zip.py` → `phatsa-test.zip`.
4. Yayın:

```bash
npx -y phatsa@latest ops login          # Phatsa'nın kendi motoru: Ops oturumu (yönetici)
npx -y phatsa@latest engine check engine.json --publish
npx -y phatsa@latest engine test engine.json phatsa-test.zip --image plaka-tr:dev   # yerelde Phatsa gibi çalıştırır
npx -y phatsa@latest engine publish engine.json --zip plate.read=phatsa-test.zip --wait --ops
```

Ops'ta doğrulama raporunu inceleyip onaylayınca motor projelere açılır. Lisans AGPL olduğundan `source_url`
(bu depo) herkese açık olmalı. Her yayında `version` artmalı.
