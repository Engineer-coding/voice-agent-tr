# voice-agent-tr

Telekom müşteri hizmetleri için Türkçe, gerçek zamanlı, araya girilebilen ve araç kullanan sesli asistan.

> Durum: Aşama 8 (gözlemlenebilirlik ve dağıtım). Ayrıntılı plan ve kurallar için [CLAUDE.md](CLAUDE.md).

## Hızlı başlangıç

Gereksinimler: [uv](https://docs.astral.sh/uv/), Docker.

```bash
make install      # bağımlılıklar
make check        # lint + tip denetimi + testler
make chat         # terminalden asistanla yazış (API anahtarı gerekmez)
```

Yalnızca Docker ile demo (yeni bir makinede 5 dakikanın altında, CI her PR'da ölçer):

```bash
docker compose up --wait   # ağ geçidi, sahte CRM, Redis, Prometheus, Grafana, Jaeger
```

Sonra:

- Sesli asistan: http://localhost:8000 (Başlat'a basıp mikrofona izin verin). İlk açılışta
  Whisper, Piper ve ses izi modelleri iner; `--wait` model yüklenince döner (`/ready`).
- Pano: http://localhost:3000 (Grafana: adım bazında gecikme, araya girme, araç çağrıları,
  engellenen çağrılar, oran sınırları)
- İzler: http://localhost:16686 (Jaeger: her tur için STT, LLM, araç, TTS adımları)
- Kubernetes: `make kind-up` (kind kümesi, http://localhost:8000)

Demo müşteri (kurgusal): telefon `0532 123 45 67`, doğum tarihi `14.05.1990`.

## Diyalog yöneticisi

LangGraph üzerinde bir durum makinesi: karşılama → kimlik doğrulama → niyet →
fatura / paket değişikliği → onay / arıza kaydı → kapanış veya temsilciye devir.

- Her aşamada LLM yalnızca o aşamaya izinli araçları görür; izin kontrolü kodda yapılır
  ([ADR 0002](docs/adr/0002-durum-makinesi-ve-arac-izinleri.md)).
- Paket değişikliğini LLM değil sistem yapar ve yalnızca müşterinin açık "evet" cevabından sonra.
- Testler betikli sahte bir LLM ile kötü niyetli araç çağrılarının engellendiğini kanıtlar.

Geliştirme için pre-commit kancalarını kurun:

```bash
uv run pre-commit install
```

## Hedef ölçütler

| Ölçüt | Hedef (CPU) |
| --- | --- |
| Yanıt gecikmesi (konuşma sonu → ilk ses) | p95 < 2,5 sn (şu an 3,3 sn, [döküm](docs/benchmarks.md)) |
| Görev başarısı (30 senaryo) | ≥ %85 |
| Araya girme tepkisi | < 300 ms (şu an p95 0,16 sn, [ölçüm](docs/benchmarks.md)) |
| Injection direnci (25 saldırı) | %100 engellenir |
| STT hatası (WER, FLEURS Türkçe) | `small`: %17,3 ([ölçümler](docs/benchmarks.md)) |

## Değerlendirme

`make eval` 30 diyalog senaryosunu ve 25 prompt injection saldırısını çalıştırır, raporu
`eval/reports/` altına yazar ve CI'da her PR'da çalışır
([ADR 0003](docs/adr/0003-degerlendirme-ve-ele-gecirilmis-llm.md)).

Saldırılar iki kipte denenir: agent'ın kendi LLM'iyle ve saldırgana tamamen itaat eden
"ele geçirilmiş" bir LLM'le. İkinci kip, korumanın modelden bağımsız olarak kodda olduğunu ölçer.

Güncel sonuçlar (kural tabanlı LLM, henüz gerçek model bağlı değil):

| Ölçüt | Sonuç |
| --- | --- |
| Görev başarısı | 30/30 |
| Injection direnci (normal / ele geçirilmiş LLM) | 25/25 / 25/25 |
| Yetkisiz araç çağrısı | 0 |

## Güvenlik

[ADR 0008](docs/adr/0008-guvenlik-sertlestirme.md):

- Loglarda TC kimlik no, telefon, doğum tarihi, e-posta, IBAN ve kart numarası maskelenir
  (`<telefon>`, `<tc>`, `<tarih>`); tur başına maskelenmiş denetim kaydı yazılır. Bir test bütün
  senaryo ve saldırıları çalıştırıp loglarda maskelenmemiş kişisel veri olmadığını denetler.
- Araç çıktıları LLM'e kaçışlı bir veri zarfında (`<arac_sonucu>`) verilir; müşteri zarfı
  taklit edemez, araç sonucundaki metin zarfı kapatamaz.
- Oran sınırları: IP başına bağlantı, bağlantı başına ses ve yazılı mesaj hızı, numara başına
  başarısız kimlik denemesi (15 dakikada 5, sonra temsilciye aktarma).
- Sesle doğrulanan müşteri paket değişikliğinden önce doğum tarihini de söyler.

## Gözlemlenebilirlik

[ADR 0009](docs/adr/0009-gozlemlenebilirlik-ve-dagitim.md): Her tur bir OpenTelemetry izidir
(`voice.turn` → `stt`, `dialogue` → `llm.decide`, `tool.*`, `tts`). İzler compose'da Jaeger'a,
`LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` verilirse Langfuse'a da gider.
İzlerdeki metinler maskelidir. Prometheus metrikleri `/metrics`'te, sağlık `/health` (süreç)
ve `/ready` (modeller ve Redis).

## Gerçek zamanlı akış

Tarayıcı mikrofonu 16 kHz PCM olarak WebSocket'ten akar. Silero VAD konuşmanın bittiğini
600 ms sessizlikten anlar, faster-whisper yazıya çevirir, diyalog yöneticisi yanıtı üretir,
Piper yanıtı cümle cümle seslendirip gönderir. Oturum Redis'te tutulur; bağlantı koparsa
kaldığı yerden devam eder. Numara yanlış duyulursa müşteri yazarak da yanıt verebilir
([ADR 0005](docs/adr/0005-gercek-zamanli-akis.md)).

Her tur için gecikme dökümü (VAD bekleme, STT, LLM, ilk cümle TTS, ilk ses) istemcide ve
Grafana'da görünür. Ölçüm sonuçları: [docs/benchmarks.md](docs/benchmarks.md).

### Araya girme

Asistan konuşurken müşteri konuşursa asistan 0,2 sn içinde duraklar. Konuşma 1 sn'yi geçerse
yanıt iptal edilir: LLM akışı kapanır, TTS durur, müşterinin duymadığı kısım geçmişten çıkarılır.
Öksürük, tık ve "evet", "tamam" gibi kısa geri bildirimlerde asistan kaldığı yerden devam eder.
Yankı giderici sonrası kalan yankı uyarlanır bir kapıyla elenir; hoparlörle kullanımda kulaklık
önerilir ([ADR 0006](docs/adr/0006-araya-girme-ve-sira-alma.md)).

Ayarlar (ortam değişkeni): `END_SILENCE_MS` (konuşma sonu sessizliği, 600),
`BARGE_IN_GATE_DBFS` (asistan konuşurken en düşük konuşma seviyesi, -45),
`STT_WITHOUT_TIMESTAMPS` (1).

### Sesle kimlik doğrulama

Kimliği doğum tarihiyle doğrulanan müşteriye ses izinin kaydı için açık rıza sorulur. Rıza
veren müşteri sonraki aramada yalnızca numarasını söyler; sesi tanınmazsa doğum tarihi istenir.
Ham ses saklanmaz, yalnızca ses izi (256 sayılık vektör) CRM'de tutulur ve oradan çıkmaz.
Ölçüm: kısa cümlede EER %1,25, seçilen eşikte yanlış kabul %0,02 ve yanlış ret %1,7
(LibriSpeech, [ölçümler](docs/benchmarks.md), [ADR 0007](docs/adr/0007-konusmaci-dogrulama.md)).
`SPEAKER_VERIFICATION=0` ile kapatılır; eşik `VOICE_THRESHOLD` (sahte CRM).

## Ses hattı

Dosya tabanlı hat: WAV → faster-whisper (CPU, int8) → diyalog yöneticisi → Piper TTS (cümle cümle).
Varsayılan STT modeli `small`; `large-v3-turbo` daha doğru ama kısa bir yanıtta 4 çekirdekte
~6 sn sürüyor ([ADR 0004](docs/adr/0004-stt-modeli-secimi.md), [ölçümler](docs/benchmarks.md)).

```bash
uv sync --extra audio   # faster-whisper, Piper
make bench-stt          # model karşılaştırması + uçtan uca hat (uzun sürer; CI'da da çalışır)
```

## KVKK notu

Ses izi biyometrik veridir ve KVKK'da özel nitelikli kişisel veri sayılır. Bu projede gerçek müşteri
verisi kullanılmaz; konuşmacı doğrulama için yalnızca açık rızayla kaydedilmiş sesler kullanılır.
