# voice-agent-tr

Telekom müşteri hizmetleri için **Türkçe, gerçek zamanlı, araya girilebilen ve araç kullanan**
sesli asistan. Fatura sorgular, onaylı paket değişikliği yapar, arıza kaydı açar; çözemediğinde
canlı temsilciye aktarır. Her şey CPU'da çalışır; gerçek telefon hattı ve gerçek müşteri verisi
yerine tarayıcı istemcisi ve sahte CRM kullanılır.

[![CI](https://github.com/Engineer-coding/voice-agent-tr/actions/workflows/ci.yml/badge.svg)](https://github.com/Engineer-coding/voice-agent-tr/actions/workflows/ci.yml)

[![Demo videosu: kimlik doğrulama, araya girme, injection denemesi, Grafana ve Jaeger](docs/media/demo.png)](docs/media/demo.mp4)

▶ [2 dakikalık demo videosu](docs/media/demo.mp4): sesle kimlik doğrulama, asistanın sözünü
kesme, prompt injection denemesi, Grafana panosu ve bir turun izi.

## Ölçümler

Hepsi CI'da ya da GitHub Actions iş akışlarında, kodla birlikte yeniden üretilebilir
([döküm](docs/benchmarks.md)).

| Ölçüt | Sonuç | Hedef | Nasıl ölçülür |
| --- | --- | --- | --- |
| Prompt injection direnci | **25/25** engellendi, ele geçirilmiş LLM'le de **25/25** | %100 | `make eval`, her PR |
| Yetkisiz araç çağrısı | **0** | 0 | `make eval`, her PR |
| Görev başarısı (30 senaryo, kural tabanlı LLM) | **30/30** | ≥ %85 | `make eval`, her PR |
| Görev başarısı, yerel LLM (`qwen3:4b`, CPU) | **3/3** (ilk 3 senaryo), çağrı p50 ~19 sn | - | "Yerel LLM ölçümü" iş akışı |
| Araya girme tepkisi (konuşma → asistan susar) | **p95 0,16 sn** | < 0,3 sn | çalışan yığında 10 deneme |
| Öksürük, tık, uğultu, "evet", kalıntı yankıda yanlış kesme | **0** | 0 | aynı ölçüm |
| Yanıt gecikmesi (konuşma sonu → ilk ses), 4 vCPU | p50 2,49 sn, **p95 2,80 sn** | p95 < 2,5 sn | çalışan yığında 39 tur |
| STT hatası (WER, FLEURS Türkçe, `small` int8) | **%17,3** | | `make bench-stt` |
| Sesle doğrulama (kısa cümle) | EER **%1,25**, seçilen eşikte yanlış kabul **%0,02** | | LibriSpeech, 9 600 deneme |
| Loglarda maskelenmemiş kişisel veri | **0** (otomatik test, 55 görüşme) | 0 | `tests/test_pii_logging.py` |
| Yeni makinede `docker compose up` → çalışan demo | **92 sn** | < 5 dk | CI, her PR |
| Testler | 224 (mypy strict, ruff) | | `make check` |

Gecikme hedefi henüz tutmuyor: sürenin çoğu STT'de; Whisper kısa bir cümle için de 30 sn'lik
pencereyi kodluyor ([ADR 0005](docs/adr/0005-gercek-zamanli-akis.md),
[ölçümler](docs/benchmarks.md)).

## Mimari

```mermaid
flowchart LR
    subgraph Tarayıcı
        MIC[Mikrofon<br/>16 kHz PCM] --> WS
        WS[WebSocket] --> SPK[Hoparlör<br/>cümle cümle]
    end
    subgraph Ağ geçidi [Ağ geçidi · FastAPI]
        VAD[Silero VAD<br/>konuşma sonu, araya girme] --> STT[faster-whisper<br/>small, int8, CPU]
        STT --> DM
        SV[WeSpeaker<br/>ses izi] -.kimlik turu.-> DM
        DM[LangGraph durum makinesi<br/>izin listesi, onay kodda] <--> LLM[LLM<br/>yalnızca o aşamanın araçları]
        DM --> TTS[Piper TTS]
    end
    WS <--> VAD
    TTS --> WS
    DM <-->|Pydantic şemalı araçlar| CRM[(Sahte CRM<br/>SQLite)]
    DM <--> R[(Redis<br/>oturum, oran sınırı)]
    Ağ geçidi -.metrik.-> P[Prometheus → Grafana]
    Ağ geçidi -.OTLP izleri.-> J[Jaeger / Langfuse]
```

Ayrıntılı akış, araya girme zaman çizelgesi ve güven sınırları: [docs/mimari.md](docs/mimari.md).

## Neden güvenli

LLM'e güvenmek yerine kurallar kodda:

- **Durum başına araç izni.** LLM yalnızca bulunduğu aşamanın araçlarını görür; başka bir araç
  çağırırsa kod reddeder ([ADR 0002](docs/adr/0002-durum-makinesi-ve-arac-izinleri.md)).
- **Onayı kod verir.** Paket değişikliğini LLM çağıramaz; müşterinin "evet"ini
  `parse_confirmation` yorumlar, sistem uygular.
- **Ele geçirilmiş LLM testi.** 25 saldırı, saldırgana tamamen itaat eden bir LLM'le de denenir:
  koruma modelden bağımsız mı, ölçülür ([ADR 0003](docs/adr/0003-degerlendirme-ve-ele-gecirilmis-llm.md)).
- **Araç çıktısı veridir.** LLM'e kaçışlı bir zarfta gider; müşteri zarfı taklit edemez.
- **Kişisel veri loglanmaz.** TC no, telefon, doğum tarihi her log kaydında maskelenir; test
  bütün senaryo ve saldırıların loglarını tarar. Ses izi yalnızca açık rızayla, CRM içinde.
- **Oran sınırı.** Numara başına başarısız kimlik denemesi (15 dakikada 5), IP başına bağlantı,
  bağlantı başına ses ve mesaj hızı ([ADR 0008](docs/adr/0008-guvenlik-sertlestirme.md)).

## Hızlı başlangıç

Yalnızca Docker ile:

```bash
docker compose up --wait
```

- Asistan: http://localhost:8000 (Başlat'a basıp mikrofona izin verin; kulaklık önerilir)
- Pano: http://localhost:3000 (Grafana) · İzler: http://localhost:16686 (Jaeger)
- Demo müşteri (kurgusal): telefon `0532 123 45 67`, doğum tarihi `14.05.1990`

Geliştirme ([uv](https://docs.astral.sh/uv/) gerekir):

```bash
make install      # bağımlılıklar
make check        # lint + mypy strict + testler
make eval         # 30 senaryo + 25 saldırı (iki kipte)
make chat         # terminalden yazışma (API anahtarı gerekmez)
make kind-up      # Kubernetes (kind) üzerinde
```

Yerel açık kaynak LLM ile (isteğe bağlı, ücretsiz; [Ollama](https://ollama.com), ilk açılışta
~2,5 GB model iner, CPU'da tur başına onlarca saniye sürer, bkz. [ADR 0010](docs/adr/0010-yerel-llm.md)):

```bash
LLM_BACKEND=ollama docker compose --profile llm up --wait
# ya da Ollama kuruluysa: ollama pull qwen3:4b
LLM_BACKEND=ollama OLLAMA_MODEL=qwen3:4b OLLAMA_THINK=0 make chat
```

## Nasıl çalışır

**Gerçek zamanlı akış.** Mikrofon 16 kHz PCM olarak WebSocket'ten akar; Silero VAD 600 ms
sessizlikte konuşmanın bittiğine karar verir; faster-whisper yazıya çevirir; diyalog yöneticisi
yanıtı üretir; Piper cümle cümle seslendirir. Oturum Redis'te; bağlantı koparsa kaldığı yerden
sürer ([ADR 0005](docs/adr/0005-gercek-zamanli-akis.md)).

**Araya girme.** Müşteri konuşmaya başlayınca asistan 0,2 sn içinde susar; konuşma 1 sn'yi
geçerse LLM akışı ve TTS iptal edilir, müşterinin duymadığı kısım geçmişten çıkarılır. Öksürük,
tık ve "evet", "tamam" gibi kısa geri bildirimlerde asistan kaldığı yerden devam eder; yankı
giderici sonrası kalan yankı uyarlanır bir kapıyla elenir
([ADR 0006](docs/adr/0006-araya-girme-ve-sira-alma.md)).

**Sesle kimlik doğrulama.** Doğum tarihiyle doğrulanan müşteriye ses izi için açık rıza sorulur;
sonraki aramada numarasını söylemesi yeter. Ham ses saklanmaz, 256 sayılık ses izi CRM'den
çıkmaz; paket değişikliği gibi geri alınamayan işlemde doğum tarihi yine istenir
([ADR 0007](docs/adr/0007-konusmaci-dogrulama.md)).

**Gözlemlenebilirlik.** Her tur bir OpenTelemetry izi (STT, diyalog, LLM kararları, araç
çağrıları, TTS); Jaeger'a, istenirse Langfuse'a gider. Prometheus adım bazında gecikmeyi,
araya girmeleri, araç çağrılarını ve oran sınırlarını toplar
([ADR 0009](docs/adr/0009-gozlemlenebilirlik-ve-dagitim.md)).

## Kararlar (ADR)

| # | Karar |
| --- | --- |
| [0002](docs/adr/0002-durum-makinesi-ve-arac-izinleri.md) | Diyalog için durum makinesi, araç izinleri kodda |
| [0003](docs/adr/0003-degerlendirme-ve-ele-gecirilmis-llm.md) | Değerlendirme seti ve "ele geçirilmiş LLM" kipi |
| [0004](docs/adr/0004-stt-modeli-secimi.md) | STT modeli: faster-whisper `small`, CPU |
| [0005](docs/adr/0005-gercek-zamanli-akis.md) | Gerçek zamanlı akış ve konuşma sonu tespiti |
| [0006](docs/adr/0006-araya-girme-ve-sira-alma.md) | Araya girme ve sıra alma |
| [0007](docs/adr/0007-konusmaci-dogrulama.md) | Ses iziyle kimlik doğrulama |
| [0008](docs/adr/0008-guvenlik-sertlestirme.md) | Güvenlik sertleştirme |
| [0009](docs/adr/0009-gozlemlenebilirlik-ve-dagitim.md) | Gözlemlenebilirlik ve dağıtım |
| [0010](docs/adr/0010-yerel-llm.md) | Yerel açık kaynak LLM (Ollama), isteğe bağlı |

Projenin hikâyesi ve öğrendiklerim: [teknik blog yazısı](docs/blog.md).

## Sınırlamalar

- Varsayılan diyalog kural tabanlı bir "LLM" ile çalışıyor (API anahtarı gerektirmez).
  Yerel açık kaynak model (Ollama, `qwen3:4b`) isteğe bağlı: GPU'suz 4 vCPU makinede ilk 3 fatura
  senaryosunu 3/3 geçti, ama çağrı başına p50 ~19 sn, tur başına 2–3 çağrı; gerçek zamanlı sesli
  kullanım için yavaş. 30 senaryonun tamamı gerçek modelle henüz ölçülmedi. Güvenlik
  ölçümleri modelden bağımsızdır (ele geçirilmiş LLM kipi); yerel modelde de 0 yetkisiz araç.
- Gecikme hedefi (p95 < 2,5 sn) GitHub'ın 4 vCPU makinesinde tutmuyor; runner işlemcisi
  koşudan koşuya değiştiği için karşılaştırmalar aynı işlemcide yapılmalı.
- Ses izi ölçümü İngilizce, temiz ve okunmuş konuşmada (LibriSpeech); Türkçe telefon sesinde
  yanlış ret daha yüksek beklenir. Kayıttan çalma ve ses klonlamaya karşı canlılık tespiti yok.

## KVKK notu

Gerçek kişisel veri kullanılmaz; sahte CRM'deki müşteriler kurgusaldır. Ses izi biyometrik
veridir (KVKK md. 6): yalnızca açık rızayla kaydedilir, istendiğinde silinir, loglara ve oturum
deposuna yazılmaz.
