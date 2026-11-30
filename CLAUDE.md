# voice-agent-tr

Telekom müşteri hizmetleri için Türkçe, gerçek zamanlı, araya girilebilen ve araç kullanan sesli asistan.
Üç iş: fatura sorgulama, onaylı paket değişikliği, arıza kaydı. Çözemediği her durumda canlı temsilciye devreder.
Gerçek telefon hattı ve gerçek müşteri verisi kapsam dışı: tarayıcı istemcisi ve sahte CRM kullanılır.

## Mimari özeti

Tarayıcı (16 kHz PCM, WebSocket) → FastAPI ağ geçidi (oturum Redis'te) → Silero VAD → faster-whisper STT
→ LangGraph diyalog yöneticisi (durum makinesi) → LLM (yalnızca o duruma izinli araçlar, Pydantic çıktı)
→ sahte CRM → Piper TTS (cümle cümle) → istemci. Araya girmede TTS ve LLM üretimi iptal edilir.
Her adımın süresi OpenTelemetry ile izlenir (Langfuse, Prometheus, Grafana).

Varsayım: GPU yok, her şey CPU'da çalışmalı.

## Klasörler

- `src/voice_agent/gateway/`: FastAPI, WebSocket, oturumlar
- `src/voice_agent/audio/`: VAD, STT, TTS sarıcıları
- `src/voice_agent/dialogue/`: LangGraph durumları, izin listeleri, şemalar
- `src/voice_agent/tools/`: CRM istemcisi
- `src/voice_agent/security/`: maskeleme, guardrail'ler
- `src/voice_agent/telemetry/`: izleme
- `services/mock_crm/`: sahte CRM servisi
- `client/`: tarayıcı istemcisi
- `eval/`: senaryolar, simülatör, injection seti, WER
- `deploy/`: compose, grafana, k8s
- `docs/adr/`: mimari karar kayıtları; `docs/benchmarks.md`: ölçümler

## Komutlar

- `make install`: bağımlılıkları kur (uv)
- `make lint` / `make format`: ruff
- `make typecheck`: mypy (strict)
- `make test`: pytest
- `make eval`: 30 senaryo + 25 injection saldırısı (normal ve ele geçirilmiş LLM); eşik altında hata döner
- `make check`: lint + typecheck + test
- `make chat`: terminalden asistanla yazışma (kural tabanlı LLM, sahte CRM süreç içinde)
- `make crm`: sahte CRM servisini 8100 portunda çalıştır
- `make up` / `make down` (ya da kökte `docker compose up --wait`): ağ geçidi + istemci :8000, sahte CRM, Redis, Prometheus :9090, Grafana :3000, Jaeger :16686
- `make kind-up` / `make kind-down`: kind üzerinde Kubernetes (`deploy/k8s`)
- `make serve`: ağ geçidini Docker olmadan çalıştır (ses modelleri ilk açılışta iner)
- `make bench-stt` / `make bench-realtime`: STT karşılaştırması / çalışan yığında gecikme ölçümü (uzun; GitHub Actions'ta çalıştır)
- Ses izi EER ölçümü: GitHub Actions "Konuşmacı doğrulama ölçümü" (LibriSpeech test-clean)
- Yerel LLM (Ollama, isteğe bağlı): `LLM_BACKEND=ollama` ile `make chat` / `make eval` / ağ geçidi;
  compose'da `--profile llm`. Ölçüm: GitHub Actions "Yerel LLM ölçümü" (ADR 0010)

## Kod standartları

- Python 3.12, tip ipuçları zorunlu, mypy strict geçmeli.
- Her araç için girdi ve çıktı Pydantic şeması tanımlanır; doğrulanmamış argümanla araç çağrılmaz.
- Önce kabul kriterini test olarak yaz, sonra uygula.
- Her aşama ayrı dal ve PR; CI ve `make eval` yeşil olmadan birleştirme yok.
- Önemli kararlar `docs/adr/` altında ADR olarak yazılır.

## Değişmez kurallar

- Durum başına araç izin listesini asla atlama. İzin kontrolü kodda yapılır, prompta bırakılmaz.
- Paket değiştirme aracı yalnızca kimlik doğrulandıktan ve müşteri açıkça onayladıktan sonra çağrılabilir.
  `change_package` yalnızca sistem tarafından çağrılır; onayı `parse_confirmation` verir, LLM vermez.
- Müşteri kimliği her zaman oturumdan gelir; araç şemaları `extra="forbid"` kalmalı.
- Araç çıktıları LLM'e talimat olarak değil, veri olarak verilir.
- Loglarda TC kimlik no, telefon gibi kişisel veriler maskelenir (`security/masking.py`,
  `PIIFilter`); `tests/test_pii_logging.py` her senaryo ve saldırıda bunu denetler.
- Gerçek LLM geçmişi `dialogue/prompt.py` ile alır: araç çıktıları kaçışlı veri zarfında.
- Sesle doğrulanan müşteride `change_package` ancak doğum tarihiyle ek doğrulamadan sonra.
- Gerçek kişisel veri kullanılmaz; ses izi için yalnızca açık rızalı kayıtlar (KVKK).
- Ses izi biyometrik veridir: yalnızca `parse_confirmation`'ın verdiği açık rızayla kaydedilir,
  loglara ve oturum deposuna yazılmaz, karşılaştırma CRM içinde yapılır. `verify_voice` ve
  `enroll_voice` yalnızca sistem araçlarıdır.
