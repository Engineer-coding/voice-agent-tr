# 0009: Gözlemlenebilirlik ve dağıtım

- Durum: Kabul edildi
- Tarih: 2026-11-29

## Bağlam

Plan Aşama 8: Langfuse izleri, Prometheus metrikleri, Grafana paneli, sağlık kontrolleri, tek
komutla ayağa kalkan Docker Compose, isteğe bağlı kind üzerinde Kubernetes. Kabul: yeni bir
makinede `docker compose up` ile demo 5 dakikada çalışır.

Metrikler ve gecikme panosu Aşama 4-5'te geldi; eksik olanlar izler, araç ve güvenlik
metrikleri, kabul ölçümü ve Kubernetes.

## Karar

1. **İzler OpenTelemetry ile, gönderim OTLP/HTTP.** Bir tur bir izdir: `voice.turn` altında
   `stt`, `speaker.embed`, `dialogue` (altında her `llm.decide` ve `tool.<ad>`), `tts`. Diyalog
   iş parçacığında çalışsa da bağlam `asyncio.to_thread` ile taşındığından aynı izdedir.
   - Compose'da Jaeger (all-in-one, tek konteyner, ~50 MB) izleri toplar; arayüz :16686 ve
     Grafana'da Jaeger veri kaynağı.
   - Langfuse: `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` verilirse izler
     Langfuse'un OTLP ucuna da gider (bulut ya da kendi kurulumu). Langfuse compose'a
     konmadı: v3 kendi kurulumu Postgres, ClickHouse, Redis ve S3 ister; 5 dakika hedefini ve
     demo makinesinin belleğini zorlar. OTLP sayesinde kod Langfuse'a bağlı değildir.
   - Span'lerde kişisel veri yoktur: `dialogue` girdisi ve çıktısı (`input.value`,
     `output.value`, Langfuse bu adları okur) `mask_text` ile maskelenir; istisna mesajı
     yazılmaz (yalnızca türü); ses izi ve ham ses hiç yazılmaz. Test bunu denetler.
   - Yapılandırma yoksa OpenTelemetry API'si iz üretmez; testlerde ve `make chat`'te maliyet yok.
2. **Metrikler:** `voice_tool_calls_total{tool, initiator, outcome}` (ok, error, blocked) ve
   Aşama 7'nin `voice_rate_limited_total{kind}` sayacı panoya eklendi: engellenen araç
   çağrıları, oran sınırı, araç çağrısı hızı.
3. **Tek komut:** Depo kökündeki `compose.yaml`, `deploy/docker-compose.yml`'i içerir;
   `docker compose up` yeterlidir. Ağ geçidinin sağlık kontrolü `/ready`'dir (modeller yüklendi,
   Redis erişilebilir; `start_period` 300 sn), böylece `docker compose up --wait` demo hazır
   olunca döner. `/health` yalnızca sürecin ayakta olduğunu söyler (Kubernetes canlılık sondası).
4. **Kabul ölçümü CI'da:** GitHub Actions'ın her işi yeni bir sanal makinede başlar (Docker
   imaj önbelleği ve model önbelleği yok), "yeni makine" tanımına uyar. `compose` işi
   `docker compose up --build --wait` → `/ready` → `demo_check` (WebSocket'ten tarayıcı gibi
   görüşme: karşılama, kimlik, fatura; yanıtlarda ses çerçevesi; ardından Prometheus'ta araç
   metriği, Jaeger'da tur izi, Grafana'da pano) sürelerini ölçer ve 300 sn'yi aşarsa başarısız
   olur. Süreler iş özetine ve `docs/benchmarks.md`'ye yazılır.
5. **Kubernetes (kind):** `deploy/k8s` (kustomize): Redis, sahte CRM, ağ geçidi; ağ geçidinde
   başlangıç/canlılık sondası `/health`, hazır olma sondası `/ready`, model önbelleği için PVC,
   NodePort 30800 → makinede :8000. `make kind-up` ve "Kubernetes (kind)" iş akışı gerçek bir
   kind kümesinde dener. Prometheus, Grafana ve Jaeger Kubernetes'te kurulmadı; ağ geçidi
   `prometheus.io/*` açıklamalarını taşır (kümede Prometheus Operator ya da kube-prometheus
   beklenir).

## Sonuçlar

- Bir turun neden yavaş olduğu (STT mi, LLM mi, araç mı) izde tek bakışta görünür; gecikme
  panosu ortalamayı, iz tek turu gösterir.
- CI her PR'da compose yığınını sıfırdan kurar (~600 MB model indirir); süre de böylece her
  değişiklikte ölçülmüş olur.
- Sahte CRM SQLite kullandığından Kubernetes'te tek kopyadır; ağ geçidi oturumu Redis'te
  tuttuğu için çoğaltılabilir, ama model önbelleği PVC'si RWO olduğundan çoğaltmada ya imaja
  gömülü modeller ya da RWX depolama gerekir.
- IP başına bağlantı sınırı (ADR 0008) Kubernetes'te NodePort/Ingress arkasında düğüm ya da
  vekil IP'sini görebilir; Ingress kullanılırsa gerçek IP başlığı güvenilir vekilden okunmalı.
