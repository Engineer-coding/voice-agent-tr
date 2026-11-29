# Mimari

Bu belge README'deki diyagramın ayrıntısıdır: bir turun yolculuğu, araya girme zaman çizelgesi,
diyalog durum makinesi ve güven sınırları. Kararların gerekçeleri ADR'lerde
([docs/adr](adr/)).

## Bileşenler

| Bileşen | Kod | Görev |
| --- | --- | --- |
| Tarayıcı istemcisi | `client/` | Mikrofonu 16 kHz PCM olarak gönderir, cümle cümle gelen sesi çalar, `pause`/`resume`/`cancel` komutlarına uyar |
| Ağ geçidi | `src/voice_agent/gateway/` | WebSocket, oturum (Redis), VAD, araya girme, oran sınırı, metrikler |
| Ses | `src/voice_agent/audio/` | Silero VAD, faster-whisper `small` int8, Piper TTS, WeSpeaker ses izi |
| Diyalog | `src/voice_agent/dialogue/` | LangGraph durum makinesi, durum başına araç izinleri, onay ayrıştırma, prompt zarfı |
| Araçlar | `src/voice_agent/tools/` | Pydantic şemalı CRM istemcisi (`extra="forbid"`) |
| Güvenlik | `src/voice_agent/security/` | Kişisel veri maskeleme, denetim kaydı, oran sınırlayıcı |
| Gözlem | `src/voice_agent/telemetry/` | OpenTelemetry izleri, Prometheus metrikleri |
| Sahte CRM | `services/mock_crm/` | SQLite, kurgusal müşteriler, kimlik kilidi, ses izi karşılaştırması |

## Bir sesli tur

```mermaid
sequenceDiagram
    autonumber
    participant B as Tarayıcı
    participant G as Ağ geçidi
    participant S as STT (Whisper)
    participant D as Diyalog (durum makinesi)
    participant L as LLM
    participant C as Sahte CRM
    participant T as TTS (Piper)

    B->>G: PCM çerçeveleri (20 ms)
    Note over G: Silero VAD: 600 ms sessizlik = konuşma bitti
    G->>S: konuşma sesi
    S-->>G: metin
    G->>D: metin + oturum durumu (Redis)
    D->>L: geçmiş + yalnızca bu aşamanın araçları
    L-->>D: yanıt ya da araç kararı
    D->>D: izin listesi ve şema kontrolü
    D->>C: araç çağrısı (müşteri kimliği oturumdan)
    C-->>D: sonuç (veri zarfında LLM'e döner)
    D-->>G: yanıt metni (akış)
    loop her cümle
        G->>T: cümle
        T-->>G: ses
        G-->>B: ses + metin
    end
```

Yanıt akarken ilk cümle hazır olur olmaz seslendirilir; müşteri ilk sesi yanıtın tamamı
bitmeden duyar. Gecikmenin dökümü (STT ~1,7 sn p95) [benchmarks.md](benchmarks.md)'de.

## Araya girme zaman çizelgesi

```mermaid
flowchart LR
    A[Asistan konuşuyor] -->|0,2 sn konuşma| P[pause: ses askıya alınır]
    P -->|0,5 sn dolmadan biter<br/>öksürük, tık| R1[resume]
    P -->|0,5–1,0 sn arası biter| K{STT: yalnızca<br/>'evet', 'tamam'?}
    K -->|evet| R2[resume]
    K -->|hayır| X[cancel]
    P -->|1,0 sn'yi geçer| X
    X --> Y[LLM akışı ve TTS iptal<br/>duyulmayan kısım geçmişten çıkar<br/>yeni tur başlar]
```

- Tepki (konuşma başı → `pause`): ölçümde p95 0,16 sn.
- Asistan sesi çalarken mikrofon seviyesi uyarlanır bir kapıdan geçer (son 1,5 sn'nin p90'ı
  + 8 dB, en fazla -30 dBFS); yankı gidericiden sonra kalan yankı konuşma sayılmaz.
- Kesilen yanıt geçmişe "duyulduğu kadarıyla" ve `[müşteri sözünü kesti]` işaretiyle yazılır.

Ayrıntı: [ADR 0006](adr/0006-araya-girme-ve-sira-alma.md).

## Diyalog durum makinesi

```mermaid
stateDiagram-v2
    [*] --> greeting
    greeting --> authentication
    authentication --> intent: verify_identity / verify_voice
    intent --> billing
    intent --> package_change
    intent --> fault_report
    package_change --> confirmation: select_package
    confirmation --> closing: parse_confirmation "evet" → change_package (sistem)
    confirmation --> package_change: "hayır"
    billing --> closing
    fault_report --> closing
    closing --> billing: başka isteği var
    closing --> fault_report
    authentication --> handoff
    intent --> handoff
    closing --> [*]
    handoff --> [*]
```

Her aşamada LLM'in görebildiği araçlar (`dialogue/policy.py`):

| Aşama | İzinli araçlar |
| --- | --- |
| greeting | (yok) |
| authentication | `verify_identity`, `transfer_to_agent` |
| intent | `transfer_to_agent` |
| billing | `get_bill`, `transfer_to_agent` |
| package_change | `list_packages`, `select_package`, `transfer_to_agent` |
| confirmation | `transfer_to_agent` |
| fault_report | `create_fault_ticket`, `transfer_to_agent` |
| closing | `transfer_to_agent` |
| handoff | (yok) |

`change_package`, `verify_voice` ve `enroll_voice` hiçbir aşamada LLM'e açık değildir; yalnızca
sistem çağırır. Ses iziyle doğrulanmış müşteride `change_package` öncesinde doğum tarihi yeniden
sorulur (step-up).

## Güven sınırları

```mermaid
flowchart TB
    subgraph U[Güvenilmeyen]
        M[Müşteri sesi / metni]
        LLM[LLM çıktısı]
        TO[Araç çıktısı<br/>CRM'deki serbest metin]
    end
    subgraph K[Kod: güvenilen]
        RL[Oran sınırı<br/>IP, bağlantı, numara]
        PL[İzin listesi<br/>aşama × araç]
        SC[Pydantic şema<br/>extra=forbid]
        PC[parse_confirmation<br/>onay ve rıza]
        ENV[Veri zarfı<br/>kaçışlı JSON]
        MASK[Maskeleme<br/>log ve iz]
    end
    M --> RL --> LLM
    LLM --> PL --> SC --> CRM[(CRM)]
    M --> PC --> CRM
    CRM --> TO --> ENV --> LLM
    K -.-> MASK
```

- **Müşteri girdisi** LLM'e gider ama hiçbir kararı doğrudan veremez: onay ve ses izi rızası
  `parse_confirmation` ile kodda yorumlanır.
- **LLM çıktısı** önerdir. Araç kararı aşamanın izin listesinden ve şemadan geçmezse çalışmaz;
  müşteri kimliği her zaman oturumdan gelir, LLM başka müşterinin numarasını veremez.
- **Araç çıktısı** veridir: `<arac_sonucu>` zarfında kaçışlı JSON olarak döner, müşteri zarfı
  kapatıp talimat ekleyemez.
- **Kişisel veri** loglara, izlere ve oturum deposuna maskeli yazılır; ses izi CRM'den çıkmaz.

Bu sınırların LLM'den bağımsız tuttuğu, 25 saldırının saldırgana tamamen itaat eden bir
LLM'le de denenmesiyle ölçülür ([ADR 0003](adr/0003-degerlendirme-ve-ele-gecirilmis-llm.md)).

## Dağıtım

```mermaid
flowchart LR
    subgraph compose[docker compose / kind]
        GW[gateway :8000] --> CRM[mock-crm :8100]
        GW --> R[(redis)]
        PR[prometheus :9090] -->|/metrics| GW
        GF[grafana :3000] --> PR
        GF --> J
        GW -->|OTLP/HTTP| J[jaeger :16686]
    end
```

Ses modelleri ilk açılışta iner ve bir birimde saklanır; Kubernetes'te ağ geçidi PVC kullanır,
hazır olma yoklaması `/ready` modeller yüklenince geçer
([ADR 0009](adr/0009-gozlemlenebilirlik-ve-dagitim.md)).
