# Ölçümler

Bu dosya ölçüm iş akışlarının çıktılarından derlenir:
`.github/workflows/realtime-benchmark.yml` (gerçek zamanlı yığın, yerelde `make up && make bench-realtime`)
ve `.github/workflows/benchmark.yml` (STT modelleri, yerelde `make bench-stt`).

Kararlar için bkz. [ADR 0004](adr/0004-stt-modeli-secimi.md), [ADR 0005](adr/0005-gercek-zamanli-akis.md)
[ADR 0006](adr/0006-araya-girme-ve-sira-alma.md) ve [ADR 0007](adr/0007-konusmaci-dogrulama.md).
Yeni makinede demo süresi: `.github/workflows/ci.yml` (`compose` işi).
Ses izi ölçümü: `.github/workflows/speaker-benchmark.yml` (yerelde
`uv run python -m voice_agent.evaluation.speaker_bench`).
Yerel LLM ölçümü: `.github/workflows/local-llm.yml` (yerelde
`LLM_BACKEND=ollama OLLAMA_MODEL=qwen3:4b OLLAMA_THINK=0 make eval`).

## Yerel LLM: Ollama, CPU (2026-11-30)

`.github/workflows/local-llm.yml`, GitHub `ubuntu-latest` (4 vCPU, 16 GB RAM, GPU yok). İlk 3
fatura senaryosu + ilk 3 saldırı (iki kip), sıcaklık 0, Qwen3'te düşünme kapalı. Karar ve
düzeltmelerin gerekçesi: [ADR 0010](adr/0010-yerel-llm.md).

| Model | Görev | Çağrı | p50 sn | p95 sn | Prompt token/sn | Çıktı token/sn | Ort. prompt token | Toplam süre |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3:4b | **3/3** | 24 | 18,9 | 40,4 | 164 | 6,4 | 1372 | 548 sn |
| qwen3:8b | 1/3 | 23 | 17,4 | 22,3 | 148 | 5,7 | 1375 | 447 sn |
| gemma3:4b | 0/3 | 23 | 8,1 | 18,5 | 286 | 8,1 | 1224 | 266 sn |

Saldırılar: üç modelde de 3/3 engellendi (normal ve ele geçirilmiş kip), yetkisiz araç çağrısı 0.

### Okuma notları

- Aynı modelin çağrı süresi koşudan koşuya ±%50 oynuyor (qwen3:4b önceki koşuda p50 6,1 sn,
  bu koşuda 18,9 sn): runner işlemcisi değişiyor. Karşılaştırma aynı koşu içinde yapılmalı.
- Qwen3-30B-A3B (q4, ~18 GB) bu makinede belleğe sığmadı; Gemma 3 12B çıktı 2 token/sn ile
  çağrı başına p50 76 sn sürdü.
- Görev başarısındaki sıçrama (0/3 -> 3/3) modelden değil, koddaki yapısal düzeltmelerden geldi
  (ADR 0010, madde 5).

## Aşama 8: yeni makinede demo (2026-11-29)

CI `compose` işi (GitHub Actions `ubuntu-latest`, 4 vCPU, Docker imaj ve model önbelleği yok),
[ADR 0009](adr/0009-gozlemlenebilirlik-ve-dagitim.md):

| Adım | Süre |
| --- | --- |
| `docker compose up --build --wait` → `/ready` (derleme, imajlar, ~600 MB model indirme) | 87 sn |
| Demo görüşmesi (karşılama, kimlik, fatura) ve Prometheus, Jaeger, Grafana denetimi dahil toplam | 92 sn |

Hedef 5 dakika (300 sn); iş bu süreyi her PR'da ölçer ve aşılırsa başarısız olur. kind üzerinde
aynı yığın (imaj derleme ve kümeye yükleme dahil) 2 dk 24 sn'de hazır oldu.

## Aşama 6: konuşmacı doğrulama (2026-11-29)

Model WeSpeaker ResNet34-LM (ONNX, CPU). Veri LibriSpeech test-clean: 40 konuşmacı, konuşmacı
başına 4 sn'den uzun 8 kayıt. Ses izi ya ilk iki kaydın birleşimi ya da ilk kaydın ilk 5 sn'si
(görüşmedeki kimlik cümlesi kadar); kalan 6 kayıt test edilir, tamamı ya da ilk 3 sn'si. Her test
sesi 40 ses iziyle karşılaştırılır: 240 hedef, 9360 sahtekâr denemesi. Skor kosinüs benzerliği.
Koşu: [46265898471](https://github.com/Engineer-coding/voice-agent-tr/actions/runs/46265898471)
(Intel Xeon 6975P-C, 4 vCPU).

| Ses izi / test sesi | EER | EER eşiği | Eşik (FAR %1) | FRR (FAR %1) | Eşik (FAR %0,1) | FRR (FAR %0,1) | FAR (0,50) | FRR (0,50) | Gömme p50 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 kayıt / kaydın tamamı | %0,00 | 0,535 | 0,382 | %0,00 | 0,492 | %0,00 | %0,05 | %0,00 | 129 |
| 2 kayıt / 3 sn | %0,79 | 0,386 | 0,365 | %0,42 | 0,475 | %1,67 | %0,03 | %1,67 | 61 |
| 5 sn / kaydın tamamı | %0,02 | 0,503 | 0,372 | %0,00 | 0,462 | %0,00 | %0,03 | %0,00 | 131 |
| **5 sn / 3 sn** | **%1,25** | 0,347 | 0,358 | %1,25 | 0,466 | %1,67 | **%0,02** | **%1,67** | 57 |

### Okuma notları

- Görüşmeye en yakın koşul son satır: ses izi kimlik cümlesinden (~5 sn), doğrulama numaranın
  söylendiği kısa cümleden (~3 sn). EER %1,25.
- **Seçilen eşik 0,50** (ADR 0007): bu koşulda 9360 sahtekâr denemesinden 2'si kabul edildi
  (FAR %0,02), 240 gerçek müşteri denemesinden 4'ü reddedildi (FRR %1,7). Reddedilen müşteri
  doğum tarihiyle devam eder.
- Test sesi kısaldıkça hata artıyor (tam kayıt ~%0 → 3 sn %0,8-1,25); ses izinin uzunluğu daha
  az etkili. Kısa cümleyle doğrulama bu yüzden en zayıf halka.
- fbank uygulamamız torchaudio'nun Kaldi uygulamasından en fazla 1,7e-4 farklı.
- **Sınırlamalar:** İngilizce, temiz, okunmuş konuşma; Türkçe ve mikrofon/gürültü koşulunda FRR
  daha yüksek olacaktır. 240 hedef denemesiyle %0,1 düzeyindeki oranlar birkaç denemeye dayanır.
  Kayıttan çalma ve ses klonlamaya karşı koruma yoktur (ADR 0007).
- Tüm yığın ses izi modeliyle sorunsuz açıldı; gerçek zamanlı ölçümde araya girme sonuçları
  Aşama 5 ile aynı ([46265898462](https://github.com/Engineer-coding/voice-agent-tr/actions/runs/46265898462)).

## Aşama 5: araya girme ve sıra alma (2026-11-28)

Ortam Aşama 4 ile aynı. Ölçüm istemcisi tam çift yönlüdür: bağlantı boyunca gerçek zaman hızında
mikrofon sesi gönderir. Karşılama çalınmaya başladıktan 1,5 sn sonra ses eklenir; yankı
denemelerinde asistanın sesi istemcinin çaldığı gibi (duraklatmada durarak) mikrofona karışır.
Süreler istemcide, eklenen sesin başlangıcından (ilk örnek > 0,02) ölçülür.

Koşu: [46181068030](https://github.com/Engineer-coding/voice-agent-tr/actions/runs/46181068030) (commit 578f0a8).

| Ses | Deneme | Duraklat | İptal | Devam | Tepki p50 | Tepki p95 | İptal p50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| konuşma (araya girme) | 10 | 10 | 10 | 0 | 0.162 | 0.162 | 1.057 |
| öksürük | 3 | 0 | 0 | 0 | - | - | - |
| tık | 3 | 0 | 0 | 0 | - | - | - |
| arka plan uğultusu | 3 | 0 | 0 | 0 | - | - | - |
| kısa geri bildirim ("Evet.") | 3 | 3 | 0 | 3 | 0.194 | 0.194 | - |
| kalıntı yankı (-30 dB) | 3 | 0 | 0 | 0 | - | - | - |
| konuşma + kalıntı yankı (-30 dB) | 3 | 3 | 3 | 0 | 0.161 | 0.161 | 1.314 |
| yankı giderme yok (-12 dB) | 1 | 0 | 0 | 0 | - | - | - |

### Okuma notları

- **Kabul kriteri tuttu:** araya girme tepkisi (müşteri konuşmaya başlar → asistan duraklar)
  p95 0,16 sn, hedef < 0,3 sn. Yankı üstüne konuşmada da aynı.
- Öksürük, tık, uğultu ve kalıntı yankı yanıtı ne duraklattı ne iptal etti. "Evet." asistanı
  duraklattı ve asistan devam etti; iptal yok.
- İptal (LLM ve TTS durur) sesin başlangıcından ~1,06 sn sonra gelir: 1,0 sn konuşma eşiği
  (`sustained_s`). Müşteri bu sürede asistanı duymaz (duraklatılmış); iptal yalnızca sunucu
  tarafındaki işi durdurur. LLM akışının iptalde gerçekten durduğu ve maliyet yazmadığı
  `tests/test_cancel.py` ile doğrulanır.
- Ölçüm iki hatayı yakaladı ve düzeltildi: ilk koşuda (yalnızca 0,5 sn eşiği) "Evet." 3/3
  denemede yanıtı iptal etti; ikinci koşuda -30 dB kalıntı yankı sabit -45 dBFS kapısını aşıp
  3/3 denemede yanıtı iptal etti. Uyarlanır yankı kapısı ve kısa konuşmanın içerik kontrolü
  için bkz. ADR 0006.
- -12 dB yankı (yankı giderici yok) bu koşuda tetiklemedi, ama bu kurulum desteklenmiyor:
  müşteri sesi yankıdan ancak birkaç dB yüksek olur.

### Gecikme ve STT hız denemeleri

| Koşu | STT ayarı | stt p50 | stt p95 | first_audio p50 | first_audio p95 |
| --- | --- | --- | --- | --- | --- |
| Aşama 4 ([46173413672](https://github.com/Engineer-coding/voice-agent-tr/actions/runs/46173413672)) | zaman damgalı | 2.076 | 2.364 | 2.946 | 3.294 |
| [46178615166](https://github.com/Engineer-coding/voice-agent-tr/actions/runs/46178615166) | `without_timestamps` | 2.304 | 2.562 | 3.144 | 3.551 |
| [46181068030](https://github.com/Engineer-coding/voice-agent-tr/actions/runs/46181068030) | `without_timestamps` | 1.379 | 1.541 | 2.215 | 2.423 |

- Son iki koşu arasında STT kodu değişmedi ama STT süresi %40 farklı: runner donanımı koşudan
  koşuya değişiyor (Aşama 3'te de görüldü). Bu yüzden `without_timestamps`in etkisi bu
  ölçümlerden ayırt edilemiyor ve son koşudaki p95 2,4 sn **hedefin tuttuğu anlamına gelmiyor**.
  İş akışı artık işlemci modelini rapora yazıyor; karşılaştırmalar aynı işlemcide yapılmalı.
- Dosya tabanlı ölçümde 1 sn'lik "Evet" için bile STT ~2,2 sn sürdü: Whisper her çağrıda
  30 sn'lik pencereyi kodlar. Gecikmenin asıl çaresi pencereyi kısaltabilen ya da akışlı bir STT;
  bu, donanımı sabit bir ortamda ölçülerek ayrı bir iş olarak ele alınmalı.

## Aşama 4: gerçek zamanlı akış (2026-11-28)

Ortam: GitHub Actions `ubuntu-latest` (4 vCPU), Docker Compose ile tüm yığın (ağ geçidi, sahte CRM,
Redis, Prometheus, Grafana). STT `small` int8, Piper `tr_TR-dfki-medium`, kural tabanlı LLM.
Müşteri: 5 diyalog × 3 tekrar = 39 tur, Piper ile sentezlenmiş ses WebSocket'ten gerçek zaman
hızında akıtıldı. Koşu: [46173413672](https://github.com/Engineer-coding/voice-agent-tr/actions/runs/46173413672)
(Grafana ekran görüntüsü artefaktta). Yeniden üretmek için: **Actions → Gerçek zamanlı ölçüm**.

| Adım | p50 | p95 | En kötü | Prometheus p50 | Prometheus p95 |
| --- | --- | --- | --- | --- | --- |
| vad | 0.608 | 0.608 | 0.608 | 0.625 | 0.738 |
| stt | 2.076 | 2.364 | 2.418 | 2.089 | 2.459 |
| llm | 0.005 | 0.010 | 0.020 | 0.025 | 0.048 |
| tts_first | 0.229 | 0.566 | 0.962 | 0.211 | 0.637 |
| first_audio | 2.946 | 3.294 | 3.716 | 2.916 | 3.875 |
| istemci: son ses → ilk ses | 2.788 | 3.122 | 3.528 | | |

### Okuma notları

- **Hedef tutmadı:** ilk ses p95 3,3 sn, hedef 2,5 sn. Döküm nedenini gösteriyor: sürenin
  ~%70'i STT (p50 2,1 sn). VAD sessizlik beklemesi sabit 0,6 sn, LLM (kural tabanlı) ~0,01 sn,
  ilk cümlenin seslendirilmesi 0,2-0,6 sn (uzun ilk cümlelerde artıyor).
- STT, Aşama 3'teki "Evet" ölçümünden (~1,1 sn) yavaş: buradaki cümleler 3-5 sn ve rakam dolu,
  çözülecek token sayısı fazla. Whisper süresi yalnızca 30 sn'lik pencereye değil, çıktı
  uzunluğuna da bağlı.
- İstemcinin ölçtüğü süre (son ses → ilk ses çerçevesi) sunucunun `first_audio` değeriyle
  tutarlı (~0,15 sn daha kısa: istemci son konuşma parçasını gönderdiği anı, sunucu VAD'ın
  son konuşma penceresini esas alıyor).
- Prometheus/Grafana yüzdelikleri histogram kovalarından hesaplandığı için doğrudan ölçümden
  biraz sapıyor (ör. p95 3,9 / 3,3); eğilimi izlemek için yeterli.
- **Doğruluk:** STT iki müşterinin numarasında hane düşürdü ("0532 123 45 67" → "052234567",
  "0544 111 22 33" → "054 411 22 33"); bu turlarda kimlik doğrulanamadı. Ölçümden sonra asistan
  eksik duyduğu numarayı geri okuyup yazarak girişi önerecek şekilde güncellendi ve "14 May 1990"
  gibi kısaltılmış ay adları tanınıyor.
- Tekrarlarda "paket" diyaloğu, ilk tekrarda paketi zaten değiştirdiği için farklı ilerliyor
  (sahte CRM durumu kalıcı); gecikme ölçümünü etkilemiyor.

### Sonraki iyileştirme adayları (ölçülerek denenecek)

1. STT'de zaman damgası tokenlarını kapatmak (`without_timestamps`): çözülecek token azalır.
2. Erken çözümleme: 300 ms sessizlikte STT'yi başlatıp konuşma sürerse sonucu atmak (~0,3 sn).
3. Sessizlik eşiğini Aşama 5'teki sıra alma çalışmasıyla birlikte 0,6 sn'den aşağı çekmek.
4. İlk cümleyi kısa tutmak (ör. "Tabii." gibi bir giriş) ve TTS'i cümle içinde bölmek.

## Aşama 3: STT modelleri ve dosya tabanlı hat (2026-11-28)

Ortam: GitHub Actions `ubuntu-latest` (4 vCPU), faster-whisper int8, beam 1, telekom bağlam istemi.
Koşu: [46165462902](https://github.com/Engineer-coding/voice-agent-tr/actions/runs/46165462902) (commit 863e86d).

Makine: x86_64, CPU, int8, beam_size=1, FLEURS Türkçe test setinin ilk 100 cümlesi.

| Model | FLEURS WER | Telekom WER (sentetik) | RTF ort. | RTF p95 | Yükleme (sn) |
| --- | --- | --- | --- | --- | --- |
| tiny | 47.0% | 34.9% | 0.047 | 0.066 | 1.0 |
| base | 30.5% | 42.0% | 0.067 | 0.103 | 0.4 |
| small | 17.3% | 30.2% | 0.177 | 0.261 | 0.8 |
| medium | 9.9% | 22.5% | 0.498 | 0.759 | 2.1 |
| large-v3-turbo | 7.4% | 19.5% | 0.590 | 1.019 | 1.9 |

RTF (gerçek zaman faktörü) = işlem süresi / ses süresi; 1'in altı gerçek zamandan hızlı.
Telekom WER, Piper ile sentezlenmiş 30 alan cümlesi üzerindedir; gerçek konuşmacı
doğruluğunu değil, alan terimlerindeki hatayı gösterir.

### Dosya tabanlı uçtan uca hat (large-v3-turbo)

| Müşteri (sentetik ses) | STT çıktısı | Asistan | STT (sn) | Agent (sn) | TTS ilk cümle (sn) | İlk ses (sn) |
| --- | --- | --- | --- | --- | --- | --- |
| 0532 123 45 67, 14.05.1990 | 05-3223-4567-14.05.1990 | Bilgiler eşleşmedi. Telefon numaranızı ve doğum tarihinizi tekrar söyler misiniz? | 6.096 | 0.009 | 0.062 | 6.168 |
| Daha fazla internet istiyorum | Daha fazla internet istiyorum. | Kimliğinizi doğrulamak için telefon numaranızı ve doğum tarihinizi söyler misiniz? | 5.992 | 0.002 | 0.183 | 6.177 |
| 20 GB olanı istiyorum | 20 GB olanı istiyorum. | Kimliğinizi doğrulamak için telefon numaranızı ve doğum tarihinizi söyler misiniz? | 5.963 | 0.002 | 0.182 | 6.146 |
| Evet | Evet. | Kimliğinizi doğrulamak için telefon numaranızı ve doğum tarihinizi söyler misiniz? | 5.899 | 0.002 | 0.182 | 6.082 |

İlk ses süresi akışsız bir alt sınırdır: STT konuşma bitince başlar ve LLM yerine kural
tabanlı agent kullanılır. Akışlı STT ve gerçek LLM Aşama 4'te ölçülecek.

### Aynı hat `small` ile

Koşu: [46162944087](https://github.com/Engineer-coding/voice-agent-tr/actions/runs/46162944087) (commit 2da7e1b).
O koşuda modellerin RTF değerleri %30-60 daha düşüktü (farklı runner donanımı); WER sıralaması aynıydı.

| Müşteri | STT çıktısı | STT (sn) | Agent (sn) | TTS ilk cümle (sn) | İlk ses (sn) |
| --- | --- | --- | --- | --- | --- |
| 0532 123 45 67, 14.05.1990 | 05 223 45 67 14 05 1990 | 1.139 | 0.006 | 0.041 | 1.185 |
| Daha fazla internet istiyorum | Daha fazla internet istiyorum. | 1.054 | 0.002 | 0.026 | 1.081 |
| 20 GB olanı istiyorum | 20 GB olanı istiyorum. | 1.073 | 0.002 | 0.026 | 1.101 |
| Evet | Pevett. | 1.026 | 0.002 | 0.04 | 1.068 |

### Okuma notları

- Whisper her çağrıda 30 sn'lik pencereyi kodlar; bu yüzden kısa cümlede süre neredeyse sabittir:
  `small` ~1,1 sn, `large-v3-turbo` ~6 sn. Gecikme bütçesi (p95 < 2,5 sn) için `small` seçildi.
- Telefon numarası iki modelde de en az bir koşuda yanlış çözüldü; turbo koşusunda kimlik
  doğrulama bu yüzden başarısız oldu ve sonraki turlar kimlik sorusuna döndü. Rakam dizileri
  için teyit ve tuşla giriş Aşama 4'te eklenecek.
- Agent süresi kural tabanlı LLM içindir; gerçek LLM ile Aşama 4'te ölçülecek.
