# Ölçümler

Bu dosya ölçüm iş akışlarının çıktılarından derlenir:
`.github/workflows/realtime-benchmark.yml` (gerçek zamanlı yığın, yerelde `make up && make bench-realtime`)
ve `.github/workflows/benchmark.yml` (STT modelleri, yerelde `make bench-stt`).

Kararlar için bkz. [ADR 0004](adr/0004-stt-modeli-secimi.md) ve [ADR 0005](adr/0005-gercek-zamanli-akis.md).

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
