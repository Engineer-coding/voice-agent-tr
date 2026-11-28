# 0005: Gerçek zamanlı akış, konuşma sonu tespiti ve gecikme dökümü

- Durum: Kabul edildi
- Tarih: 2026-11-28

## Bağlam

Aşama 3, bileşenlerin dosya üzerinde doğru çalıştığını gösterdi. Gerçek görüşmede ses sürekli akar,
müşterinin ne zaman sustuğuna karar vermek gerekir ve her adımın süresi kullanıcının beklediği
toplam süreye eklenir. Hedef: konuşma sonu → ilk ses p95 < 2,5 sn, GPU olmadan.

## Karar

1. **Taşıma:** Tarayıcı ile ağ geçidi arasında tek bir WebSocket (`/ws/voice`). İstemci 16 kHz,
   16 bit PCM gönderir (AudioWorklet içinde örnek hızı düşürülür). Sunucu JSON olaylar ve cümle
   başına bir ikili ses çerçevesi gönderir. Protokol `gateway/voice.py` başında belgelidir.
2. **Konuşma sonu:** Silero VAD (faster-whisper ile gelen ONNX modeli, ek indirme yok), 32 ms
   pencereler. Konuşma en az 250 ms sürmeli; 600 ms sessizlik konuşmayı bitirir; 300 ms ön ek
   ilk hecenin kesilmesini önler.
3. **STT:** Whisper akışlı değildir. Ses akarken VAD çalışır, konuşma biter bitmez parça tek
   seferde çözülür. Konuşma sırasında ara (kısmi) çözümleme yapılmaz: aynı çekirdekleri kullanıp
   son çözümlemeyi geciktirir.
4. **TTS:** Yanıt cümlelere bölünür; ilk cümle seslendirilir seslendirilmez gönderilir.
5. **Oturum:** Görüşme durumu her turdan sonra Redis'e yazılır (1 saat TTL). Bağlantı koparsa
   istemci aynı `session_id` ile kaldığı yerden devam eder. Kimlik biçimi doğrulanır.
6. **Yarı çift yönlü:** Asistan konuşurken istemci mikrofon sesini göndermez; böylece asistanın
   kendi sesi yeni bir tur başlatmaz. Araya girme Aşama 5'te bu kısıtı kaldıracak.
7. **Yazarak giriş:** Aynı bağlantıdan `{"type": "text"}` mesajı. ADR 0004'teki risk için:
   telefon numarası yanlış duyulursa müşteri yazabilir; asistan doğrulanamayan numarayı ve
   tarihi geri okur.
8. **Gecikme dökümü:** Her tur için `vad`, `stt`, `llm`, `tts_first`, `first_audio` süreleri
   istemciye (`turn_end`) ve Prometheus histogramına (`voice_turn_step_seconds{step}`) yazılır.
   Grafana panosu p50/p95'i gösterir.

## Gerekçe ve alternatifler

- **WebRTC:** Ağ koşullarında daha dayanıklı ama sinyalleşme ve sunucu tarafı medya yığını
  gerektirir. Tarayıcı demosu ve yerel ağ için WebSocket yeterli ve test edilebilir.
- **Kısmi STT sonuçları:** Ekranda canlı yazı göstermek için cazip, fakat CPU'da her kısmi çözümleme
  ~1 sn sürüyor (ADR 0004) ve son çözümlemeyle çekirdek paylaşıyor. Gecikme hedefi öncelikli.
- **Daha kısa sessizlik eşiği (ör. 300 ms):** Gecikmeyi düşürür ama müşterinin düşünürken
  verdiği arada sözünü keser. 600 ms orta nokta; Aşama 5'te sıra alma ile yeniden ayarlanacak.
- **`first_audio` tanımı:** Kullanıcının hissettiği süre "son hece → ilk ses"tir. Bu yüzden VAD'ın
  sessizlik bekleme süresi de dahil edilir. Ölçüm aracı aynı süreyi istemci tarafında da ölçer
  ve iki değerin tutarlı olduğunu doğrular.

## Sonuçlar

- Olumlu: Hangi adımın yavaş olduğu her turda görünür; ölçüm GitHub Actions'ta tüm yığınla
  (`realtime-benchmark.yml`) tekrarlanabilir.
- İlk ölçüm (`docs/benchmarks.md`): ilk ses p50 2,9 sn, p95 3,3 sn; hedefin üstünde. Sürenin
  ~%70'i STT. İyileştirme adayları ölçüm notlarında.
- Olumsuz: Bütçenin ~0,6 sn'si sessizlik beklemesine gidiyor; Whisper akışlı olmadığı için uzun
  cümlelerde STT süresi uzar. Birden fazla eşzamanlı oturum STT kilidinde sıraya girer
  (tek süreç, tek model); ölçek Aşama 8'in konusu.
