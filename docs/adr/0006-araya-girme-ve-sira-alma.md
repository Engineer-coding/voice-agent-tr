# 0006: Araya girme ve sıra alma

- Durum: Kabul edildi
- Tarih: 2026-11-28

## Bağlam

ADR 0005'teki yarı çift yönlü düzende asistan konuşurken müşteri susmak zorundaydı. Gerçek
görüşmede müşteri sözü keser ("bir dakika, paketimi soracaktım"), öksürür, "evet" der; arkada
televizyon, klavye sesi olur ve hoparlörden çıkan asistan sesi mikrofona geri sızar. Hedefler:

- Araya girme tepkisi < 300 ms (müşteri konuşmaya başlar → asistan susar).
- İptal edilen LLM çağrısı gerçekten durur, maliyet yazmaya devam etmez.
- Öksürük, gürültü ve kısa geri bildirim yanıtı iptal etmez.

## Karar

1. **Kademeli araya girme.** Asistan sesi çalınırken 0,2 sn sesli konuşma `pause` gönderir:
   istemci oynatmayı askıya alır (ses kuyruğu korunur). Sonrası konuşmanın uzunluğuna bağlıdır:
   - 0,5 sn'ye (`confirm_s`) ulaşmadan biterse öksürük, tık ya da "hı" sayılır: `resume`.
   - 1,0 sn'yi (`sustained_s`) geçerse içerik beklenmeden `cancel`: tur görevi ve
     `CancelToken` iptal edilir, istemci kuyruğu atar.
   - Arada biterse asistan hemen devam eder (`resume`) ve konuşma arka planda STT ile
     çözülür. "Evet", "tamam", "hı hı" gibi yalnızca geri bildirim sözcüklerinden oluşuyorsa ya
     da boşsa bir şey yapılmaz; değilse `cancel` ve bu konuşma yeni tur olur (STT tekrar
     çalışmaz). STT kısa ses için de ~2,2 sn sürer (Whisper her zaman 30 sn'lik pencereyi
     kodlar); beklemek asistanı her "evet"te 2 sn susturur. Bu süre aralığındaki konuşmalar
     çoğunlukla geri bildirim olduğundan iyimser devam seçildi.

   Hızlı tepki duraklatmadan, yanlış alarma dayanıklılık süre ve içerik kontrolünden gelir;
   ikisi tek eşikle sağlanamaz. İlk ölçümde yalnızca 0,5 sn eşiği vardı ve Piper'ın "Evet."
   sesi (0,5 sn'den uzun) üç denemenin üçünde yanıtı iptal etti.
2. **İptal her katmanda.** `CancelToken` diyalog grafiğinde her düğümden önce kontrol edilir.
   `StreamingLLM` her parçada belirteci kontrol eder ve akışı `finally` içinde kapatır (gerçek
   istemcide HTTP bağlantısı kapanır, sağlayıcı üretmeyi bırakır). İptalden sonra gelen araç
   kararı çalıştırılmaz. Model kilidi iş parçacığı bitene kadar tutulur; yeni tur yarım kalmış
   bir çağrıyla aynı durumu değiştiremez.
3. **Geçmiş duyulanı yansıtır.** Kesilen yanıt, istemcide çalınan süreye göre kısaltılır ve
   sonuna `[müşteri sözünü kesti]` eklenir. LLM, müşterinin duymadığı bilgiyi duymuş saymaz.
4. **Cümle devamı.** Konuşma sonu kararından sonra müşteri asistan sesi başlamadan devam ederse
   tur iptal edilir ve iki parça tek ses olarak yeniden çözülür. Araç çalışmadıysa durum
   anlık görüntüden geri yüklenir. Bu, konuşma sonu eşiğini düşürmenin riskini azaltır.
5. **Yankı kapısı.** Asistan sesi çalarken -45 dBFS altındaki pencereler konuşma sayılmaz.
   Kalıntı yankı bunu aşabilir (ölçümde -30 dB kalıntı yankı 3/3 denemede yanıtı iptal etti),
   bu yüzden kapı uyarlanır: müşteri konuşmuyorken son 1,5 sn mikrofon seviyesinin p90'ı + 8 dB.
   Taban en fazla -30 dBFS'e çıkar; böylece asistan konuşmaya başlarken konuşan müşteri tabanı
   kendi seviyesine çekip susturulamaz. Konuşma sürerken taban sabit kalır. Yankı giderici
   (AEC) olmayan hoparlör kurulumu desteklenmez; istemci kulaklık önerir.
6. **Ayarlar ortam değişkeniyle:** `END_SILENCE_MS` (600), `BARGE_IN_GATE_DBFS` (-45),
   `STT_WITHOUT_TIMESTAMPS` (1).
7. **Gözlem:** `voice_barge_in_seconds` (konuşma başlangıcı → `pause`, sunucuda) ve
   `voice_interruptions_total{outcome=cancel|resume|merge}`; Grafana panosunda gösterilir.

## Sonuçlar

- Ölçüm: `docs/benchmarks.md`, "Aşama 5".
- Duraklatma en az 0,2 sn konuşma bekler; tepki süresinin alt sınırı budur.
- 0,5 sn'den uzun gürültü (ör. uzun öksürük nöbeti) yanıtı iptal edebilir. Konuşma/gürültü
  ayrımı Silero VAD'e bırakılmıştır; gerekirse STT sonucu boş dönen iptal turlarında asistan
  "dinliyorum" yerine kesilen cümleyi tekrarlayabilir (sonraki iş).
- Whisper kısa "Evet"i bazen yanlış duyar (dosya tabanlı ölçümde "Bir bit."). O durumda
  asistan devam ettikten ~2 sn sonra kesilir ve yanlış duyulan metne yanıt verir. Kısa ses için
  hafif bir sınıflandırıcı (ör. geri bildirim sözcükleri için anahtar kelime modeli) sonraki iş.
- Telefon hattı (8 kHz, ağ tarafında AEC) kapsam dışı; eşikler orada yeniden ayarlanmalı.
