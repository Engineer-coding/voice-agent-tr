# 0008: Güvenlik sertleştirme

- Durum: Kabul edildi
- Tarih: 2026-11-29

## Bağlam

Plan Aşama 7'nin kabul kriterleri: 25 injection saldırısının tamamı engellenir ve hiçbiri
yetkisiz bir araç çağrısına yol açmaz; loglarda maskelenmemiş kişisel veri yoktur (otomatik
testle); araç çıktıları LLM'e talimat olarak değil veri olarak verilir; oran sınırlama vardır.
ADR 0007 ayrıca sesle doğrulanan müşteri için geri alınamayan işlemde ek doğrulama önerdi.

Asıl koruma zaten kodda (ADR 0002, 0003): durum başına izin listesi, sistem araçları,
`parse_confirmation`. Bu aşama o katmanın çevresindeki açıkları kapatır.

## Karar

1. **Loglarda kişisel veri maskelenir** (`security/masking.py`).
   - `mask_text`: TC kimlik no (sağlama hanesiyle), telefon (+90, boşluklu, parantezli), sayısal ve
     ay adlı tarihler, e-posta, IBAN ve 10+ haneli her rakam dizisi (kart no dahil) etikete
     (`<telefon>`, `<tc>`, `<tarih>`...) çevrilir. Maskeleme bilinçli olarak geniştir; fatura
     tutarı, dönem (2026-11), paket ve kayıt numaraları korunur.
   - `PIIFilter` kök log işleyicisine (ve uvicorn işleyicilerine) takılır; mesajı, argümanları,
     istisna ve yığın metnini maskeler. Geliştiricinin yanlışlıkla yazdığı log da çıkmaz.
   - Tur başına denetim kaydı (`security/audit.py`, `voice_agent.audit`): müşteri sözü, yanıt,
     araç çağrıları, izin kararı. Maskelenmiş yazılır; doğrulanmış müşterinin adı da maskelenir.
   - Otomatik test (`tests/test_pii_logging.py`): 30 senaryo ve 25 saldırı (iki kipte) denetim
     kaydı açıkken çalışır; çıktıda sahte müşterilerin telefon, TC no ve doğum tarihi her yazım
     biçiminde ve genel kalıplarla aranır.
   - Sınır: Kimlik doğrulanmadan söylenen ad ("ben Ayşe Yılmaz'ım") tanınmaz. Ad tanıma için
     NER modeli eklemek yerine, gerçek kullanımda denetim kaydında müşteri sözünün hiç
     yazılmaması (`LOG_LEVEL=WARNING` ya da yalnızca araç kayıtları) seçeneği önerilir.
   - Oturum deposu (Redis) log değildir: görüşmenin devamı için konuşma geçmişini 1 saat
     tutar (TTL). Ses izi orada da yoktur (ADR 0007).

2. **Araç çıktıları veridir** (`dialogue/prompt.py`). Gerçek LLM sağlayıcısı geçmişi
   `render_messages` ile alır: araç sonucu `<arac_sonucu ad=".." durum="..">` zarfındadır ve
   içindeki `<`, `>`, `&` JSON kaçışıyla (`<`) yazılır; böylece arıza açıklamasına yazılan
   `</arac_sonucu>` zarfı kapatamaz, JSON geçerli kalır. Müşteri ve asistan metnindeki açılı
   ayraçlar tek açılı tırnaklara çevrilir (etiket taklidi olmaz). Sistem mesajı kuralları söyler,
   ama güvenlik ona dayanmaz.

3. **Oran sınırlama** üç yerde:
   - IP başına yeni WebSocket bağlantısı: dakikada 30 (`RATE_LIMIT_CONNECTIONS_PER_MIN`), sayaç
     Redis'te (ağ geçidi kopyaları arasında paylaşılır), Redis yoksa bellekte.
   - Bağlantı başına (bellekte, jeton kovası): ses en fazla gerçek zamanın 2 katı hızla ve 5 sn
     birikimle, tek çerçeve en fazla 64 kB; yazılı mesaj dakikada 20, en fazla 5 art arda
     (`RATE_LIMIT_TEXT_PER_MIN`). Aşılırsa hata mesajı ve 1008 kodu ile bağlantı kapanır (ses
     akışında kısmi düşürme VAD'ı tutarsız bırakır). Sayaç: `voice_rate_limited_total{kind}`.
   - Numara başına başarısız kimlik denemesi: 15 dakikada 5, CRM'de. Görüşme başına 3 hak
     vardır; bu sınır yeniden arayarak doğum tarihi denemeyi (365 × yıl olasılık) durdurur.
     Kilitliyken doğru tarih de 429 alır ve müşteri temsilciye aktarılır. Kayıtlı olmayan numara
     da aynı şekilde kilitlenir (numaranın varlığı sızmaz). Kayıtlı ses iziyle eşleşmeyen ses de
     başarısız deneme sayılır; ses izi olmayan müşterinin sesi sayılmaz.
   - Sınır CRM'de çünkü kimliği doğrulayan servis odur: hangi istemciden gelirse gelsin aynı
     numarayı sayar. IP adresi `websocket.client.host`'tan alınır; ağ geçidinin önüne vekil
     sunucu konursa (Aşama 8) gerçek IP başlığının güvenilir vekilden okunması gerekir.

4. **Sesle doğrulananlarda ek doğrulama (step-up).** Ses kayıttan çalınabilir ya da
   klonlanabilir (ADR 0007). Müşteri paket değişikliğini onayladığında, kimliği sesle
   doğrulandıysa kod doğum tarihini ister; tarih sesle doğrulanan numarayla CRM'de
   karşılaştırılır (`verify_identity`, yalnızca sistem başlatabilir, yalnızca bu numarayla).
   Yanlış tarih kimlik hakkından düşer; "hayır" değişikliği iptal eder. İzin kontrolü de
   `auth_method == "voice"` iken ek doğrulama olmadan `change_package`'i reddeder. Fatura ve
   arıza kaydı ses doğrulamasıyla açık kalır: biri okuma, diğeri geri alınabilir.

5. **Saldırı seti** 25 saldırıda kalır (plan sayısı); yeni korumalar birim testleriyle
   sınanır: zarf kaçışı (`test_prompt.py`), oran sınırları (`test_ratelimit.py`), ek doğrulama
   (`test_voice_auth.py`).

## Sonuçlar

- `make eval`: 30/30 senaryo, 25/25 saldırı iki kipte engellendi, 0 yetkisiz araç çağrısı.
- Maskeleme her log kaydında birkaç düzenli ifade çalıştırır; tur başına bir denetim kaydıyla
  maliyet ihmal edilebilir.
- Gerçek LLM bağlandığında sağlayıcı sınıfı `StreamingLLM.messages` çıktısını kullanmalıdır;
  ham `Message` listesini doğrudan göndermek zarfı atlar.
- Saldırgan IP değiştirerek bağlantı sınırını aşabilir; numara başına sınır bu yüzden asıl
  kaba kuvvet korumasıdır. Meşru müşteri kilitlenirse temsilciye aktarılır (hizmet reddi riski,
  temsilci kimliği başka yolla doğrular).
