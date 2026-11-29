# 0007: Ses iziyle kimlik doğrulama

- Durum: Kabul edildi
- Tarih: 2026-11-29

## Bağlam

Kimlik doğrulama telefon numarası ve doğum tarihiyle yapılıyor (ADR 0002). Plan, isteğe bağlı
olarak müşterinin sesinden doğrulamayı istiyor: kayıtlı müşteri numarasını söylediğinde sesi
tanınsın, tanınmazsa doğum tarihine düşülsün. Kabul kriteri: eşit hata oranı (EER) ölçülüp
raporlanması ve eşiğin gerekçesiyle belgelenmesi.

Kısıtlar: GPU yok; ses izi biyometrik veridir (KVKK md. 6, özel nitelikli kişisel veri) ve
yalnızca açık rızayla işlenebilir; gerçek müşteri sesi kullanılmaz.

## Karar

1. **Model:** WeSpeaker ResNet34-LM (VoxCeleb2 ile eğitilmiş, ONNX, ~6,6 M parametre, 256 boyutlu gömme).
   CPU'da 3 sn ses ~60 ms. Kaldi fbank özellikleri torchaudio bağımlılığı olmasın diye numpy ile
   yazıldı; torchaudio uygulamasıyla en büyük fark 2,7e-4 (ölçüm iş akışında her koşuda
   denetlenir). Alternatifler: SpeechBrain ECAPA (PyTorch gerektirir, imaj ~1 GB büyür),
   pyannote (aynı WeSpeaker modelini PyTorch ile çalıştırır).
2. **Akış (kararları kod verir, LLM değil):**
   - Kimlik aşamasında müşteri yalnızca numarasını söylerse ve konuşma ≥ 1,5 sn ise ağ geçidinin
     çıkardığı ses izi `verify_voice` ile CRM'de karşılaştırılır. Doğum tarihi de söylendiyse
     normal doğrulama yapılır.
   - Görüşme başına tek ses denemesi; başarısızlık kimlik hakkından düşmez, doğum tarihi istenir.
   - Ses izi yoksa da eşleşmezse de yanıt aynıdır: bir numaranın ses izi olup olmadığı sızmaz.
   - Doğum tarihiyle doğrulanan, ses izi olmayan ve en az 3 sn konuştuğu ölçülen müşteriye rıza
     sorulur. Yanıtı `parse_confirmation` yorumlar; yalnızca açık "evet" `enroll_voice`'u açar
     (`voice_consent`, tek kullanımlık). Evet/hayır dışı yanıt rıza yok sayılır ve tur normal
     işlenir. Ses izi, kimlik turlarının konuşma süresiyle ağırlıklı ortalamasıdır.
   - `verify_voice` ve `enroll_voice` yalnızca sistem araçlarıdır: LLM'e gösterilmez, LLM
     çağırırsa izin kontrolü reddeder (`change_package` ile aynı desen).
3. **Veri:** Ham ses saklanmaz ve diyalog katmanına gelmez; yalnızca gömme. Karşılaştırma CRM
   içinde yapılır, kayıtlı ses izi CRM dışına çıkmaz. Ses izi araç günlüğüne yazılmaz
   (`<ses izi, 256 boyut>`), oturum deposuna (Redis) yazılmaz. Rıza zamanı saklanır; CRM'de
   silme ucu vardır (rızanın geri alınması). Model adı ses iziyle saklanır; model değişirse
   eski ses izleri eşleşmez (yeniden kayıt gerekir).
4. **Eşik: kosinüs 0,50.** LibriSpeech test-clean üzerinde (40 konuşmacı) görüşmeye en yakın
   koşulda (ses izi 5 sn, test 3 sn) EER %1,25, EER eşiği 0,35; FAR %0,1 için eşik 0,47 ve FRR
   %1,7. Yanlış kabul (başkasının faturasını görmek, paket değiştirmek) yanlış retten (doğum
   tarihine düşmek, bir tur fazla) çok daha pahalı olduğundan eşik FAR %0,1 noktasının biraz
   üstünde, yuvarlak 0,50 seçildi: bu koşulda FAR %0,02 (9360'ta 2), FRR %1,7 (240'ta 4).
   Seçilen eşikteki FAR/FRR her ölçümde raporlanır
   (`docs/benchmarks.md`). `VOICE_THRESHOLD` ile değiştirilebilir.

## Sonuçlar

- Kayıtlı müşteri numarasını söyleyip doğrulanır; doğum tarihini söylemesine gerek kalmaz.
  Tanınmazsa akış eskisi gibi devam eder.
- **Ölçüm sınırlaması:** Türkçe, konuşmacı etiketli ve açık erişimli bir set bulunamadı;
  LibriSpeech İngilizce, temiz ve okunmuş konuşmadır. Telefon/tarayıcı mikrofonu, gürültü ve
  Türkçe konuşmada FRR'nin daha yüksek olması beklenir. 240 hedef denemesiyle FAR %0,1 tahmini
  istatistiksel olarak zayıftır (~9 sahtekâr skoru). Gerçek kullanımdan önce açık rızalı
  Türkçe kayıtlarla yeniden ölçülmeli.
- **Sahtecilik:** Kayıttan çalma ve ses klonlama bu modele karşı korunmaz (canlılık tespiti
  yok). Bu yüzden ses yalnızca bir kolaylıktır: Aşama 7'de paket değişikliği gibi geri
  alınamayan işlemler için doğum tarihiyle ek doğrulama (step-up) önerilir (ADR 0008 ile uygulandı).
- Ses izi çıkarımı yalnızca kimlik turlarında çalışır (~60 ms) ve tur gecikmesine eklenir.
- `SPEAKER_VERIFICATION=0` ile tamamen kapatılabilir; model indirilmez.
