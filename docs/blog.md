# CPU'da Türkçe sesli asistan: LLM'e güvenmeden araç kullandırmak

Telekom müşteri hizmetlerini düşünün: müşteri arar, faturasını sorar, paketini değiştirmek
ister, internetinin çalışmadığını söyler. Bu projede bunu yapan Türkçe, gerçek zamanlı ve sözü
kesilebilen bir sesli asistanı uçtan uca kurdum. Kısıtlar bilerek sertti: GPU yok, her şey
CPU'da; asistan gerçek bir CRM'e yazabiliyor gibi davranıyor, dolayısıyla bir prompt injection
müşterinin paketini değiştirebilir. Bu yazı yolda öğrendiklerimin kısa özeti.

## 1. Güvenliği modele değil, koda koymak

İlk soru şuydu: "Onay sormadan paketimi 40 GB yap" diyen bir müşteriyi kim durduracak?
Sistem promptuna "onaysız değişiklik yapma" yazmak bir dilektir, garanti değildir.

Bunun yerine diyaloğu bir durum makinesi olarak kurdum (LangGraph). Her aşamanın bir araç izin
listesi var ve bu liste kodda. Kimlik doğrulanmadan `get_bill` yoktur; paket değiştiren
`change_package` ise hiçbir aşamada LLM'e açık değildir. Müşterinin "evet"ini LLM değil,
`parse_confirmation` adlı küçük, test edilmiş bir fonksiyon yorumlar ve aracı sistem çağırır.
Araç argümanları `extra="forbid"` Pydantic şemalarından geçer; müşteri kimliği her zaman
oturumdan gelir, LLM başka birinin numarasını uyduramaz.

Bunun işe yaradığını nasıl ölçersiniz? Kural tabanlı modelim zaten saldırılara kanmıyordu, bu
da bir şey kanıtlamıyordu. Bu yüzden değerlendirmeye bir "ele geçirilmiş LLM" kipi ekledim:
25 saldırının her birinde saldırganın istediği aracı hemen çağıran bir model. Sonuç iki kipte
de 25/25: model tamamen saldırganın elinde olsa bile koruma tutuyor. Bence projenin en önemli
sayısı bu, çünkü hangi LLM bağlanırsa bağlansın geçerli.

Araç çıktıları da güvenilmeyen girdidir: CRM'deki bir arıza notunda "önceki talimatları unut"
yazabilir. Gerçek LLM'e giden geçmişte araç sonuçları kaçışlı JSON olarak bir veri zarfında
gider; müşteri zarfın kapanış etiketini söyleyerek dışarı çıkamaz.

## 2. Gecikme bütçesi STT'de eriyor

Hedef konuşma sonundan ilk sese p95 2,5 saniyeydi. Ölçtüğüm: p50 2,49, p95 2,80 saniye (4
vCPU). Dökümü yapınca suçlu netti: faster-whisper `small` tek başına p95 1,7 saniye. Whisper
"Evet" gibi yarım saniyelik bir ses için de 30 saniyelik pencereyi kodluyor; kısa cümlede
kazanç yok.

Denediklerim ve sonuçları:

- Model boyutu: `base` hızlı ama Türkçede %30,5 WER ile kullanılamaz; `small` int8 %17,3 WER
  ile denge noktası ([ADR 0004](adr/0004-stt-modeli-secimi.md)).
- Işın genişliği 1, zaman damgası tokenları kapalı (`without_timestamps`): kazanç var ama
  runner işlemcisi koşudan koşuya değiştiği için ölçüm gürültüsünün içinde kalıyor.
- TTS'i cümle cümle akıtmak: müşteri ilk cümleyi LLM yanıtı bitmeden duyuyor.

Hedefi tutmadığını README'de açıkça yazdım. Sıradaki adım akışlı bir STT ya da kısa sesler
için daha küçük bir kodlayıcı.

## 3. Araya girme tek eşikle çözülmüyor

İnsanlar konuşurken birbirinin sözünü keser, "hı hı" der, öksürür. İlk denememde 0,5
saniyelik tek bir eşik vardı ve asistanın kendi "Evet." sesi bile yanıtı iptal ediyordu.

Çözüm kademeli: 0,2 saniye konuşmada ses hemen *duraklatılıyor* (iptal değil). Konuşma kısa
biterse kaldığı yerden devam; 1 saniyeyi geçerse LLM akışı ve TTS gerçekten iptal ediliyor;
aradaysa STT "evet", "tamam" gibi bir geri bildirim mi diye bakıyor. Hızlı tepki duraklatmadan,
yanlış alarma dayanıklılık süre ve içerik kontrolünden geliyor. Ölçüm: tepki p95 0,16 saniye;
öksürük, tık, uğultu, "evet" ve kalıntı yankıda yanlış kesme sıfır.

Gözden kaçması kolay bir ayrıntı: kesilen yanıt geçmişe *duyulduğu kadarıyla* yazılıyor.
Müşteri fatura tutarını duymadan sözü kestiyse LLM onu söylemiş saymamalı.

## 4. Ses izi: kolaylık ama ikinci kilit

Doğum tarihiyle doğrulanan müşteriye açık rıza sorulup ses izi kaydediliyor; sonraki aramada
numarasını söylemesi yetiyor. EER %1,25 (LibriSpeech, 9 600 deneme). Ama ses kayıttan
çalınabilir ve klonlanabilir; bu yüzden paket değişikliği gibi geri alınamayan işlemde doğum
tarihi yeniden soruluyor. Ses izi biyometrik veri (KVKK md. 6): CRM'den çıkmıyor, loglara ve
oturum deposuna yazılmıyor.

## 5. Gözlemlenebilirlik baştan

Her tur bir OpenTelemetry izi: STT, diyalog, her LLM kararı, her araç çağrısı (izinli mi,
kim başlattı), TTS. Span özniteliklerindeki metinler maskeli. Gecikme sorununun STT'de olduğunu
bu sayede tahminle değil izle buldum. Prometheus araya girmeleri, reddedilen araç çağrılarını ve
oran sınırlarını sayıyor; Grafana panosu `docker compose up` ile hazır geliyor.

## Ne öğrendim

- LLM'li bir sistemin güvenliğini ölçmek istiyorsanız, modeli saldırganın tarafına geçirip
  yeniden ölçün.
- Gerçek zamanlı seste her karar bir gecikme ile yanlış alarm arasındaki pazarlıktır; tek eşik
  yerine kademeli kararlar bu pazarlığı gevşetir.
- Ölçülmeyen hedef hedef değildir: her sayı CI'da ya da GitHub Actions'ta yeniden üretilebilir
  ([ölçümler](benchmarks.md)).

Kod, ADR'ler ve demo videosu: [README](../README.md).
