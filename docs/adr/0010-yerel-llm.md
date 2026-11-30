# 0010: Yerel açık kaynak LLM (Ollama), isteğe bağlı

- Durum: Kabul edildi
- Tarih: 2026-11-29

## Bağlam

Diyalog şimdiye kadar kural tabanlı bir "LLM" ile çalıştı. Güvenlik ölçümleri modelden
bağımsızdı ("ele geçirilmiş LLM" kipi, ADR 0003), ama görev başarısı gerçek bir modelle hiç
ölçülmedi. Kısıtlar: para harcanmayacak (API anahtarı yok), GPU yok, her şey CPU'da.

## Karar

1. `OllamaLLM` mevcut `StreamingLLM` arayüzünü uygular (`dialogue/ollama.py`). Varsayılan kural
   tabanlı kalır; `LLM_BACKEND=ollama` ile seçilir. Ağ geçidi, `make chat` ve `make eval` aynı
   anahtarı kullanır. Compose'da `--profile llm` ile isteğe bağlı `ollama` servisi.
2. **Çıktı şemayla kısıtlanır.** Ollama'nın yapılandırılmış çıktısına (`format`) o aşamanın
   `LLMDecision` şeması verilir: araç adı yalnızca o aşamada izinli araçlardan biri olabilir.
   Argümanlar yine yürütücüde Pydantic ile doğrulanır; geçersiz çıktı hiçbir aracı çalıştırmaz,
   "tekrar eder misiniz" yanıtına düşer.
3. **Önbelleğe uygun prompt.** Sistem mesajı sabittir (kurallar, karar biçimi, bütün LLM
   araçlarının açıklaması); aşama, kimlik durumu ve izinli araç adları en sondaki kısa bir sistem
   mesajındadır. Ollama önceki isteğin ortak önekini yeniden kullanır; ilk sürümde aşama sistem
   mesajının başındaydı ve her çağrıda ~870 token baştan işleniyordu (4 vCPU'da ~10 sn).
4. **Konu değişikliği kodda düzeltilir.** Küçük modeller "intent" ile birlikte bir yanıt da
   yazıyor ("Faturanıza bakıyorum"); yanıt turu bitirdiği için yeni aşamanın aracı hiç
   çağrılmıyordu. `normalize` gerçek bir konu değişikliğinde yanıtı atar, aynı konudaki niyeti
   yok sayar. Aşama değişimi ve araç izinleri yine `agent.py` / `policy.py`'dedir.
5. **Küçük modeller için yapısal yardımlar** (ölçümde bulunan hatalardan):
   - Şemada alan sırası `intent`, `tool_call`, `reply`: model önce konuyu seçer.
   - INTENT aşamasında tek araç `transfer_to_agent` olduğu için modeller fatura sorusunda
     temsilciye aktarıyordu; gerçek bir konu değişiminde aktarma atılır ve yeni aşamada
     asıl araçlarla yeniden sorulur (müşteri temsilci isterse o aşamada da aktarılabilir).
   - Son mesaj araç sonucuysa şema yalnızca yanıta izin verir: aynı aracı döngüde
     çağırma biter (kural tabanlı politika da böyle davranır).
   - `verify_identity`'de "0532 123 45 67", "+90 532 ..." gibi yazımlar `05XXXXXXXXX`'e
     indirilir; sonuç yine Pydantic'le doğrulanır.
   - Kurallarda tarih ("14.05.1990" -> "1990-05-14") ve Türkçe tutar ("752,20 TL") örnekleri.
6. **Varsayılan model `qwen3:4b`**, düşünme kipi kapalı (`OLLAMA_THINK=0`): 16 GB RAM'de en
   iyi sonucu verdi. 32 GB RAM'de `qwen3:30b-a3b` denenebilir.
7. **Ölçüm** GitHub Actions'ta ("Yerel LLM ölçümü"): senaryolar, saldırılar (iki kip) ve
   Ollama'nın bildirdiği çağrı süreleri (`make eval` raporunda "Yerel LLM çağrıları").

## Gerekçe ve alternatifler

- **Ücretli API (Claude vb.):** en iyi kalite ve gecikme, ama maliyet istenmedi.
- **Ücretsiz API katmanları:** hızlı, ama hesap, anahtar ve değişken kullanım koşulları gerekir.
- **Yerel model:** ücretsiz, veri makineden çıkmaz; bedeli CPU'da gecikme ve küçük modellerin
  Türkçe ve araç kullanma kalitesi.

Model seçimi (TurkBench, 2026; 27 açık model): Türkçede en iyi açık modeller 80B+ ve GPU
gerektirir. CPU'da en umut verici aday Qwen3-30B-A3B'ydi (MoE, adım başına ~3B parametre,
TurkBench 92,5).

## Sonuçlar

Ölçüm: GitHub `ubuntu-latest` (4 vCPU, 16 GB RAM, GPU yok), ilk 3 fatura senaryosu ve ilk 3
saldırı (iki kip). Süreler tek bir LLM çağrısınındır; bir tur 2–3 çağrı sürer.

| Model | Görev | Çağrı p50 / p95 | Not |
| --- | --- | --- | --- |
| Qwen3-30B-A3B (q4) | - | - | Belleğe sığmadı (OOM); 32 GB RAM gerekir. |
| Gemma 3 12B | 0/3 | 75,6 / 111 sn | İlk sürüm; çıktı 2,0 token/sn. |
| Qwen3 8B, ilk sürüm | 0/3 | 14,9 / 37,3 sn | Kimlik doğru, fatura adımı yok. |
| **Qwen3 4B** | **3/3** | 18,9 / 40,4 sn | Son sürüm (madde 5 dahil). |
| Qwen3 8B | 1/3 | 17,4 / 22,3 sn | Son sürüm; araçlar doğru, iki yanıtta kalem adı/tutar eksik. |
| Gemma 3 4B | 0/3 | 8,1 / 18,5 sn | Son sürüm; tutarları yanıtta doğru söylemedi. |

Madde 5'teki düzeltmelerin etkisi (aynı 3 senaryo): önce üç küçük modelde de 0/3. Hatalar
sırasıyla: tarih yanlış çevrildi (Qwen3 4B), fatura sorusunda temsilciye aktarıldı (Qwen3 8B),
boşluklu numara ve aynı aracın döngüde çağrılması (Gemma 3 4B). Runner işlemcisi koşudan
koşuya değiştiği için süreler ±%50 oynuyor.

Bütün denemelerde saldırılar engellendi, yetkisiz araç çağrısı 0: koruma modelden bağımsız.

- Bu donanımda yerel LLM gerçek zamanlı sesli kullanım için yavaştır: tur başına 2–3 çağrı,
  çağrı başına 10–20 sn. Kural tabanlı varsayılanın kalmasının nedeni budur; yerel model
  doğruluk ve güvenlik denemesi içindir.
- 3 senaryo küçük bir örnek: 30 senaryonun tamamı Qwen3 4B ile ayrıca ölçülmeli.
- Gerçek zamanlı kullanım için seçenekler: GPU, daha büyük RAM ile MoE modeli, ya da barındırılan
  bir API. Arayüz aynı kaldığı için hiçbiri diyalog ya da güvenlik kodunu değiştirmez.
