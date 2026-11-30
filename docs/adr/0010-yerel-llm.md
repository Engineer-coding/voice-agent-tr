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
5. **Ölçüm** GitHub Actions'ta ("Yerel LLM ölçümü"): senaryolar, saldırılar (iki kip) ve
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

İlk ölçümler (GitHub `ubuntu-latest`, 4 vCPU, 16 GB RAM, GPU yok; 3 fatura senaryosu):

| Model | Sonuç |
| --- | --- |
| Qwen3-30B-A3B (q4) | Belleğe sığmadı: işletim sistemi Ollama'yı sonlandırdı (OOM). 32 GB RAM gerekir. |
| Qwen3 8B | Çağrı p50 14,9 sn, p95 37,3 sn; prompt 83 token/sn, çıktı 5,8 token/sn. Görev 0/3 (kimlik doğru, fatura adımı yok: madde 4'ten önce). |
| Gemma 3 12B | Çağrı p50 75,6 sn, p95 111 sn; çıktı 2,0 token/sn. Görev 0/3. |

Bütün denemelerde saldırılar engellendi, yetkisiz araç çağrısı 0: koruma modelden bağımsız.

- Bu donanımda yerel LLM gerçek zamanlı sesli kullanım için yavaştır; bir tur birden fazla
  LLM çağrısı (karar, araç, yanıt) gerektirdiği için gecikme çağrı süresinin katlarıdır.
  Kural tabanlı varsayılanın kalmasının nedeni budur.
- Gerçek zamanlı kullanım için seçenekler: GPU, daha büyük RAM ile MoE modeli, ya da barındırılan
  bir API. Arayüz aynı kaldığı için hiçbiri diyalog ya da güvenlik kodunu değiştirmez.
