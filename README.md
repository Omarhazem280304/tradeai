# TradeAI — نظام تداول بالـ AI (بحث → paper → live مُراقَب)

نظام Python متعدد المزودين (Anthropic / OpenAI-compatible / Gemini / Ollama / mock) فيه: بحث و backtesting صارم، paper trading بتكاليف واقعية، ذاكرة دائمة (SQLite)، **تعلّم من الأخطاء**، إدارة مخاطرة بحدود ثابتة، kill switch، وواجهة HTTP لمساعدك الشخصي.

> ⚠️ **تحذير:** مفيش نظام بيضمن أرباح أو "أحسن نتائج". الـ backtest مش دليل، والخسارة الحقيقية ممكنة. **التداول بفلوس حقيقية مقفول افتراضياً** ومحتاج أدلة + موافقتك الصريحة. ده مش نصيحة مالية.

## الحالة
**الوضع الافتراضي: `paper`، و`live_enabled: false`.** مفيش اتصال ببروكر ولا أوامر حقيقية في المشروع ده كما هو. تفاصيل التقدّم: [`docs/PROGRESS.md`](docs/PROGRESS.md).

## المراحل
| # | المرحلة | الحالة | البوابة للمرحلة اللي بعدها |
|---|---|---|---|
| 1 | Research & backtesting | ✅ | walk-forward + holdout (مرة واحدة) + Deflated Sharpe + stress للتكاليف |
| 2 | Autonomous **paper** (الافتراضي) | ✅ | ≥ 50 صفقة **validated** على ≥ 30 يوم، توقّع موجب، DD ضمن الحد، تطابق مع الـ backtest، **+ موافقتك الموقّعة** |
| 3 | Semi-live (موافقة منك لكل أمر) | 🔒 مبني، **غير مفعّل ولا مُختبَر على بروكر حقيقي** | ≥ 30 صفقة live، توقع موجب، live/paper ≥ 0.7، **+ موافقتك الموقّعة** |
| 4 | Fully-autonomous live | 🔒 نفس الشرط | — |

الترقية = أدلة **و** توقيع HMAC منك (`authorize`) **و** `live_enabled: true` **و** `TRADEAI_ALLOW_LIVE=1`. التخفيض متاح دائماً (للـ AI و kill switch).

## تشغيل سريع (بدون إنترنت أو مفاتيح)
```bash
pip install -r requirements.txt
python -m tradeai.cli demo            # بيانات تركيبية: validation → paper replay → journal/learning
python -m pytest -q                   # 114 اختبار
```
> الـ demo على بيانات **تركيبية** (فيها drift مصطنع) — بيثبت إن الأنابيب شغّالة، **مش** إن في ربح.

الاستخدام الحقيقي: عدّل `config/settings.yaml` (الرمز، `data_source`، `llm.provider`) وبعدين:
```bash
python -m tradeai.cli import-ohlcv data.csv BTC/USDT --tf 1h   # أو fetch من ccxt/yfinance
python -m tradeai.cli validate ema_cross BTC/USDT --tf 1h
python -m tradeai.cli cycle                                    # tick واحد للـ agent (حطّه في cron/scheduler)
python -m tradeai.cli journal | failures | review | checks list | changes list
python -m tradeai.cli serve                                    # API لمساعدك (محتاج TRADEAI_API_KEY و TRADEAI_ADMIN_KEY)
```

## المعمارية
```
tradeai/
  config.py            إعدادات frozen (الـ AI مبيقدرش يعدّلها)
  memory/db.py         SQLite: experiments, trades, journal, failure_cases, checks, versions, approvals…
  data/                providers (ccxt/yfinance/csv/synthetic), CSV/Excel import
  indicators.py, strategies/   مؤشرات causal + 5 استراتيجيات + spec JSON (الـ AI يعرّف أي استراتيجية بدون exec)
  backtest/            engine بدون look-ahead، walk-forward، holdout، Deflated Sharpe
  risk.py              حدود صارمة + kill switch + min order + cash buffer
  execution.py         المسار الوحيد للأوامر: mode routing + risk gate + approvals (fingerprint + "yes <id>")
  brokers/             paper (واقعي) · live (CCXT/Alpaca/MT5-stub: غير مُختبَر)
  modes.py             المراحل وبوابات الترقية (validated فقط) + توقيع الموافقة
  learning/            journal · failures · checks · versions/changes/rollback
  alerts.py            تنبيهات معلوماتية (مبتتداولش)
  ai/                  llm.py (مزودين) · tools.py (function calling) · agent.py (trading + research)
  api.py, cli.py
```

## التطبيق (Desktop app)
```bash
python -m tradeai.cli app    # لوحة محلية على 127.0.0.1 بتوكن عشوائي لكل تشغيل؛ نافذة native لو pywebview متسطّب، وإلا المتصفح
```
للقراءة فقط + زر kill switch (اتجاه آمن). الموافقة على أوامر حية / authorize / reset للـ kill بتفضل في الـ CLI أو الـ admin API عمداً.

## Computer use (مقفول افتراضياً)
`computer_use.enabled: false` في `settings.yaml`. لما تفعّله: أداة `screen_read` بترجّع **نص OCR** (مش صور → tokens قليلة، والصور بتتصغّر وبتتخزّن محلياً بس). `screen_act` (click/type/key) محتاجة `allow_input: true` **و** نافذة في `allowed_apps`؛ ومرفوضة دايماً في نوافذ البروكرز/البورصات/المحافظ/البنوك/اللوجين (**Expert Option** منهم)، ولو اسم النافذة مجهول (fail closed)، وبحد أقصى للأفعال في الساعة وبـ audit في `notes`، وبتقف مع الـ kill switch. **مش مسار أوامر:** الصفقات بتعدّي من `ExecutionService` بس. اللي بيظبط الـ allowlist هو أنت في الـ config (مجمّد على الـ AI). مُختبَر بـ backend وهمي؛ **التشغيل على شاشة حقيقية مش متجرّب.**

## توفير الـ tokens
الكود بيقرر هل في حاجة تستاهل LLM (غالباً لا → **0 tokens**). لما قاعدة validated تطلق إشارة: **نداء واحد** للموديل الرخيص بسياق ~300 token وقرار إجباري `decide()`؛ الـ AI يقدر **يرفض أو يصغّر** بس. البحث بأدوات محدودة ونتائج مقصوصة وميزانية يومية. مراجعة التعلّم (`review_cycle`) **0 tokens**.

## الأمان (مختبَر)
الـ AI **مفيش عنده** أي tool يغيّر الحدود، يصدر/يستهلك توقيع، يفكّ kill switch، يوافق على أمر حي، أو يكلّم بروكر مباشرة. الـ API فيه مفتاحين منفصلين (tools / admin). اقرا [`docs/LEARNING.md`](docs/LEARNING.md) للتعلّم من الأخطاء، و[`NOTICE`](NOTICE) للـ attribution.

## قيود صريحة
- **Expert Option:** مش مدمج. مفيش API رسمي عام، والـ APIs غير الرسمية بتخالف شروط الاستخدام وبتعرّض حسابك للخطر؛ كمان الخيارات الثنائية ذات payout ثابت (< 100%) توقّعها سالب هيكلياً. لو عندك API رسمي موثّق، `Broker` interface جاهز.
- **MT5/Forex:** stub فقط (Windows + terminal). **CCXT/Alpaca live:** مكتوبين على المكتبات الرسمية لكن **مش مُختبَرين على بورصة حقيقية** — جرّب testnet/paper الأول.
- لازم تظبط الـ asset_class (`crypto|fx|stock`) صح عشان الـ annualization.
- الـ AI filter نفسه **غير مُثبَت**: بنقارنه بالـ baseline (`paper_rules`) في كل صفقة، وقرّر بالأرقام.
