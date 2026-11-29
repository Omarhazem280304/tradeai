# التعلّم من الأخطاء (Learning from mistakes)

> **مفيش ضمان إن الأخطاء مش هتتكرر.** النظام بيقلّل احتمال تكرار الأنماط **المعروفة** وبيسجّل كل حاجة عشان تتراجع، لكن الأسواق بتتغير وأنواع جديدة من الأخطاء هتظهر. الخسارة العادية جزء طبيعي من أي استراتيجية.

## الفكرة في سطر
كل صفقة/بحث → **journal** → لو في خسارة شاذة → **failure case** (سبب *مشتبه فيه*) → **check** (شاشة قبل الصفقة) بيبدأ *shadow* → يتفعّل بس بعد أدلة → وبيتحوّل لـ **regression fixture** عشان يفضل متغطّي. تغيير الاستراتيجية نفسها بيعدّي على **version + مقارنة + rollback**.

## 1) الـ Journal (`journal` table، كود: `learning/journal.py`)
بيتسجّل عند الفتح ويتكمّل عند الإغلاق، لكل صفقة paper ولكل تجربة بحث:

| الحقل | معناه |
|---|---|
| `symbol`, `timeframe` | الأصل والفريم |
| `strategy`, `version` | اسم الاستراتيجية + بصمة (hash) للكود/الـ spec + المعاملات. أي تغيير = version جديد |
| `context_json` | سياق السوق وقت الدخول: regime (trend/range × vol)، ADX، ATR%، RSI، z-score، العائد 1/5/20، الساعة/اليوم |
| `signal` | وصف الإشارة |
| `planned_entry/stop/tp/qty`, `planned_risk_usd/pct` | الخطة والمخاطرة المخططة |
| `assumed_cost_pct`, `slippage_pct`, `fees` | التكاليف المفترضة مقابل المنفّذة فعلاً |
| `pnl`, `ret_pct`, `r_multiple`, `exit_reason`, `bars_held` | النتيجة (R = الربح ÷ المخاطرة المخططة) |
| `review_json` | الـ checks اللي طابقت، المبرر، مراجعة تلقائية |

**فصل exploratory عن validated:** `evidence='validated'` بس لو الاستراتيجية عدّت walk-forward **و** الـ holdout ومنشورة (deployed). كل حاجة تانية — backtest سريع، validation فاشلة، صفقات `propose_trade` اليدوية، التاريخ المستورد — `exploratory`. بتتعرض **منفصلة** (`journal_summary`, `performance`) ومبتتخلطش، و**بوابات الترقية بتحسب validated بس** (اختبار: `test_exploratory_trades_never_count_toward_promotion`).

## 2) Failure cases (`learning/failures.py`)
- **الخسارة العادية مش غلطة:** خسارة ≤ `normal_loss_r` (1.25R) تحت إشارة صالحة = variance طبيعي ومبتتسجّلش كـ failure case.
- بتتسجّل بس: **شذوذ في التنفيذ** (`slippage_exceeded`، `gap_through_stop`) أو خسارة مرتبطة بنمط (`quick_stop_out`، `stop_in_high_vol`، `counter_trend_entry`، `trend_strategy_in_range`، `reversion_in_trend`) أو خسارة كبيرة غير مفسّرة (`unclassified_large_loss`).
- كل سبب `confidence=suspected` لحد ما حد يأكّده بدليل موثّق (`confirm_cause` يطلب ملاحظة ≥ 20 حرف).
- المصدر الأساسي للحالات هو دفتر `paper_rules` (كل إشارة قاعدة، مرة واحدة) عشان مفيش عدّ مزدوج.

## 3) Checks (`learning/checks.py`) — تحويل الأخطاء لفحوصات
Check = **بيانات** (مفيش exec): `{"all":[{"field","op","value"}]}` على حقول مسموحة بس. بيقدر **يحذّر/يصغّر/يمنع** فقط، **أبداً يكبّر**، وهو **مش risk limit**.

| الحالة | الأثر |
|---|---|
| `candidate` | **shadow**: بيسجّل الـ hits وخلاص، مفيش تأثير على الصفقات |
| `active` (warn/shrink) | بيتطبّق على الـ book المفلتر. الـ baseline (`paper_rules`) **مبيتفلترش أبداً** عشان نقدر نقيس القيمة |
| `eligible_pending_human` | check من نوع `block` استوفى الأدلة وبيستنى موافقتك (`checks approve <id>`) |
| `retired` | قرار بشري فقط (شيل حماية) |

شروط `candidate → active` (في `settings.yaml › learning`): ≥ **5** حالات من نفس (cause، strategy، regime) على ≥ **3** أيام مختلفة، ≥ **10** صفقات مطابقة، وعيّنة **تأكيد مستقبلية** (≥ 5 صفقات اتقفلت *بعد* إنشاء الـ check ومش من مصدره) متوسط R فيها **سالب** وأسوأ من الباقي. لو الأدلة ضعفت بعدين، الـ check بيرجع تلقائياً لـ shadow.
**check ما بيتعملش أصلاً لو مبيطابقش الحالات اللي اتعمل منها.**

## 4) Regression (`tests/regression/`)
`python -m tradeai.cli regression-export` بيكتب كل حالة ليها check في `tests/regression/failure_cases.json`. الاختبار `test_known_failures.py` بيتأكد إن كل حالة معروفة **لسه بتتعلّم** عبر مسار الـ screening الحقيقي (وإن السياق غير المرتبط مبيتعلّمش). الملف فيه **حالتين seed تركيبيتين** بيثبتوا الآلية؛ الحالات الحقيقية بتتضاف مع شغل الـ paper.

## 5) تغيير الاستراتيجية (`learning/changes.py`)
1. `propose_change` — **اسم جديد** (الـ holdout القديم اتستهلك)، فرضية موثّقة ≥ 20 حرف، ولو بتستشهد بـ failure cases لازم ≥ 5 على ≥ 3 أيام (**صفقة واحدة أبداً مش كفاية**؛ الاقتراح بيتسجّل `rejected` مع السبب).
2. `evaluate_change` — walk-forward + holdout كاملين للمرشّح (بيدفع عقوبة الـ trials)، وبعدين **مقارنة head-to-head** مع النسخة الحالية على **نفس الـ folds**: لازم يتفوّق في OOS Sharpe بـ ≥ 0.1، drawdown مش أسوأ بأكتر من 1.25×، ويكسب في ≥ 60% من الـ folds.
3. القبول: في **paper** بيتفعّل تلقائياً (النسخة القديمة تفضل `retired` كهدف rollback). في **أي وضع live** بيستنى موافقتك (`changes approve <id>`).
4. `rollback` — بيرجّع النسخة السابقة المتحقق منها (متاح للـ AI كاتجاه آمن، ولك). **Auto-rollback** لو النسخة الجديدة ≥ 20 صفقة validated paper ومتوسطها سالب و PF < 1.
5. النسخة المستبدلة بتفضل تُدار للخروج بس (exit-only) لو عندها مراكز مفتوحة.

## 6) اللي مبيحصلش أبداً
- تغيير حدود المخاطرة (frozen config؛ مفيش tool ولا مسار كود بيعدّلها — اختبار `test_one_trade_never_changes_anything` بيتأكد إن config/mode/deployments/limits ثابتة بعد خسارة كبيرة).
- ترقية استراتيجية أو mode بسبب صفقة، أو بدون out-of-sample، أو بدون موافقتك للوضع الحي.
- تنفيذ أمر حي: الوضع الافتراضي `paper` و`live_enabled: false`.

## ما هو غير مكتمل (حدود معروفة)
- الـ journaling مربوط بالـ paper brokers. **صفقات الـ live مش بتتسجّل في الـ journal لسه** — لازم يتضاف قبل أي تفعيل live (محجوب حالياً).
- تصنيف الأسباب heuristic (قواعد بسيطة على الـ context)، مش تحليل سببي. بيقترح فرضيات، مش حقائق.
- الأدلة في أول أسابيع paper هتكون قليلة، فالـ checks هتفضل shadow فترة — ده مقصود.
