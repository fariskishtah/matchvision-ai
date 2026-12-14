# نقطة الحفظ — 13 ديسمبر 2026 (نكمل يوم التلات 15 ديسمبر)

## الهدف
- الكورة تتلقط في **90% على الأقل** من الفريمات في الفيديوهات الكويسة: الليجا، الكلاسيكو، دورتموند، تشيلسي، EFL (Luton).
- **80% على الأقل** في الفيديوهات الضعيفة: الأهلي والزمالك، الأهلي ببطولة أفريقيا (CAF)، فالنسيا (UCL 2001).
- الاستحواذ يتغير مع الوقت ويطلع صح. **ده اتعمل بالفعل** (carry-forward ونسب 50/60/70/80، ورسم لكل فترة).

## وصلنا لإيه في الكورة

### الأرقام الحالية
من التشغيلات المتخزنة في قاعدة البيانات، بعد gap fill، على فريمات معلّمة بالعين:

| الماتش | الآن | الهدف | ملاحظة |
|---|---|---|---|
| الليجا | 91% (20/22) ✅ | 90 | |
| الكلاسيكو | 87% (13/15) | 90 | |
| دورتموند | 47% (7/15) | 90 | |
| تشيلسي | 33% (4/12) | 90 | |
| EFL | 12% (2/17) | 90 | التشغيلة المتخزنة قديمة (9 ديسمبر، `football_v5`) ومتعادتش |
| مصر | 82% (9/11) ✅ | 80 | |
| CAF | 25% (3/12) | 80 | |
| UCL | 73% (8/11) | 80 | بعد تشغيلة v9 الجديدة (كانت 55%) |

### السبب الأساسي (اكتشاف مهم)
أغلب الفريمات الضايعة مش ذنب الموديل. الكورة كانت موجودة كـ candidate، لكن `BallMemory` في `analysis.py` رفضها:
- الحالة اللي بتطلع: `unreliable_candidate`.
- أسباب الرفض: `awaiting_reacquisition_evidence` و`outside_motion_gate` و`below_association_floor`.
- بعد فجوة أكتر من 6 عينات، `BallMemory` بيطلب box بثقة 0.6 أو أكتر، أو اتنين ورا بعض بثقة 0.3 أو أكتر. `soccernet_broadcast` غالباً بيدي ثقة بين 0.1 و0.5، فالكورة بتضيع ثواني.

### الحل اللي اتبنى: pipeline 10 (مكتوب ومتختبر، لسه ما اتشغلش على ماتشات)

**`src/matchvision/product/ball_track.py`** (جديد): tracker offline بيختار الكورة وهو شايف المقطع كله.
- بيدوّر على أعلى سلسلة candidates ممكن كورة تمشيها: السرعة القصوى 0.5×القطر في الثانية، والفجوة لحد ثانية.
- بعدين يعيد نفس البحث في الوقت اللي على يمينها وشمالها.
- السلسلة لازم يبقى فيها 3 detections على الأقل.
- بيشيل الـ candidates المعزولة اللي مفيش حاجة توصلها قبلها أو بعدها.
- بيشتغل على blocks من 600 عينة، وبحد أقصى 8 candidates في العينة.
- الصفوف اللي مصدرها الحركة (`close_release_motion`) بتفضل زي ما هي.
- `PossessionReplay` بيعيد حساب الاستحواذ من اللاعيبة المتخزنين ومكان الكورة الجديد، صفحة صفحة.

**`analysis.py`:**
- `grass_top()` و`above_grass()`: أي candidate فوق حد النجيلة بيتشال (المدرجات، الإعلانات، صديري المنظمين الأصفر).
- من version 10، كل sample بيخزن كل الـ candidates في `ball_candidates`.
- التقرير بقى فيه `frame_size`.

**`db.py`:** migration 8 بتضيف عمود `analysis_frames.ball_candidates_json`.

**`worker.py`:**
- بيخزن الـ candidates.
- بعد ما `analyze_match` يخلص، فيه stage اسمها `tracking_ball` بتشغّل `retrack_job()`: tracking ثم إعادة حساب الاستحواذ، والنتيجة بتتكتب في قاعدة البيانات.
- الـ jobs القديمة اللي من غير candidates ما بتتلمسش.

**`api.py`:** `pipeline_version = "10"`.

**`tests/test_ball_track.py`:** 8 اختبارات. الإجمالي **83 passed**.

**ميزة مهمة:** بعد ما ماتش يتحلل بـ v10، أي ضبط للـ tracker مش محتاج إعادة تحليل. كفاية `retrack_job` تاني على الـ candidates المتخزنة، وده بياخد ثواني.

### نتيجة المحاكاة الأولية
بموديل `sn` بس، من غير `cm`، على نفس الفريمات المعلّمة (نافذة ±30 عينة):

| الطريقة | الفيديوهات الكويسة | الفيديوهات الضعيفة | كور غلط |
|---|---|---|---|
| `BallMemory` الحالي | 55% | 35% | 1/20 |
| المسار الجديد | 73% | 56% | 0/20 |

- الإعدادات وقتها كانت `LINK_COST` عالية. اتعدلت لـ 0.05 بعد كده، ولسه ما اتقاسش بيها.
- كاش `cm` كان وصل 31 من 138 لما وقفنا.

## المخاطر اللي اتشافت
- **كور احتياطي واقفة:** في EFL جنب الخط، بثقة 0.47 ومدعومة في كل الفريمات. وفي ماتشات مصر ورا المرمى وجنب الدكة. أي tracker زمني ممكن يمسكها. محتاجة حل: علامة إن الكورة ثابتة في العالم، أو إنها برة الخطوط.
- **علامات ثابتة على النجيلة في UCL (SD):** كتير منها بتتشاف كأنها كورة.
- **قمصان فالنسيا البيضا:** `soccernet_broadcast` بيديها ثقة 0.72–0.75. `looks_like_player_shirt` بيشيل جزء منها.
- **صديري المنظمين:** `cm` بيديه لحد 0.46. فلتر النجيلة اتعمل علشانه.
- **فيه 20 فريم ("find")** الكورة فيها موجودة بس ولا موديل لقاها، ومش محسوبين في النسب. لازم ندوّر عليهم بالعين على الدقة الكاملة، وإلا النسب هتطلع أعلى من الحقيقة.

## الملفات والبيانات (برة Git)
كله في `~/Developer/matchvision-media/research/checkpoint_2026-12-13/`:
- **`ref2/`:** 122 فريم من الماتشات الـ8، مع sheets ومرشحين.
  - `labels.json`: القيمة رقم candidate، أو `{x,y,size}`، أو `null` لو مفيش كورة، أو `unclear`، أو `find`. ممكن تبقى كمان `{"ball":…, "ignore":[…]}` للكور الاحتياطي.
  - العدد: 80 مكانها معروف، 11 من غير كورة، 20 `find`، 11 `unclear`.
  - `*_ctx.jpg`: لقطات قبل وبعد كل فريم كان محتاج مراجعة.
- **المرجع الأول (60 فريم):** `~/Developer/matchvision-media/reference/ball/`.
- **`ball/ball_recall.py pipeline`:** نسبة الكورة لكل فيديو من قاعدة البيانات.
- **`ball/window_cache.py sn|cm|bv1|bv2`:** detections حوالين كل فريم معلّم.
  - `window_sn.json`: 128 من 138.
  - `window_cm.json`: 31 من 138، والسكريبت بيكمل من مكانه.
- **`ball/grass_cache.py`:** لازم يتعاد، لأن الكاش القديم معمول بالدالة القديمة اللي فيها bug الـ20 بكسل.
- **`ball/sim.py` و`ball/tune.py`:** محاكاة وgrid للإعدادات بالـ module الحقيقي.
- **`eval/sn_bench.py`:** بنشمارك على مقاطع SoccerNet test، والكورة فيها متحددة في كل فريم. اتعدّل علشان يقيس `raw` و`filled` و`tracked`.
  - ملف `test.zip` اتحمّل وسليم في `~/Developer/matchvision-media/datasets/research_only/sn_tracking_2023/test.zip`.
  - مسار الكاش جواه لسه بيشاور على scratchpad: `snbench/`.

## Kaggle
- `fariskishtah/matchvision-ball-v1`: كان **RUNNING** وقت الإيقاف.
- `fariskishtah/matchvision-ball-v2`: **QUEUED** وراه. المواصفات: YOLO11m @960، كلاسين (ball وperson)، SN-Tracking train مع crops بالدقة الكاملة، 40 epoch.
- التحميل: `kaggle kernels output fariskishtah/matchvision-ball-v1 -p models/ball_v1` (وبنفس الطريقة لـ v2).
- بعد التحميل: `window_cache.py bv1` ثم `sim.py sn,cm,bv1`.

## حالة النظام وقت الإيقاف
- مفيش jobs شغالة ولا في الطابور. آخر تشغيلة UCL (`b9f27518`، v9) خلصت.
- السيرفر والـ worker لسه شغالين **بالكود القديم**. لازم restart علشان v10 يشتغل:
  - `kill $(lsof -tiTCP:8765 -sTCP:LISTEN) $(pgrep -f matchvision.product.worker)`
  - `PYTORCH_ENABLE_MPS_FALLBACK=1 nohup .venv/bin/python -m uvicorn matchvision.product.api:app --host 127.0.0.1 --port 8765 > data/product.nosync/server.log 2>&1 &`
  - `PYTORCH_ENABLE_MPS_FALLBACK=1 nohup .venv/bin/python -m matchvision.product.worker > data/product.nosync/worker.log 2>&1 &`
- كل الشغل الجديد **مش متعمله commit**.

## الخطوات يوم التلات بالترتيب
1. تكملة `window_cache.py cm` ثم `sn` (للفريمات الناقصة)، وإعادة `grass_cache.py`، وبعدين `tune.py`. اختار أحسن `theta` و`link_cost` و`skip_cost` و`min_detections` وحطها في `ball_track.py`.
2. حل الكور الاحتياطي والعلامات الثابتة لو طلعت في النتايج.
3. restart للسيرفر والـ worker، وبعدين إعادة تحليل الماتشات بـ v10 بنفس الفترات، الفيديوهات الكويسة الأول: `POST /api/matches/{id}/analyze` مع `{"start_seconds":0,"end_seconds":…}`.

   | الماتش | match_id | end_seconds |
   |---|---|---|
   | تشيلسي | b1ff205f | 320 |
   | دورتموند | f0c3af5a | 335 |
   | الكلاسيكو | 75fe3003 | 360 |
   | EFL | 9286ca48 | 600 |
   | الليجا | 01e8aa5d | 600 |
   | CAF | 743a0080 | 420 |
   | مصر | 421c38a7 | 600 |
   | UCL | f7ce7551 | 420 |

4. `ball_recall.py pipeline` على التشغيلات الجديدة، و`sn_bench.py` على 12 مقطع من SoccerNet test.
5. لو ball_v1/v2 خلصوا: قيمهم في المحاكاة، ولو أحسن ضيفهم كمصدر candidates تالت.
6. الدوران بالعين على فريمات `find`.
7. تحديث التقرير العربي و`MODEL_AND_METRIC_STATUS.md` بالأرقام الجديدة.
