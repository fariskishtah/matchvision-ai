# شرح الكود خطوة بخطوة

## 1. إعدادات الطالب

افتح `configs/student_config.yaml`. كل مجموعة إعدادات لها وظيفة مختلفة: `education` للتدريب، `detector` للكشف، `team` للألوان، و`possession` لقرار الاستحواذ. الدالة `load_config` في `src/matchvision/config.py` بتقرأ الملف وبتمنع القيم غير المعقولة. تغيير `learning_rate` ما يغيرش حد الكشف في الفيديو.

## 2. شبكة CNN التعليمية

في `education/train_cnn_step_by_step.py`، `JerseyDataset` بيقرأ صور الفانلات الحقيقية من `train/A` و`train/B` ويرجع tensor في المدى من صفر لواحد ومعاه label. الـ validation بيتقرأ بنفس المعالجة من غير augmentations عشوائية. `SmallCNN.features` فيها `Conv2d` لاستخراج features، بعديها `ReLU` و`MaxPool2d`. `AdaptiveAvgPool2d` بيخلّي حجم المخرجات ثابت قبل `Linear`، و`Dropout` بيقلل اعتماد النموذج على feature واحدة أثناء التدريب. `forward` بيرجع logits، مش probabilities.

## 3. التدريب

داخل `train`: بنثبت seed، نختار MPS لو متاح، نجهز `DataLoader`، النموذج، `CrossEntropyLoss`، وAdam أو SGD. لكل batch: انقل الصور للجهاز، امسح gradients القديمة بـ `zero_grad`، اعمل forward، احسب loss، نفّذ `backward`، ثم `step`. بعد كل epoch، `evaluate` تستخدم `model.eval()` و`torch.no_grad()` عشان تقيس الخسارة والدقة بدون تحديث الأوزان. أحسن checkpoint بيتحفظ حسب validation loss. `evaluate_cnn.py` بيفتح test clip منفصل مرة بعد اختيار النموذج.

## 4. الفيديو

`analyze_video` في `src/matchvision/pipeline.py` بيقرأ frames بـ OpenCV وبيصغّرها حسب الإعدادات. YOLO بيرجع boxes وتصنيفات وثقة، وByteTrack بيرجع track IDs. لو checkpoint generic، الكود بياخد `person` و`sports ball` ويجرب تجميع ألوان الفانلات. لو checkpoint المشروع موجود، بياخد `Ball` و`Red_Team` و`White_Team`. أسماء A وB داخل الفيديو لسه محتاجة تحقق بشري قبل وصفها كفرق حقيقية.

## 5. الاستحواذ

`PossessionEstimator.update` في `src/matchvision/possession.py` بتقارن مكان الكورة بقدم كل لاعب معروف الفريق. لو أقرب لاعب بعيد، النتيجة `unknown`. لو قريب، لازم نفس الفريق يظهر لعدد frames محدد قبل تثبيت القرار. غياب الكورة لفترة قصيرة له سماح بسيط؛ بعد كده يرجع `unknown`. الـ CSV بيحفظ frame/time والسبب، والـ JSON بيحفظ نسب A/B/unknown. دي heuristic، مش neural network ولا ground truth.

## 6. xG

`collect_shots` في `src/matchvision/xg.py` بيقرأ أحداث Shot من StatsBomb ويحسب المسافة والزاوية للفم. `train_xg` بيقسم المباريات، مش الـ shots عشوائي، لتقليل تسرب البيانات. الـ preprocessing يحول المتغيرات الرقمية والفئات، وLogisticRegression تتعلم احتمال الهدف. بنقيس Brier وlog loss وAUC على مباريات اختبار منفصلة. النموذج ده بيتعامل مع event records، مش pixels الفيديو.

## 7. التطبيق

`app.py` بيوفر رفع فيديو، اختيار baseline أو checkpoint الخاص، تشغيل التحليل، وعرض النتيجة مع unknown. صفحة Event xG تعرض نموذج الأحداث بشكل مستقل. Student Lab بتوضح أي إعداد يحتاج retraining. لو الدكتور طلب تعديل، اختار سطر من `INSTRUCTOR_MODIFICATION_LAB.md`، شغّل تجربة واحدة، قارن، ورجع القيمة الأصلية.

