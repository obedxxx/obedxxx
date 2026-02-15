# Mini RoboLabel (Python)

أداة بسيطة تشبه فكرة Roboflow لكن محلية ببايثون:
- ترفع مجموعة صور
- ترسم Bounding Boxes لكل صورة
- تحفظ البيانات بصيغة YOLO
- تدرب نموذج PyTorch (`.pt`) عبر YOLOv8

## التشغيل

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## طريقة الاستخدام

1. ارفع الصور من واجهة البرنامج.
2. اختر كل صورة وارسم المستطيلات (Bounding Boxes).
3. اضغط **حفظ الداتا بصيغة YOLO** لو أردت تجهيز الداتا فقط.
4. اضغط **بدء التدريب (PT)** لتدريب نموذج وكسب ملف:
   - `runs/custom_detection/weights/best.pt`

## ملاحظات

- حالياً التطبيق يدعم فئة واحدة (single class).
- إذا أردت دعم أكثر من فئة، يمكن توسيع الواجهة لإضافة class id لكل بوكس.
- التدريب يحتاج موارد جيدة (GPU أفضل بكثير من CPU).
