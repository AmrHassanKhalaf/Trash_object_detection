import cv2
from ultralytics import YOLO

# تحميل الموديل
model = YOLO("best.pt")

# تشغيل الكاميرا (DroidCam)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ الكاميرا مش شغالة")
    exit()

print("✅ شغال... اضغط ESC للخروج")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ مفيش frame")
        break

    # 🔥 تصغير الصورة (مهم للأداء)
    frame = cv2.resize(frame, (460, 460))

    # 🔥 inference أخف وأسرع
    results = model(frame, imgsz=512, conf=0.5)

    # رسم النتيجة
    annotated_frame = results[0].plot()

    cv2.imshow("YOLO Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()