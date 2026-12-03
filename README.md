# Face Recognition Attendance System | نظام الحضور بالتعرف على الوجه

[English](#english) | [العربية](#العربية)

---

## English

A web app that records attendance by recognizing faces. Built with **Python, Streamlit, OpenCV (YuNet face detection + SFace recognition), SQLite and Plotly**.

### Features (as implemented in the code)
- Dashboard: present/absent today and attendance rate, with charts.
- Recognition from the browser camera, uploaded photos, or the server camera (local run only).
- Attendance log with name search, date filter, and CSV / Excel export.
- Manage registered people: add (photos or camera) and delete.
- Admin login that protects people management and record editing. Passwords are stored as PBKDF2-HMAC-SHA256 hashes.

### Run locally
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```
Or use `./run_app.sh` (Linux/macOS) or `run_app.bat` (Windows). The OpenCV model files (ONNX) are downloaded automatically on first start, so the first run needs internet.

### Admin account
There is **no default password**. On the first run, the admin account is created from environment variables:
```bash
export ATTENDANCE_ADMIN_USER=admin            # optional, default: admin
export ATTENDANCE_ADMIN_PASSWORD='choose-a-strong-one'
```
If `ATTENDANCE_ADMIN_PASSWORD` is not set, a random password is generated and printed **once** in the console. You can change it later in the app. This only applies when the database has no admin yet: an existing `attendance.db` keeps its current admin.

### Sample data and privacy
The `faces/` folder has one photo of the repo owner and two `Sample_Person_*` folders that hold cartoon placeholders drawn for this repo (they are not real people and the face detector will not recognize them). `attendance.csv` is sample data. If you reuse this project, **add only people who agreed to be in it**. Face photos are personal data. Earlier commits of this repo contained photos of two other people; they were removed from the current files but still exist in git history.

### Deployment
`Dockerfile.vercel` is included for Vercel Container Functions. **It has not been deployed or tested**, and there is no live demo yet. On Vercel the filesystem is temporary, so the database resets.

### What was tested / not tested
- Tested: the admin setup logic (admin created from environment variables, no hard-coded default login works, random password path).
- Not tested in this review: running the full Streamlit app, face recognition accuracy, the Vercel deployment, Excel export, and the server camera mode. The feature list above comes from reading the code.
- `test.py` is an older standalone script (uses `face_recognition` and a Tkinter window). It is not part of the app and its dependencies are not in `requirements.txt`.

---

## العربية

تطبيق ويب لتسجيل الحضور والانصراف بالتعرف على الوجه. مبني بـ **Python وStreamlit وOpenCV (YuNet للكشف وSFace للتعرف) وSQLite وPlotly**.

### المميزات (حسب الكود)
- لوحة إحصائيات: الحاضرين والغائبين اليوم ونسبة الحضور مع رسوم بيانية.
- التعرف من كاميرا المتصفح أو من صور مرفوعة أو من كاميرا السيرفر (في التشغيل المحلي فقط).
- سجل حضور فيه بحث بالاسم وفلتر بالتاريخ وتصدير CSV وExcel.
- إدارة الأشخاص المسجلين: إضافة (بالصور أو الكاميرا) وحذف.
- دخول مشرف يحمي إدارة الأشخاص وتعديل السجلات. كلمات المرور محفوظة كـ hash بخوارزمية PBKDF2-HMAC-SHA256.

### التشغيل المحلي
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```
أو `./run_app.sh` (لينكس/ماك) أو `run_app.bat` (ويندوز). ملفات موديل OpenCV بتتحمل لوحدها أول مرة، فالتشغيل الأول محتاج إنترنت.

### حساب المشرف
**مفيش باسورد افتراضي.** أول تشغيل بيتعمل حساب المشرف من متغيرات البيئة:
```bash
export ATTENDANCE_ADMIN_USER=admin            # اختياري، الافتراضي: admin
export ATTENDANCE_ADMIN_PASSWORD='باسورد-قوي'
```
لو `ATTENDANCE_ADMIN_PASSWORD` مش متحدد، بيتولد باسورد عشوائي ويتطبع **مرة واحدة** في الكونسول. تقدر تغيره بعد كده من التطبيق. ده بيحصل بس لو قاعدة البيانات مفيهاش مشرف. لو `attendance.db` موجودة، المشرف الحالي بيفضل زي ما هو.

### بيانات تجريبية وخصوصية
مجلد `faces/` فيه صورة صاحب الريبو ومجلدين `Sample_Person_*` فيهم رسومات كرتونية للتجربة (مش ناس حقيقيين، وكاشف الوجوه مش هيتعرف عليهم). ملف `attendance.csv` بيانات تجريبية. لو هتستخدم المشروع، **ضيف بس ناس موافقة**. صور الوجوه بيانات شخصية. الـ commits القديمة كان فيها صور شخصين تانيين، اتشالوا من الملفات الحالية بس لسه موجودين في تاريخ git.

### النشر
فيه `Dockerfile.vercel` لـ Vercel Container Functions. **لم يتم نشره ولا تجربته**، ومفيش ديمو لايف لحد دلوقتي. على Vercel الملفات مؤقتة فقاعدة البيانات بتتصفر.

### اللي اتجرب واللي لسه
- اتجرب: منطق إنشاء المشرف (من متغيرات البيئة، ومفيش دخول افتراضي بيشتغل، ومسار الباسورد العشوائي).
- لم يتجرب في المراجعة دي: تشغيل تطبيق Streamlit كامل، دقة التعرف على الوجوه، النشر على Vercel، تصدير Excel، ووضع كاميرا السيرفر. قائمة المميزات مأخوذة من قراءة الكود.
- `test.py` سكريبت قديم مستقل (بيستخدم `face_recognition` ونافذة Tkinter). مش جزء من التطبيق ومكتباته مش في `requirements.txt`.
