# STAW-Bench — วิธีรัน (สรุป)

1. อัปโหลด `thai_workload_bench.zip` ไปที่ My Drive (โฟลเดอร์หลัก) โดยไม่ต้องแตกไฟล์
2. เปิด https://colab.research.google.com → File → Upload notebook → เลือก `run_all.ipynb`
3. Runtime → Change runtime type → GPU: A100 (หรือ L4) + High-RAM
4. Runtime → Run all → อนุญาตให้เข้าถึง Drive
5. รอประมาณ 3–5 ชั่วโมง (รันข้ามคืนได้) ถ้าหลุดให้กด Run all ซ้ำ ระบบทำต่อจากจุดเดิม
6. ส่งไฟล์ `My Drive/thai_workload_bench/results.zip` กลับมาในแชท

ไฟล์ในชุดนี้
- generate_corpus.py  สร้างเอกสารสังเคราะห์ 350 ฉบับ (ข้อมูลปลอมทั้งหมด)
- twb_core.py         OCR metrics, deskew, PII v2, SC, Mamdani 27 กฎ, สถิติ
- twb_pipeline.py     ขั้นตอนทดลองทั้งหมด + สร้างตาราง
- paddle_ocr.py, tjs/ PaddleOCR และ Tesseract.js แบบแยกสภาพแวดล้อม
- fonts/              ฟอนต์ Sarabun (SIL Open Font License)
