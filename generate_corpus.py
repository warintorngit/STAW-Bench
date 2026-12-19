# -*- coding: utf-8 -*-
"""
Synthetic Thai Academic Workload Memo Benchmark (STAW-Bench) generator.

Creates N synthetic Thai official memoranda (บันทึกข้อความ / หนังสือภายนอก) with
fictitious people, units and numbers; renders them as degraded 300-DPI scans
(multi-page PDF); and writes gold labels, metadata, PII entities and page text.

All names, ID numbers, phone numbers, e-mails and organisations are fictitious.
Citizen-ID-like numbers satisfy the Thai mod-11 checksum so that they exercise
the redactor, but they are generated at random and are not real identifiers.

Usage:  python generate_corpus.py --n 350 --seed 2026 --out corpus --fonts fonts/
"""
import argparse, csv, json, math, os, random, io
from datetime import date, timedelta
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from pythainlp.tokenize import word_tokenize

LABELS = ["academic_services", "arts_culture", "scholarly_work", "student_development", "miscellaneous"]

# ---------------------------------------------------------------- fictitious lexicon
FIRST_M = ["สมชาย", "ธนากร", "วีรพล", "กิตติพงษ์", "ณัฐวุฒิ", "อนุชา", "ปิยะพงษ์", "ศุภชัย", "จักรพันธ์", "ภานุวัฒน์",
           "เอกชัย", "สุรเชษฐ์", "ชยพล", "ธีรวัฒน์", "พงศกร", "วิทยา", "อภิสิทธิ์", "นพดล", "ปรีชา", "สิทธิชัย"]
FIRST_F = ["สุภาพร", "กนกวรรณ", "ปิยะนุช", "จิราพร", "ศิริพร", "พิมพ์ชนก", "วิไลวรรณ", "ณัฐธิดา", "อรุณี", "รัชนี",
           "ชลธิชา", "ปวีณา", "สุนันทา", "นันทนา", "มาลัย", "ธิดารัตน์", "พรทิพย์", "วรรณา", "เบญจวรรณ", "อัญชลี"]
LAST = ["ใจดี", "ศรีสุข", "บุญมา", "แก้วประเสริฐ", "วงศ์สวัสดิ์", "ทองคำ", "สุขสมบูรณ์", "ปัญญาดี", "อินทร์แก้ว", "คำมูล",
        "จันทร์เพ็ญ", "ธรรมวงศ์", "สายสุวรรณ", "พรหมมา", "ไชยวงศ์", "กันทะวงศ์", "ศรีวิชัย", "มณีรัตน์", "นาคประเสริฐ", "เรืองศรี",
        "ปัญโญ", "สมบัติทอง", "ยอดเมือง", "คำแสน", "บุญเรือง", "ชัยมงคล", "ทิพย์วงศ์", "อุ่นเรือน", "ดวงแก้ว", "ศรีบุญเรือง"]
TITLES_ACAD = ["อาจารย์", "ดร.", "ผศ.", "รศ.", "ศ.", "ผศ.ดร.", "รศ.ดร."]
TITLES_GEN_M, TITLES_GEN_F = ["นาย"], ["นาง", "นางสาว"]
UNI = "มหาวิทยาลัยราชภัฏนครเหนือ"          # fictitious university
UNITS_INT = ["คณะเทคโนโลยีอุตสาหกรรม", "คณะวิทยาศาสตร์", "คณะครุศาสตร์", "คณะมนุษยศาสตร์และสังคมศาสตร์", "กองพัฒนานักศึกษา",
             "สำนักศิลปะและวัฒนธรรม", "สถาบันวิจัยและพัฒนา", "สำนักส่งเสริมวิชาการและงานทะเบียน", "กองกลาง สำนักงานอธิการบดี",
             "สำนักบริการวิชาการ", "บัณฑิตวิทยาลัย", "กองนโยบายและแผน"]
UNITS_EXT = ["องค์การบริหารส่วนตำบลบ้านเหนือ", "โรงเรียนบ้านทุ่งงาม", "โรงเรียนนครเหนือวิทยา", "เทศบาลตำบลแม่ทะวัน",
             "สำนักงานวัฒนธรรมจังหวัดนครเหนือ", "วิสาหกิจชุมชนผ้าทอบ้านดอนแก้ว", "สมาคมวิชาการคอมพิวเตอร์ภาคเหนือ",
             "สำนักงานพัฒนาชุมชนอำเภอเมืองนครเหนือ", "วัดศรีชุมพลาราม", "มหาวิทยาลัยเทคโนโลยีภาคเหนือ"]
CODES_INT = {u: f"อว 06{random.Random(i).randint(10, 99)}.{i + 1:02d}" for i, u in enumerate(UNITS_INT)}
THAI_MONTHS = ["มกราคม", "กุมภาพันธ์", "มีนาคม", "เมษายน", "พฤษภาคม", "มิถุนายน", "กรกฎาคม", "สิงหาคม", "กันยายน",
               "ตุลาคม", "พฤศจิกายน", "ธันวาคม"]
PLACES = ["ห้องประชุมสักทอง", "หอประชุมใหญ่", "อาคารเฉลิมพระเกียรติ ชั้น 3", "ศาลาอเนกประสงค์ประจำหมู่บ้าน", "ห้องปฏิบัติการคอมพิวเตอร์ 2"]
TOPICS = ["การเขียนโปรแกรมเบื้องต้น", "ปัญญาประดิษฐ์เพื่อการเกษตร", "การตลาดดิจิทัลสำหรับวิสาหกิจชุมชน", "อินเทอร์เน็ตของสรรพสิ่ง",
          "ความปลอดภัยไซเบอร์", "การวิเคราะห์ข้อมูลด้วยสเปรดชีต", "การพัฒนาแอปพลิเคชันบนมือถือ", "การผลิตสื่อวิดีโอสั้น"]
FESTIVALS = ["ประเพณีลอยกระทง", "ประเพณีสงกรานต์", "ประเพณีถวายเทียนพรรษา", "งานปอยหลวง", "ประเพณีตานก๋วยสลาก", "พิธีไหว้ครู"]
CRAFTS = ["ผ้าทอลายน้ำไหล", "เครื่องเขินล้านนา", "การฟ้อนเล็บ", "ดนตรีพื้นเมืองสะล้อซอซึง", "ตุงล้านนา", "ลายปักไทลื้อ"]
RES = ["ระบบตรวจวัดคุณภาพอากาศ", "แบบจำลองพยากรณ์ฝุ่นละอองขนาดเล็ก", "การจำแนกภาพด้วยโมเดลน้ำหนักเบา",
       "ระบบสารสนเทศเพื่อการจัดการชุมชน", "การท่องเที่ยวเชิงวัฒนธรรม", "เครื่องอบแห้งพลังงานแสงอาทิตย์"]
COMPS = ["การแข่งขันหุ่นยนต์ระดับภาค", "การแข่งขันพัฒนาโปรแกรมคอมพิวเตอร์", "การประกวดนวัตกรรมนักศึกษา", "การแข่งขันกีฬามหาวิทยาลัย"]


def checksum_id(rng, valid=True):
    d = [rng.randint(1, 8)] + [rng.randint(0, 9) for _ in range(11)]
    s = sum((13 - i) * d[i] for i in range(12))
    c = (11 - s % 11) % 10
    if not valid:
        c = (c + rng.randint(1, 9)) % 10
    d.append(c)
    return "".join(map(str, d))


def fmt_id(x, rng):
    return f"{x[0]}-{x[1:5]}-{x[5:10]}-{x[10:12]}-{x[12]}" if rng.random() < 0.6 else x


def thai_date(d):
    return f"{d.day} {THAI_MONTHS[d.month - 1]} {d.year + 543}"


class Person:
    def __init__(self, rng, academic=True):
        f = rng.random() < 0.5
        self.first = rng.choice(FIRST_F if f else FIRST_M)
        self.last = rng.choice(LAST)
        self.title = rng.choice(TITLES_ACAD) if academic else rng.choice(TITLES_GEN_F if f else TITLES_GEN_M)

    @property
    def full(self):
        return f"{self.title}{self.first} {self.last}"


# ---------------------------------------------------------------- content snippets per label
# Each returns (subject_fragment, [body sentences]). {P} = lecturer, {Q} = other person.
def s_academic(r, P, Q, ext):
    t = r.choice(TOPICS); pl = r.choice(PLACES)
    opts = [
        (f"ขอเชิญเป็นวิทยากรอบรมหลักสูตร{t}",
         [f"ด้วย{ext}กำหนดจัดโครงการอบรมเชิงปฏิบัติการหลักสูตร{t} ให้แก่ประชาชนและผู้นำชุมชนในพื้นที่ จำนวน {r.randint(25, 60)} คน",
          f"ในการนี้ จึงขอเรียนเชิญ {P.full} เป็นวิทยากรให้ความรู้ ณ {pl} ระหว่างวันที่ {r.randint(1, 20)}-{r.randint(21, 28)} เดือนนี้"]),
        (f"ขอความอนุเคราะห์บุคลากรเป็นที่ปรึกษาโครงการ",
         [f"ด้วย{ext}ได้รับงบประมาณดำเนินโครงการยกระดับผลิตภัณฑ์ชุมชน และมีความประสงค์ขอรับคำปรึกษาด้าน{t}",
          f"จึงขอความอนุเคราะห์ให้ {P.full} เป็นที่ปรึกษาโครงการ ตลอดระยะเวลาดำเนินงาน {r.randint(3, 9)} เดือน"]),
        (f"ขอเชิญร่วมเป็นคณะทำงานบริการวิชาการแก่สังคม",
         [f"ตามที่{UNI}ได้อนุมัติโครงการบริการวิชาการแก่สังคม ประจำปีงบประมาณ พ.ศ. 2570 ณ {ext}",
          f"ขอให้ {P.full} ร่วมเป็นคณะทำงานถ่ายทอดความรู้เรื่อง{t} แก่กลุ่มเป้าหมายในชุมชน"]),
        (f"ขออนุญาตให้บุคลากรเป็นกรรมการตัดสินการประกวดระดับจังหวัด",
         [f"ด้วย{ext}จัดการประกวดผลงานด้าน{t}ของโรงเรียนในเขตพื้นที่ และขอให้มหาวิทยาลัยส่งผู้เชี่ยวชาญร่วมตัดสิน",
          f"จึงขออนุญาตให้ {P.full} ปฏิบัติหน้าที่กรรมการตัดสินในวันดังกล่าว โดยไม่เบิกค่าใช้จ่ายจากต้นสังกัด"]),
    ]
    return r.choice(opts)


def s_arts(r, P, Q, ext):
    fe = r.choice(FESTIVALS); cr = r.choice(CRAFTS)
    opts = [
        (f"แต่งตั้งคณะกรรมการดำเนินงาน{fe}",
         [f"เพื่อให้การจัดงาน{fe} ประจำปี 2569 ของ{UNI}เป็นไปด้วยความเรียบร้อย และสืบสานวัฒนธรรมอันดีงามของท้องถิ่น",
          f"จึงแต่งตั้งให้ {P.full} เป็นกรรมการฝ่ายพิธีการและการแสดง ร่วมกับ {Q.full}"]),
        (f"ขอเชิญร่วมโครงการอนุรักษ์และสืบสาน{cr}",
         [f"ด้วยสำนักศิลปะและวัฒนธรรมจัดโครงการอนุรักษ์และสืบสาน{cr} เพื่อถ่ายทอดภูมิปัญญาท้องถิ่นสู่คนรุ่นใหม่",
          f"จึงขอเชิญ {P.full} ร่วมบันทึกองค์ความรู้และจัดนิทรรศการเผยแพร่มรดกทางวัฒนธรรม"]),
        (f"ขอความร่วมมือเข้าร่วมพิธีทำบุญและ{fe}",
         [f"ด้วย{ext}ร่วมกับมหาวิทยาลัยกำหนดจัด{fe} เพื่อทำนุบำรุงศาสนาและศิลปวัฒนธรรม",
          f"จึงขอให้ {P.full} เป็นผู้แทนหน่วยงานเข้าร่วมพิธีและขบวนแห่ ณ บริเวณลานวัฒนธรรม"]),
    ]
    return r.choice(opts)


def s_scholarly(r, P, Q, ext):
    rs = r.choice(RES)
    opts = [
        (f"ขอเชิญเป็นผู้ทรงคุณวุฒิพิจารณาบทความวิจัย",
         [f"ด้วยวารสารวิชาการของ{ext}ได้รับบทความเรื่อง {rs} ซึ่งอยู่ในสาขาความเชี่ยวชาญของท่าน",
          f"จึงขอเรียนเชิญ {P.full} เป็นผู้ทรงคุณวุฒิพิจารณาบทความ และส่งผลการประเมินภายใน {r.randint(14, 30)} วัน"]),
        (f"แต่งตั้งกรรมการสอบวิทยานิพนธ์",
         [f"ตามที่นักศึกษาระดับปริญญาโท ได้เสนอขอสอบป้องกันวิทยานิพนธ์เรื่อง {rs}",
          f"บัณฑิตวิทยาลัยจึงแต่งตั้ง {P.full} เป็นกรรมการสอบ ร่วมกับ {Q.full} ประธานกรรมการ"]),
        (f"อนุมัติให้เดินทางไปนำเสนอผลงานวิจัย",
         [f"ตามที่ {P.full} ได้รับการตอบรับให้นำเสนอผลงานวิจัยเรื่อง {rs} ในการประชุมวิชาการระดับชาติ",
          f"สถาบันวิจัยและพัฒนาจึงอนุมัติให้เดินทางไปราชการและเบิกค่าลงทะเบียนจากกองทุนวิจัย"]),
        (f"แต่งตั้งคณะกรรมการปรับปรุงหลักสูตร",
         [f"เพื่อให้หลักสูตรมีความทันสมัยและสอดคล้องกับเกณฑ์มาตรฐานหลักสูตร จึงแต่งตั้งคณะกรรมการปรับปรุงหลักสูตร",
          f"โดยมี {P.full} เป็นกรรมการ ร่วมกับ {Q.full} ผู้ทรงคุณวุฒิภายนอก"]),
    ]
    return r.choice(opts)


def s_student(r, P, Q, ext):
    cp = r.choice(COMPS)
    opts = [
        (f"ขออนุญาตนำนักศึกษาเข้าร่วม{cp}",
         [f"ด้วยสาขาวิชาได้รับเชิญให้ส่งทีมนักศึกษาเข้าร่วม{cp} จำนวน {r.randint(2, 4)} ทีม",
          f"จึงขออนุญาตให้ {P.full} เป็นอาจารย์ผู้ควบคุมดูแลนักศึกษาตลอดการแข่งขัน"]),
        (f"แต่งตั้งอาจารย์ที่ปรึกษาชมรมและกิจกรรมนักศึกษา",
         [f"เพื่อให้การดำเนินกิจกรรมพัฒนานักศึกษาตามแผนพัฒนาคุณลักษณะบัณฑิตเป็นไปอย่างมีประสิทธิภาพ",
          f"กองพัฒนานักศึกษาจึงแต่งตั้ง {P.full} เป็นอาจารย์ที่ปรึกษาชมรมนวัตกรรมและเทคโนโลยี"]),
        (f"ขอเชิญเป็นอาจารย์นิเทศนักศึกษาสหกิจศึกษา",
         [f"ตามที่นักศึกษาชั้นปีที่ 4 ออกปฏิบัติงานสหกิจศึกษา ณ {ext} ภาคเรียนที่ 2/2569",
          f"จึงขอให้ {P.full} ออกนิเทศ ติดตาม และประเมินผลการปฏิบัติงานของนักศึกษา"]),
        (f"ขอเชิญเป็นวิทยากรโครงการค่ายพัฒนาทักษะนักศึกษา",
         [f"ด้วยสโมสรนักศึกษากำหนดจัดโครงการค่ายพัฒนาทักษะการทำงานเป็นทีมและภาวะผู้นำสำหรับนักศึกษาชั้นปีที่ 1",
          f"จึงขอเรียนเชิญ {P.full} เป็นวิทยากรประจำกลุ่มกิจกรรม"]),
    ]
    return r.choice(opts)


def s_misc(r, P, Q, ext):
    opts = [
        ("แต่งตั้งคณะกรรมการตรวจรับพัสดุ",
         [f"ตามที่มหาวิทยาลัยได้จัดซื้อครุภัณฑ์คอมพิวเตอร์ จำนวน {r.randint(10, 60)} รายการ ตามสัญญาเลขที่ {r.randint(10, 99)}/2569",
          f"จึงแต่งตั้งให้ {P.full} เป็นกรรมการตรวจรับพัสดุ ร่วมกับ {Q.full}"]),
        ("แต่งตั้งกรรมการคุมสอบปลายภาค",
         [f"สำนักส่งเสริมวิชาการและงานทะเบียนกำหนดจัดสอบปลายภาค ภาคเรียนที่ 2/2569 สำหรับนักศึกษาทุกชั้นปี",
          f"จึงแต่งตั้งให้ {P.full} ปฏิบัติหน้าที่กรรมการคุมสอบตามตารางที่แนบ"]),
        ("ขอเชิญประชุมบุคลากรประจำเดือน",
         [f"ด้วยคณะกำหนดประชุมบุคลากรประจำเดือน เพื่อแจ้งนโยบายและติดตามผลการดำเนินงานตามแผนปฏิบัติราชการ",
          f"จึงขอเชิญ {P.full} เข้าร่วมประชุม ณ {r.choice(PLACES)} เวลา 13.30 น."]),
        ("แต่งตั้งเวรรักษาการณ์ในวันหยุดราชการ",
         [f"เพื่อดูแลความปลอดภัยของทรัพย์สินทางราชการในช่วงวันหยุดยาว",
          f"จึงแต่งตั้งให้ {P.full} และ {Q.full} เป็นผู้ตรวจเวรรักษาการณ์ตามวันเวลาที่กำหนด"]),
        ("แต่งตั้งคณะกรรมการดำเนินการเลือกตั้งผู้แทนคณาจารย์",
         [f"ตามข้อบังคับมหาวิทยาลัยว่าด้วยการได้มาซึ่งกรรมการสภามหาวิทยาลัยจากคณาจารย์ประจำ",
          f"จึงแต่งตั้งให้ {P.full} เป็นกรรมการดำเนินการเลือกตั้ง"]),
    ]
    return r.choice(opts)


SNIP = {"academic_services": s_academic, "arts_culture": s_arts, "scholarly_work": s_scholarly,
        "student_development": s_student, "miscellaneous": s_misc}

# Genuinely joint (multi-label) activities: (labels, subject, body)
def joint(r, P, Q, ext, labs):
    t, rs, fe, cr = r.choice(TOPICS), r.choice(RES), r.choice(FESTIVALS), r.choice(CRAFTS)
    key = tuple(sorted(labs))
    J = {
        ("academic_services", "student_development"): (
            f"ขออนุญาตนำนักศึกษาออกค่ายบริการวิชาการแก่ชุมชน",
            [f"สาขาวิชากำหนดนำนักศึกษาชั้นปีที่ 3 จำนวน {r.randint(20, 45)} คน ออกค่ายถ่ายทอดความรู้เรื่อง{t} ให้แก่{ext}",
             f"โดยมี {P.full} เป็นอาจารย์ผู้ควบคุมและวิทยากรหลัก กิจกรรมนี้มุ่งพัฒนาทักษะนักศึกษาควบคู่กับการบริการชุมชน"]),
        ("arts_culture", "scholarly_work"): (
            f"อนุมัติโครงการวิจัยเพื่ออนุรักษ์{cr}",
            [f"ตามที่ {P.full} ได้เสนอโครงการวิจัยเรื่องการจัดเก็บองค์ความรู้{cr}ด้วยเทคโนโลยีดิจิทัล",
             f"สถาบันวิจัยและพัฒนาจึงอนุมัติทุนวิจัย และขอให้ส่งรายงานการวิจัยพร้อมคลังข้อมูลมรดกวัฒนธรรมเมื่อสิ้นสุดโครงการ"]),
        ("academic_services", "arts_culture"): (
            f"ขอเชิญเป็นวิทยากรถ่ายทอดภูมิปัญญา{cr}แก่ชุมชน",
            [f"ด้วย{ext}จัดอบรมการออกแบบลวดลาย{cr}เพื่อต่อยอดเป็นผลิตภัณฑ์ชุมชน",
             f"จึงขอเชิญ {P.full} เป็นวิทยากรด้านการออกแบบ ซึ่งเป็นทั้งการบริการวิชาการและการสืบสานวัฒนธรรมท้องถิ่น"]),
        ("arts_culture", "student_development"): (
            f"ขอให้ควบคุมนักศึกษาร่วมขบวนแห่{fe}",
            [f"กองพัฒนานักศึกษาส่งนักศึกษาร่วมขบวนแห่และการแสดงใน{fe} ของจังหวัด",
             f"จึงขอให้ {P.full} เป็นอาจารย์ควบคุมฝึกซ้อมการแสดงและดูแลนักศึกษาตลอดกิจกรรม"]),
        ("scholarly_work", "student_development"): (
            f"แต่งตั้งอาจารย์ที่ปรึกษาโครงงานและควบคุมการนำเสนอผลงานนักศึกษา",
            [f"นักศึกษาได้รับการตอบรับให้นำเสนอผลงานวิจัยเรื่อง {rs} ในการประชุมวิชาการระดับชาติ",
             f"จึงแต่งตั้ง {P.full} เป็นอาจารย์ที่ปรึกษาและผู้ร่วมเขียนบทความ พร้อมควบคุมนักศึกษาเดินทางไปนำเสนอ"]),
        ("academic_services", "scholarly_work"): (
            f"ขอความร่วมมือดำเนินโครงการวิจัยและถ่ายทอดเทคโนโลยีสู่ชุมชน",
            [f"{P.full} ได้รับทุนวิจัยเรื่อง {rs} ซึ่งต้องทดลองใช้งานจริงและถ่ายทอดเทคโนโลยีให้{ext}",
             f"จึงขอความร่วมมือในการเก็บข้อมูลวิจัยและจัดอบรมการใช้งานแก่สมาชิกกลุ่ม"]),
        ("miscellaneous", "student_development"): (
            "แต่งตั้งกรรมการสัมภาษณ์ผู้สมัครทุนการศึกษานักศึกษา",
            [f"กองพัฒนานักศึกษาเปิดรับสมัครทุนการศึกษาสำหรับนักศึกษาที่ขาดแคลนทุนทรัพย์ ประจำปีการศึกษา 2569",
             f"จึงแต่งตั้ง {P.full} เป็นกรรมการสัมภาษณ์และพิจารณาคุณสมบัติผู้สมัคร"]),
    }
    if key in J:
        return J[key]
    parts = [SNIP[l](r, P, Q, ext) for l in labs]
    return " และ".join(p[0] for p in parts), sum((p[1] for p in parts), [])


JOINT_KEYS = [("academic_services", "student_development"), ("arts_culture", "scholarly_work"),
              ("academic_services", "arts_culture"), ("arts_culture", "student_development"),
              ("scholarly_work", "student_development"), ("academic_services", "scholarly_work"),
              ("miscellaneous", "student_development")]


# ---------------------------------------------------------------- document assembly
def make_doc(i, rng):
    P, Q = Person(rng, True), Person(rng, True)
    sign = Person(rng, True)
    external = rng.random() < 0.4
    ext = rng.choice(UNITS_EXT)
    u = rng.random()
    if u < 0.70:
        labs = [rng.choices(LABELS, weights=[22, 16, 24, 22, 16])[0]]
    elif u < 0.95:
        labs = list(rng.choice(JOINT_KEYS))
    else:
        labs = rng.sample(LABELS[:4], 3)
    subj, body = joint(rng, P, Q, ext, labs) if len(labs) > 1 else SNIP[labs[0]](rng, P, Q, ext)
    d = date(2026, 1, 1) + timedelta(days=rng.randint(0, 340))
    pii = [("NAME", P.full), ("NAME", Q.full), ("NAME", sign.full)]
    if external:
        sender = ext
        docno = f"{rng.choice(['ชม', 'ลป', 'นน', 'พย'])} {rng.randint(1000, 9999)}/{rng.randint(1, 999)}"
        recip = f"อธิการบดี{UNI}"
    else:
        sender = rng.choice(UNITS_INT)
        docno = f"{CODES_INT[sender]}/{'ว ' if rng.random() < 0.3 else ''}{rng.randint(1, 2999)}"
        recip = rng.choice(["คณบดีคณะเทคโนโลยีอุตสาหกรรม", "ผู้อำนวยการสถาบันวิจัยและพัฒนา", "อธิการบดี", "หัวหน้าสาขาวิชาวิศวกรรมคอมพิวเตอร์"])
    phone = f"0{rng.randint(53, 56)}-{rng.randint(100, 999)}-{rng.randint(100, 999)}"
    mobile = f"0{rng.choice([6, 8, 9])}{rng.randint(1, 9)}-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}"
    email = f"{rng.choice(['staff', 'office', 'admin', 'contact'])}{rng.randint(1, 99)}@{rng.choice(['nnru.ac.th', 'example.go.th', 'mail.example.org'])}"
    pii += [("PHONE", phone)]
    lines_p1 = []
    lines_p1.append(("H", ext if external else "บันทึกข้อความ"))
    lines_p1.append(("L", f"ส่วนราชการ  {sender}  โทร. {phone}"))
    lines_p1.append(("L", f"ที่  {docno}    วันที่  {thai_date(d)}"))
    lines_p1.append(("L", f"เรื่อง  {subj}"))
    lines_p1.append(("L", f"เรียน  {recip}"))
    lines_p1.append(("B", ""))
    for s in body:
        lines_p1.append(("P", s))
    extra = []
    if rng.random() < 0.45:
        extra.append(f"หากมีข้อสงสัยประการใด กรุณาติดต่อผู้ประสานงาน โทร. {mobile} หรือ อีเมล {email}")
        pii += [("PHONE", mobile), ("EMAIL", email)]
    decoy = None
    if rng.random() < 0.35:
        decoy = checksum_id(rng, valid=False)
        extra.append(f"ทั้งนี้ ให้เบิกจ่ายจากรหัสงบประมาณ {decoy} ตามระเบียบที่เกี่ยวข้อง")
    for s in extra:
        lines_p1.append(("P", s))
    lines_p1.append(("P", rng.choice(["จึงเรียนมาเพื่อโปรดทราบและพิจารณา", "จึงเรียนมาเพื่อโปรดพิจารณาอนุมัติ", "จึงเรียนมาเพื่อโปรดทราบและดำเนินการต่อไป"])))
    lines_p1.append(("B", ""))
    lines_p1.append(("S", f"({sign.full})"))
    lines_p1.append(("S", rng.choice(["คณบดี", "ผู้อำนวยการ", "หัวหน้าสาขาวิชา", "รองอธิการบดีฝ่ายวิชาการ", "ประธานคณะกรรมการ"])))
    pages = [lines_p1]
    if rng.random() < 0.3:  # attachment page with participant list and citizen IDs
        p2 = [("H", "บัญชีรายชื่อแนบท้าย"), ("B", "")]
        for k in range(rng.randint(3, 7)):
            pp = Person(rng, rng.random() < 0.5)
            cid = checksum_id(rng, True)
            shown = fmt_id(cid, rng)
            p2.append(("L", f"{k + 1}. {pp.full}"))
            p2.append(("L", f"     เลขประจำตัวประชาชน {shown}"))
            pii += [("NAME", pp.full), ("CID", shown)]
        pages.append(p2)
    meta = {"doc_number": docno, "doc_date": d.isoformat(), "sender": sender, "subject": subj}
    return labs, meta, pages, pii, decoy


# ---------------------------------------------------------------- rendering
DPI = 300
W, H = int(8.27 * DPI), int(11.69 * DPI)
ML, MR, MT = int(3.0 / 2.54 * DPI), int(2.0 / 2.54 * DPI), int(2.5 / 2.54 * DPI)


def wrap(text, font, draw, width):
    toks = word_tokenize(text, engine="newmm", keep_whitespace=True)
    lines, cur = [], ""
    for t in toks:
        trial = cur + t
        if draw.textlength(trial, font=font) <= width or not cur:
            cur = trial
        else:
            lines.append(cur.rstrip()); cur = t.lstrip()
    if cur.strip():
        lines.append(cur.rstrip())
    return lines


def render_page(lines, fonts, rng):
    img = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(img)
    fr, fb = fonts
    size = 64  # ~16 pt at 300 DPI
    f = ImageFont.truetype(fr, size, layout_engine=ImageFont.Layout.RAQM)
    fbig = ImageFont.truetype(fb, 92, layout_engine=ImageFont.Layout.RAQM)
    fbold = ImageFont.truetype(fb, size, layout_engine=ImageFont.Layout.RAQM)
    y = MT
    gt = []
    lh = int(size * 1.35)
    for kind, txt in lines:
        if kind == "H":
            w = dr.textlength(txt, font=fbig)
            dr.text(((W - w) / 2, y), txt, font=fbig, fill=0); gt.append(txt); y += int(92 * 1.6)
        elif kind == "B":
            y += lh // 2
        elif kind == "L":
            for ln in wrap(txt, f, dr, W - ML - MR):
                dr.text((ML, y), ln, font=f, fill=0); gt.append(ln); y += lh
        elif kind == "P":
            first = True
            for ln in wrap(txt, f, dr, W - ML - MR - (int(2.5 / 2.54 * DPI))):
                x = ML + (int(2.5 / 2.54 * DPI) if first else 0)
                dr.text((x, y), ln, font=f, fill=0); gt.append(ln); y += lh; first = False
        elif kind == "S":
            w = dr.textlength(txt, font=f)
            dr.text((W * 0.62 - w / 2, y), txt, font=f, fill=0); gt.append(txt); y += lh
    return img, gt


def degrade(img, rng, level):
    a = np.array(img).astype(np.uint8)
    h, w = a.shape
    if level > 0:  # stamp and signature
        cx, cy, r = rng.randint(int(w * .55), int(w * .8)), rng.randint(int(h * .45), int(h * .7)), rng.randint(150, 220)
        cv2.circle(a, (cx, cy), r, int(rng.uniform(120, 170)), rng.randint(6, 10), cv2.LINE_AA)
        cv2.circle(a, (cx, cy), r - 35, int(rng.uniform(130, 180)), 4, cv2.LINE_AA)
        pts = np.array([[rng.randint(int(w * .5), int(w * .75)), rng.randint(int(h * .5), int(h * .75))] for _ in range(6)], np.int32)
        cv2.polylines(a, [pts], False, 40, 5, cv2.LINE_AA)
    angle = rng.uniform(-0.6, 0.6) if level == 0 else rng.uniform(-3.0, 3.0)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    a = cv2.warpAffine(a, M, (w, h), borderValue=255, flags=cv2.INTER_LINEAR)
    if level >= 1:
        gx = np.linspace(rng.uniform(0.8, 1.0), 1.0, w, dtype=np.float32)[None, :]
        gy = np.linspace(1.0, rng.uniform(0.82, 1.0), h, dtype=np.float32)[:, None]
        bg = (255 * gx * gy).astype(np.float32)
        a = (a.astype(np.float32) / 255.0 * bg).astype(np.uint8)
        a = cv2.GaussianBlur(a, (3, 3), rng.uniform(0.3, 0.9))
    if level >= 2:
        a = np.clip(a.astype(np.int16) + rng.randint(20, 50), 0, 255).astype(np.uint8)  # faded toner
        noise = np.random.default_rng(rng.randint(0, 10**9)).normal(0, rng.uniform(8, 16), a.shape)
        a = np.clip(a.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        sp = np.random.default_rng(rng.randint(0, 10**9)).random(a.shape)
        a[sp < 0.002] = 0; a[sp > 0.998] = 255
    q = [85, 70, 55][level]
    ok, enc = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, q])
    return Image.open(io.BytesIO(enc.tobytes())), angle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=350)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="corpus")
    ap.add_argument("--fonts", default="fonts")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(f"{a.out}/pdfs", exist_ok=True); os.makedirs(f"{a.out}/gt", exist_ok=True)
    fonts = (os.path.join(a.fonts, "Sarabun-Regular.ttf"), os.path.join(a.fonts, "Sarabun-Bold.ttf"))
    rows, piirows = [], []
    for i in range(1, a.n + 1):
        did = f"D{i:03d}"
        labs, meta, pages, pii, decoy = make_doc(i, rng)
        level = rng.choices([0, 1, 2], weights=[30, 50, 20])[0]
        ims, angles = [], []
        for pno, pl in enumerate(pages, 1):
            img, gt = render_page(pl, fonts, rng)
            dimg, ang = degrade(img, rng, level)
            ims.append(dimg.convert("L")); angles.append(round(ang, 3))
            with open(f"{a.out}/gt/{did}_p{pno}.txt", "w", encoding="utf-8") as fh:
                fh.write("\n".join(gt))
        ims[0].save(f"{a.out}/pdfs/{did}.pdf", save_all=True, append_images=ims[1:], resolution=DPI)
        row = {"file_name": f"{did}.pdf", **{l: int(l in labs) for l in LABELS}, **meta,
               "pages": len(pages), "degradation": ["clean", "medium", "heavy"][level], "skew_deg": angles[0]}
        rows.append(row)
        piirows.append({"doc_id": did, "entities": [{"type": t, "text": s} for t, s in pii], "decoy_13digit": decoy,
                        "keep": [meta["doc_number"]]})
        if i % 50 == 0:
            print("generated", i)
    with open(f"{a.out}/labels.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    with open(f"{a.out}/pii_gold.jsonl", "w", encoding="utf-8") as fh:
        for r in piirows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("done", len(rows))


if __name__ == "__main__":
    main()
