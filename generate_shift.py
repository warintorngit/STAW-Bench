# -*- coding: utf-8 -*-
"""STAW-Bench-Shift: three new test sets for robustness evaluation.

  ID  : in-template      - same templates/layout as STAW-Bench, new random draws (new seed)
  OOT : out-of-template  - new wording for every category, new joint activities, and two
                           unseen layouts (university order "คำสั่ง" and external letter)
  AMB : hard / ambiguous - hard negatives whose topic words point to another category, activity
                           cues stated only implicitly, and three-label activities

Gold labels follow the annotation rule used in the prompt: a memo is labelled by the activity
the named lecturer is asked to perform, not by the topic words it mentions.
All people, IDs, phones and e-mails are fictitious (same generators as STAW-Bench).

usage: python generate_shift.py --set OOT --n 150 --seed 7102 --out shift_oot
"""
import argparse, csv, json, os, random
from datetime import date, timedelta
import generate_corpus as G
from generate_corpus import (LABELS, Person, UNI, UNITS_INT, UNITS_EXT, CODES_INT, PLACES, TOPICS, FESTIVALS, CRAFTS,
                             RES, COMPS, checksum_id, fmt_id, thai_date, render_page, degrade, DPI)

# ------------------------------------------------------------------ OOT: new wording per category
TOPICS_B = ["การใช้สเปรดชีตเพื่องานบัญชีครัวเรือน", "ความปลอดภัยไซเบอร์สำหรับผู้สูงอายุ", "การซ่อมบำรุงแผงโซลาร์เซลล์",
            "การถ่ายภาพสินค้าด้วยโทรศัพท์มือถือ", "การวิเคราะห์ข้อมูลเบื้องต้นด้วย Python"]
HERIT_B = ["วิหารไม้สักโบราณ", "จิตรกรรมฝาผนังวัดในชุมชน", "เพลงซอพื้นบ้าน", "อาหารพื้นเมืองล้านนา", "ตำนานเมืองและนิทานท้องถิ่น"]
RES_B = ["การตรวจจับโรคใบข้าวด้วยภาพถ่าย", "ระบบแนะนำเส้นทางท่องเที่ยวชุมชน", "การพยากรณ์ปริมาณน้ำฝนรายเดือน",
         "แชตบอตภาษาไทยสำหรับงานทะเบียน"]
EVENTS_B = ["งานแข่งขันทักษะวิชาการนักศึกษาครู", "เทศกาลดนตรีนักศึกษา", "โครงการปฐมนิเทศนักศึกษาใหม่", "การแข่งขัน Hackathon ระดับประเทศ"]


def o_academic(r, P, Q, ext):
    t = r.choice(TOPICS_B)
    return r.choice([
        (f"ขอรับการสนับสนุนผู้เชี่ยวชาญด้าน{t}",
         [f"{ext}มีแผนยกระดับทักษะ{t}ของกลุ่มอาชีพในตำบล และยังขาดบุคลากรที่มีความรู้เฉพาะทาง",
          f"จึงใคร่ขอให้ {P.full} ลงพื้นที่ถ่ายทอดความรู้และให้คำแนะนำแก่สมาชิกกลุ่มจำนวน {r.randint(15, 40)} ราย"]),
        (f"ขอให้ตรวจประเมินและให้ข้อเสนอแนะระบบงานของหน่วยงาน",
         [f"{ext}อยู่ระหว่างปรับปรุงระบบสารสนเทศเพื่อให้บริการประชาชน",
          f"จึงขอความอนุเคราะห์ {P.full} ทำหน้าที่ผู้ตรวจประเมินภายนอกและจัดทำข้อเสนอแนะเชิงเทคนิค"]),
        (f"เชิญร่วมเสวนาให้ความรู้แก่ประชาชนเรื่อง{t}",
         [f"{ext}จะจัดเวทีเสวนาสาธารณะเรื่อง{t} ณ {r.choice(PLACES)}",
          f"ขอเชิญ {P.full} ร่วมเป็นผู้ร่วมเสวนาและตอบข้อซักถามของผู้เข้าร่วม"]),
    ])


def o_arts(r, P, Q, ext):
    h = r.choice(HERIT_B)
    return r.choice([
        (f"ขอความร่วมมือจัดทำทะเบียนมรดกภูมิปัญญา{h}",
         [f"สำนักศิลปะและวัฒนธรรมดำเนินการสำรวจและขึ้นทะเบียน{h}ในเขตพื้นที่บริการของมหาวิทยาลัย",
          f"จึงขอให้ {P.full} ร่วมเป็นคณะทำงานรวบรวมและบันทึกข้อมูลมรดกภูมิปัญญาดังกล่าว"]),
        (f"เชิญร่วมพิธีสรงน้ำพระและรดน้ำดำหัวผู้อาวุโส",
         [f"มหาวิทยาลัยจัดพิธีสรงน้ำพระและรดน้ำดำหัวผู้อาวุโสเนื่องในวันปีใหม่เมือง เพื่อสืบสานประเพณีอันดีงาม",
          f"จึงขอเชิญ {P.full} ร่วมพิธีและเป็นผู้ประสานงานฝ่ายพิธีกรรม"]),
        (f"แต่งตั้งคณะทำงานจัดนิทรรศการ{h}",
         [f"เพื่อเผยแพร่คุณค่าของ{h}ให้เป็นที่รู้จักแก่สาธารณชน",
          f"จึงแต่งตั้ง {P.full} เป็นคณะทำงานออกแบบและจัดแสดงนิทรรศการ ร่วมกับ {Q.full}"]),
    ])


def o_scholarly(r, P, Q, ext):
    rs = r.choice(RES_B)
    return r.choice([
        (f"ขอให้ส่งรายงานความก้าวหน้าโครงการวิจัย",
         [f"ตามที่ {P.full} ได้รับทุนสนับสนุนการวิจัยเรื่อง {rs} ประจำปีงบประมาณ 2570",
          f"ขอให้จัดส่งรายงานความก้าวหน้ารอบ 6 เดือนพร้อมผลการวิเคราะห์ข้อมูลภายในวันที่ {r.randint(1, 28)} ของเดือนถัดไป"]),
        (f"เชิญเป็นบรรณาธิการร่วมวารสารวิชาการ",
         [f"กองบรรณาธิการวารสารวิทยาศาสตร์และเทคโนโลยีกำลังปรับโครงสร้างกองบรรณาธิการชุดใหม่",
          f"จึงขอเชิญ {P.full} ร่วมเป็นบรรณาธิการร่วมในสาขา{rs}"]),
        (f"แต่งตั้งกรรมการประเมินผลงานเพื่อขอกำหนดตำแหน่งทางวิชาการ",
         [f"มีผู้เสนอขอกำหนดตำแหน่งทางวิชาการโดยเสนอผลงานวิจัยเรื่อง {rs}",
          f"จึงแต่งตั้ง {P.full} เป็นกรรมการผู้ทรงคุณวุฒิประเมินคุณภาพผลงานทางวิชาการ"]),
    ])


def o_student(r, P, Q, ext):
    ev = r.choice(EVENTS_B)
    return r.choice([
        (f"มอบหมายให้ดูแลนักศึกษาใน{ev}",
         [f"มหาวิทยาลัยส่งนักศึกษาเข้าร่วม{ev} ระหว่างวันที่ {r.randint(1, 15)}-{r.randint(16, 28)}",
          f"จึงมอบหมายให้ {P.full} ทำหน้าที่ผู้ฝึกสอนและดูแลความปลอดภัยของนักศึกษา"]),
        (f"แต่งตั้งอาจารย์ที่ปรึกษาประจำชั้นปี",
         [f"เพื่อให้นักศึกษาได้รับคำแนะนำด้านการเรียนและการใช้ชีวิตอย่างใกล้ชิด",
          f"คณะจึงแต่งตั้ง {P.full} เป็นอาจารย์ที่ปรึกษาประจำชั้นปีที่ {r.randint(1, 4)} ภาคเรียนที่ 1/2570"]),
        (f"เชิญเป็นพี่เลี้ยงโครงการบ่มเพาะนักศึกษาผู้ประกอบการ",
         [f"ศูนย์บ่มเพาะวิสาหกิจคัดเลือกทีมนักศึกษาเข้าร่วมโครงการบ่มเพาะธุรกิจเทคโนโลยี {r.randint(5, 12)} ทีม",
          f"จึงขอเชิญ {P.full} เป็นอาจารย์พี่เลี้ยงให้คำแนะนำแก่ทีมนักศึกษาตลอดโครงการ"]),
    ])


def o_misc(r, P, Q, ext):
    return r.choice([
        ("แต่งตั้งคณะกรรมการสอบข้อเท็จจริง",
         [f"มีกรณีทรัพย์สินของทางราชการเสียหายภายในอาคารเรียนรวม",
          f"จึงแต่งตั้ง {P.full} เป็นกรรมการสอบข้อเท็จจริง ร่วมกับ {Q.full} และรายงานผลภายใน 30 วัน"]),
        ("ขอให้จัดส่งข้อมูลภาระงานประจำภาคเรียน",
         [f"งานบริหารบุคคลรวบรวมข้อมูลภาระงานสอนของคณาจารย์เพื่อใช้ในการประเมินผลการปฏิบัติราชการ",
          f"จึงขอให้ {P.full} จัดส่งแบบรายงานภาระงานภายในวันที่กำหนด"]),
        ("แต่งตั้งคณะกรรมการจัดทำแผนปฏิบัติราชการประจำปี",
         [f"เพื่อให้การจัดทำแผนปฏิบัติราชการประจำปีงบประมาณ 2570 เป็นไปตามกรอบเวลาที่กำหนด",
          f"จึงแต่งตั้ง {P.full} เป็นกรรมการและเลขานุการ"]),
    ])


SNIP_B = {"academic_services": o_academic, "arts_culture": o_arts, "scholarly_work": o_scholarly,
          "student_development": o_student, "miscellaneous": o_misc}


def o_joint(r, P, Q, ext, labs):
    t, rs, h, ev = r.choice(TOPICS_B), r.choice(RES_B), r.choice(HERIT_B), r.choice(EVENTS_B)
    J = {
        ("academic_services", "student_development"): (
            f"ขออนุญาตนำนักศึกษาจัดคลินิกเทคโนโลยีให้ชุมชน",
            [f"นักศึกษาชั้นปีที่ 2 จะให้บริการซ่อมและตั้งค่าอุปกรณ์คอมพิวเตอร์แก่ประชาชนใน{ext}",
             f"โดยมี {P.full} ดูแลการปฏิบัติงานของนักศึกษาและให้คำปรึกษาด้าน{t}แก่ชาวบ้าน"]),
        ("arts_culture", "scholarly_work"): (
            f"ขอให้ส่งบทความวิจัยเรื่อง{h}เพื่อตีพิมพ์",
            [f"ผลการศึกษาเชิงประวัติศาสตร์ของ{h}โดย {P.full} ได้รับการคัดเลือกให้ตีพิมพ์ในวารสารศิลปวัฒนธรรม",
             f"จึงขอให้ปรับแก้ต้นฉบับและส่งภาพประกอบที่ใช้บันทึกมรดกวัฒนธรรมดังกล่าว"]),
        ("academic_services", "arts_culture"): (
            f"เชิญเป็นที่ปรึกษาการพัฒนาแหล่งท่องเที่ยวเชิงวัฒนธรรม",
            [f"{ext}ต้องการพัฒนา{h}เป็นแหล่งเรียนรู้และท่องเที่ยวเชิงวัฒนธรรมของชุมชน",
             f"จึงขอเชิญ {P.full} ให้คำปรึกษาแก่ชุมชนในการอนุรักษ์และนำเสนอคุณค่าทางวัฒนธรรม"]),
        ("scholarly_work", "student_development"): (
            f"อนุมัติให้นักศึกษาช่วยวิจัยภายใต้การกำกับของอาจารย์",
            [f"โครงการวิจัยเรื่อง {rs} ของ {P.full} ได้รับอนุมัติให้จ้างนักศึกษาช่วยวิจัย {r.randint(2, 4)} คน",
             f"เพื่อให้นักศึกษาได้ฝึกทักษะการวิจัย อาจารย์ต้องจัดอบรมและติดตามการทำงานของนักศึกษาทุกสัปดาห์"]),
    }
    k = tuple(sorted(labs))
    if k in J:
        return J[k]
    parts = [SNIP_B[l](r, P, Q, ext) for l in labs]
    return " และ".join(p[0] for p in parts), sum((p[1] for p in parts), [])


O_JOINT_KEYS = [("academic_services", "student_development"), ("arts_culture", "scholarly_work"),
                ("academic_services", "arts_culture"), ("scholarly_work", "student_development")]

# ------------------------------------------------------------------ AMB: hard negatives, implicit cues, 3-label
def amb_item(r, P, Q, ext):
    fe, cr, rs, t, cp = r.choice(FESTIVALS), r.choice(CRAFTS), r.choice(RES), r.choice(TOPICS), r.choice(COMPS)
    items = [
        # hard negatives: topic words of another category, administrative activity -> miscellaneous
        (["miscellaneous"], "hard_negative", f"แต่งตั้งคณะกรรมการตรวจรับพัสดุชุดการแสดงสำหรับ{fe}",
         [f"มหาวิทยาลัยจัดซื้อชุดการแสดงและอุปกรณ์ประกอบฉากสำหรับ{fe} ตามใบสั่งซื้อเลขที่ {r.randint(10, 99)}/2569",
          f"จึงแต่งตั้ง {P.full} เป็นกรรมการตรวจรับพัสดุ ตรวจนับจำนวนและคุณลักษณะให้ถูกต้องตามสัญญา"]),
        (["miscellaneous"], "hard_negative", "แต่งตั้งกรรมการคุมสอบคัดเลือกบุคคลเข้าศึกษา",
         [f"มหาวิทยาลัยกำหนดสอบข้อเขียนคัดเลือกบุคคลเข้าศึกษาระดับปริญญาตรี ประจำปีการศึกษา 2570",
          f"จึงแต่งตั้ง {P.full} เป็นกรรมการคุมสอบประจำห้องสอบตามผังที่แนบ"]),
        (["miscellaneous"], "hard_negative", "ขอเชิญประชุมชี้แจงระเบียบการเบิกจ่ายเงินทุนวิจัย",
         [f"สถาบันวิจัยและพัฒนาจะชี้แจงระเบียบการเบิกจ่ายเงินอุดหนุนการวิจัยฉบับใหม่ให้แก่บุคลากร",
          f"จึงขอเชิญ {P.full} เข้าร่วมประชุม ณ {r.choice(PLACES)}"]),
        (["miscellaneous"], "hard_negative", f"ขอความร่วมมือจัดเวรอำนวยความสะดวกด้านการจราจรใน{fe}",
         [f"ในช่วงการจัด{fe} คาดว่าจะมีผู้มาร่วมงานจำนวนมาก",
          f"จึงขอให้ {P.full} ปฏิบัติหน้าที่เวรอำนวยความสะดวกด้านการจราจรและที่จอดรถบริเวณประตูทางเข้า"]),
        # scholarly only although community / students are mentioned
        (["scholarly_work"], "hard_negative", "ขออนุญาตเก็บข้อมูลแบบสอบถามในพื้นที่เพื่อการวิจัย",
         [f"{P.full} ดำเนินการวิจัยเรื่อง {rs} และต้องเก็บข้อมูลจากครัวเรือนใน{ext}",
          f"จึงขออนุญาตเข้าพื้นที่เพื่อเก็บแบบสอบถาม โดยไม่มีการจัดอบรมหรือกิจกรรมใดกับชุมชน"]),
        (["scholarly_work"], "hard_negative", "แต่งตั้งกรรมการสอบโครงร่างวิทยานิพนธ์ระดับบัณฑิตศึกษา",
         [f"นักศึกษาปริญญาโทเสนอโครงร่างวิทยานิพนธ์เรื่อง {rs}",
          f"จึงแต่งตั้ง {P.full} เป็นกรรมการสอบโครงร่าง ร่วมกับ {Q.full}"]),
        # implicit cues: category must be inferred from the activity, no category keywords
        (["academic_services"], "implicit", "ขอความอนุเคราะห์ตรวจสอบระบบเครือข่ายของโรงพยาบาลส่งเสริมสุขภาพตำบล",
         [f"ระบบเครือข่ายของโรงพยาบาลส่งเสริมสุขภาพตำบลในสังกัด{ext}ขัดข้องบ่อยครั้ง",
          f"จึงขอความอนุเคราะห์ {P.full} ช่วยตรวจสอบและแนะนำแนวทางแก้ไขแก่เจ้าหน้าที่"]),
        (["student_development"], "implicit", "ขอให้เขียนหนังสือรับรองและติดตามนักศึกษาฝึกงาน",
         [f"นักศึกษาในความดูแลของ {P.full} ขอเข้าฝึกงาน ณ {ext} ช่วงปิดภาคเรียน",
          f"จึงขอให้จัดทำหนังสือรับรองความประพฤติและติดตามผลการฝึกงานจนเสร็จสิ้น"]),
        (["arts_culture"], "implicit", f"ขอเชิญร่วมขบวนเทียนและถวายผ้าป่า",
         [f"ชุมชนรอบมหาวิทยาลัยร่วมกับคณะจัดกิจกรรมถวายผ้าป่าและแห่เทียนเข้าพรรษา",
          f"จึงขอเชิญ {P.full} ร่วมขบวนและเป็นผู้แทนคณะถวายผ้าป่า"]),
        # three-label activities
        (["academic_services", "arts_culture", "student_development"], "three_label",
         f"ขออนุญาตนำนักศึกษาจัดอบรม{cr}ให้โรงเรียนในชุมชน",
         [f"{P.full} จะนำนักศึกษาชั้นปีที่ 3 จำนวน {r.randint(10, 25)} คน ไปจัดอบรมการสืบสาน{cr}ให้นักเรียนของ{ext}",
          f"กิจกรรมนี้เป็นทั้งการบริการวิชาการ การอนุรักษ์วัฒนธรรม และการพัฒนาทักษะของนักศึกษา"]),
        (["academic_services", "scholarly_work", "student_development"], "three_label",
         "ขออนุมัติโครงการวิจัยเชิงปฏิบัติการร่วมกับชุมชนโดยมีนักศึกษาร่วมดำเนินงาน",
         [f"{P.full} เสนอโครงการวิจัยเรื่อง {rs} ซึ่งจะทดลองใช้งานจริงและอบรมการใช้งานให้แก่{ext}",
          f"โดยมีนักศึกษาโครงงานร่วมเก็บข้อมูลและพัฒนาระบบภายใต้การกำกับของอาจารย์"]),
        (["arts_culture", "scholarly_work", "student_development"], "three_label",
         f"แต่งตั้งที่ปรึกษานักศึกษาในโครงการวิจัยดิจิทัลมรดก{cr}",
         [f"นักศึกษาได้รับทุนทำโครงงานวิจัยการจัดเก็บ{cr}ในรูปแบบดิจิทัล",
          f"จึงแต่งตั้ง {P.full} เป็นอาจารย์ที่ปรึกษา ดูแลการบันทึกองค์ความรู้ทางวัฒนธรรมและการเขียนรายงานวิจัย"]),
    ]
    return r.choice(items)


# ------------------------------------------------------------------ document assembly (layouts)
def pick_layout(rng, subj, body, ext):
    """Choose a layout that fits the content: orders appoint/assign/approve, external letters come from the
    external unit that makes the request, everything can be an internal memo."""
    opts = ["memo"]
    if subj.startswith(("แต่งตั้ง", "มอบหมาย", "อนุมัติ")):
        opts += ["order", "order"]
    if ext in body[0] and subj.startswith(("ขอ", "เชิญ")):
        opts += ["letter", "letter"]
    return rng.choice(opts)


SIGNER = {"memo": ["คณบดี", "ผู้อำนวยการ", "หัวหน้าสาขาวิชา", "รองอธิการบดีฝ่ายวิชาการ"],
          "order": ["อธิการบดี", "รองอธิการบดีฝ่ายบริหาร ปฏิบัติราชการแทนอธิการบดี"],
          "letter": ["นายกองค์การบริหารส่วนตำบล", "ผู้อำนวยการโรงเรียน", "นายกเทศมนตรีตำบล"]}
def assemble(i, rng, subset):
    P, Q, sign = Person(rng, True), Person(rng, True), Person(rng, True)
    ext = rng.choice(UNITS_EXT)
    phenomenon = "in_template"
    if subset == "ID":
        return G.make_doc(i, rng) + ("in_template", "memo")
    if subset == "OOT":
        u = rng.random()
        labs = [rng.choice(LABELS)] if u < 0.70 else list(rng.choice(O_JOINT_KEYS))
        subj, body = o_joint(rng, P, Q, ext, labs) if len(labs) > 1 else SNIP_B[labs[0]](rng, P, Q, ext)
        phenomenon = "new_wording"
        layout = pick_layout(rng, subj, body, ext)
    else:  # AMB
        labs, phenomenon, subj, body = amb_item(rng, P, Q, ext)
        layout = pick_layout(rng, subj, body, ext)
    d = date(2026, 1, 1) + timedelta(days=rng.randint(0, 340))
    pii = [("NAME", P.full), ("NAME", Q.full), ("NAME", sign.full)]
    phone = f"0{rng.randint(53, 56)}-{rng.randint(100, 999)}-{rng.randint(100, 999)}"
    if layout == "memo":
        sender = rng.choice(UNITS_INT)
        docno = f"{CODES_INT[sender]}/{rng.randint(1, 2999)}"
        head = [("H", "บันทึกข้อความ"), ("L", f"ส่วนราชการ  {sender}  โทร. {phone}"),
                ("L", f"ที่  {docno}    วันที่  {thai_date(d)}"), ("L", f"เรื่อง  {subj}"),
                ("L", f"เรียน  {rng.choice(['คณบดีคณะเทคโนโลยีอุตสาหกรรม', 'อธิการบดี', 'ผู้อำนวยการสถาบันวิจัยและพัฒนา'])}"), ("B", "")]
        close = ["จึงเรียนมาเพื่อโปรดพิจารณา"]
    elif layout == "order":   # unseen layout: university order; number has no unit code
        sender = UNI
        docno = f"{rng.randint(100, 3999)}/2569"
        head = [("H", f"คำสั่ง{UNI}"), ("L", f"ที่  {docno}"), ("L", f"เรื่อง  {subj}"), ("B", "")]
        close = [f"ทั้งนี้ ตั้งแต่บัดนี้เป็นต้นไป", f"สั่ง ณ วันที่  {thai_date(d)}"]
        pii = pii  # phone not printed in orders
    else:                     # unseen layout: external letter with address block, date under the number
        sender = ext
        docno = f"{rng.choice(['ชม', 'ลป', 'นน', 'พย'])} {rng.randint(1000, 9999)}/{rng.randint(1, 999)}"
        head = [("H", ext), ("L", f"ที่  {docno}"), ("L", f"ถนนพหลโยธิน ตำบลสบตุ๋ย อำเภอเมือง โทร. {phone}"),
                ("L", f"{thai_date(d)}"), ("L", f"เรื่อง  {subj}"), ("L", f"เรียน  อธิการบดี{UNI}"), ("B", "")]
        close = ["จึงเรียนมาเพื่อโปรดพิจารณาให้ความอนุเคราะห์ด้วย จะขอบคุณยิ่ง"]
    if layout != "order":
        pii.append(("PHONE", phone))
    lines = list(head) + [("P", s) for s in body]
    decoy = None
    if rng.random() < 0.35:
        decoy = checksum_id(rng, valid=False)
        lines.append(("P", f"ทั้งนี้ ให้เบิกจ่ายจากรหัสงบประมาณ {decoy} ตามระเบียบที่เกี่ยวข้อง"))
    lines += [("P", c) for c in close] + [("B", ""), ("S", f"({sign.full})"),
                                         ("S", rng.choice(SIGNER[layout]))]
    pages = [lines]
    if rng.random() < 0.3:
        p2 = [("H", "บัญชีรายชื่อแนบท้าย"), ("B", "")]
        for k in range(rng.randint(3, 6)):
            pp = Person(rng, rng.random() < 0.5); shown = fmt_id(checksum_id(rng, True), rng)
            p2 += [("L", f"{k + 1}. {pp.full}"), ("L", f"     เลขประจำตัวประชาชน {shown}")]
            pii += [("NAME", pp.full), ("CID", shown)]
        pages.append(p2)
    meta = {"doc_number": docno, "doc_date": d.isoformat(), "sender": sender, "subject": subj}
    return sorted(labs), meta, pages, pii, decoy, phenomenon, layout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["ID", "OOT", "AMB"], required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fonts", default="fonts")
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(f"{a.out}/pdfs", exist_ok=True); os.makedirs(f"{a.out}/gt", exist_ok=True)
    fonts = (os.path.join(a.fonts, "Sarabun-Regular.ttf"), os.path.join(a.fonts, "Sarabun-Bold.ttf"))
    rows, piirows = [], []
    pre = {"ID": "I", "OOT": "O", "AMB": "A"}[a.set]
    for i in range(1, a.n + 1):
        did = f"{pre}{i:03d}"
        labs, meta, pages, pii, decoy, phen, layout = assemble(i, rng, a.set)
        level = rng.choices([0, 1, 2], weights=[30, 50, 20])[0]
        ims, angles = [], []
        for pno, pl in enumerate(pages, 1):
            if a.no_render:
                continue
            img, gt = render_page(pl, fonts, rng)
            dimg, ang = degrade(img, rng, level)
            ims.append(dimg.convert("L")); angles.append(round(ang, 3))
            with open(f"{a.out}/gt/{did}_p{pno}.txt", "w", encoding="utf-8") as fh:
                fh.write("\n".join(gt))
        if ims:
            ims[0].save(f"{a.out}/pdfs/{did}.pdf", save_all=True, append_images=ims[1:], resolution=DPI)
        rows.append({"file_name": f"{did}.pdf", **{l: int(l in labs) for l in LABELS}, **meta, "pages": len(pages),
                     "degradation": ["clean", "medium", "heavy"][level], "skew_deg": angles[0] if angles else 0,
                     "subset": a.set, "phenomenon": phen, "layout": layout})
        piirows.append({"doc_id": did, "entities": [{"type": t, "text": s} for t, s in pii], "decoy_13digit": decoy,
                        "keep": [meta["doc_number"]]})
    with open(f"{a.out}/labels.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    with open(f"{a.out}/pii_gold.jsonl", "w", encoding="utf-8") as fh:
        for r in piirows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("done", a.set, len(rows))


if __name__ == "__main__":
    main()
