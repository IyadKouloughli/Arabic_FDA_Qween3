#!/usr/bin/env python3
"""Generate diverse, human-style router and retrieval evaluation queries.

Needs no database. Retrieval gold is stored as text anchors / chapter titles and
is resolved to record ids later by validate_eval_gold.py.
"""
import argparse
import collections
import json
import pathlib
import random

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
CHAPTERS_SEED = PROJECT_ROOT / "data" / "eval_chapters.json"

BUK, MUS, ABD = "Sahih al-Bukhari", "Sahih Muslim", "Sunan Abi Dawud"
TIR, NAS, IBM = "Jami` at-Tirmidhi", "Sunan an-Nasa'i", "Sunan Ibn Majah"

# Arabic names a user may type (genitive forms, usable after "في" / "من").
BOOK_NAMES = {
    BUK: ["صحيح البخاري", "البخاري", "صحيح الإمام البخاري"],
    MUS: ["صحيح مسلم", "مسلم"],
    ABD: ["سنن أبي داود", "أبي داود"],
    TIR: ["جامع الترمذي", "سنن الترمذي", "الترمذي"],
    NAS: ["سنن النسائي", "النسائي"],
    IBM: ["سنن ابن ماجه", "ابن ماجه"],
}
BOOK_SHORT = {BUK: "البخاري", MUS: "مسلم", ABD: "أبي داود",
              TIR: "الترمذي", NAS: "النسائي", IBM: "ابن ماجه"}
BOOK_NOISY = {BUK: ["بخاري", "البخارى"], MUS: ["صحيح مسلم"], ABD: ["ابو داود", "ابي داود"],
              TIR: ["ترمذي", "الترمذى"], NAS: ["نسائي", "النسايي"],
              IBM: ["ابن ماجة", "ابن ماجا"]}

# (key, quote, anchors, meaning, misremembered wording, books where it is (very likely) present)
H = [
    ("niyyah", "إنما الأعمال بالنيات", ["إنما الأعمال بالنيات", "إنما الأعمال بالنية"],
     "عن أن الأعمال تقبل بحسب النوايا", "الاعمال بالنيه ولكل واحد ما نوى", [BUK, MUS, ABD, TIR, NAS, IBM]),
    ("sibab", "سباب المسلم فسوق وقتاله كفر", ["سباب المسلم فسوق"],
     "عن تحريم سب المسلم وقتاله", "سب المسلم فسق وقتاله كفر", [BUK, MUS, TIR, NAS, IBM]),
    ("quran_opinion", "من قال في كتاب الله برأيه فأصاب فقد أخطأ", ["برأيه فأصاب فقد أخطأ"],
     "عن تفسير القرآن بالرأي دون علم", "من تكلم في القرآن بغير علم فأصاب فقد أخطأ", [ABD, TIR]),
    ("love_brother", "لا يؤمن أحدكم حتى يحب لأخيه ما يحب لنفسه", ["حتى يحب لأخيه ما يحب لنفسه"],
     "عن أن كمال الإيمان أن تحب لأخيك ما تحب لنفسك", "لا يكمل ايمان احدكم حتى يحب لاخيه ما يحب لنفسه", [BUK, TIR, NAS]),
    ("nasihah", "الدين النصيحة", ["الدين النصيحة"],
     "عن أن النصيحة هي أصل الدين", "الدين هو النصيحة لله ولرسوله", [MUS, ABD, NAS, TIR]),
    ("good_speech", "من كان يؤمن بالله واليوم الآخر فليقل خيرا أو ليصمت",
     ["فليقل خيرا أو ليصمت", "فليقل خيرا أو ليسكت"],
     "عن أن المؤمن يتكلم بخير أو يصمت", "من آمن بالله واليوم الآخر فليتكلم خيرا أو يسكت", [MUS, TIR]),
    ("purity", "الطهور شطر الإيمان", ["الطهور شطر الإيمان"],
     "عن فضل الطهارة وأنها نصف الإيمان", "الطهارة شطر الايمان", [MUS, TIR, IBM]),
    ("muslim_def", "المسلم من سلم المسلمون من لسانه ويده", ["من سلم المسلمون من لسانه ويده"],
     "عن صفة المسلم الحقيقي الذي يسلم الناس من أذاه", "المسلم من سلم الناس من لسانه ويده", [BUK, MUS, TIR, NAS]),
    ("leave_useless", "من حسن إسلام المرء تركه ما لا يعنيه", ["تركه ما لا يعنيه"],
     "عن ترك ما لا يفيد من علامات حسن الإسلام", "من علامة حسن اسلام المرء ترك ما لا يعنيه", [TIR, IBM]),
    ("two_words", "كلمتان خفيفتان على اللسان ثقيلتان في الميزان", ["كلمتان خفيفتان على اللسان"],
     "عن كلمتين يسيرتين في النطق عظيمتين في الأجر", "كلمتين خفيفتين على اللسان ثقيلتين في الميزان", [BUK, MUS, TIR, IBM]),
    ("merciful", "الراحمون يرحمهم الرحمن", ["الراحمون يرحمهم الرحمن"],
     "عن أن الله يرحم من يرحم الناس", "الرحماء يرحمهم الله", [ABD, TIR]),
    ("strong", "ليس الشديد بالصرعة", ["ليس الشديد بالصرعة"],
     "عن أن القوي هو من يملك نفسه عند الغضب", "ليس القوي بالصرعة", [BUK, MUS]),
    ("cheat", "من غشنا فليس منا", ["من غشنا فليس منا"],
     "عن تحريم الغش في البيع والمعاملات", "من غشنا ليس منا", [MUS, IBM]),
    ("fear_allah", "اتق الله حيثما كنت وأتبع السيئة الحسنة تمحها", ["اتق الله حيثما كنت"],
     "عن اتباع السيئة بالحسنة لتمحوها", "اتق الله اينما كنت واتبع السيئة الحسنة تمحها", [TIR]),
    ("good_word", "الكلمة الطيبة صدقة", ["الكلمة الطيبة صدقة"],
     "عن أن الكلام الطيب صدقة", "الكلمة الحلوة صدقة", [BUK, MUS]),
    ("smile", "تبسمك في وجه أخيك لك صدقة", ["تبسمك في وجه أخيك"],
     "عن الابتسامة في وجه الأخ وأنها صدقة", "ابتسامتك في وجه اخيك صدقة", [TIR]),
    ("knowledge_path", "من سلك طريقا يلتمس فيه علما سهل الله له به طريقا إلى الجنة",
     ["من سلك طريقا يلتمس فيه علما"],
     "عن فضل طلب العلم وأنه يسهل طريق الجنة", "من سلك طريق العلم سهل الله له طريق الجنة", [MUS, TIR]),
    ("dont_anger", "أوصني قال لا تغضب", ["أوصني قال لا تغضب", "قال لا تغضب"],
     "عن الرجل الذي طلب وصية فأوصاه النبي بترك الغضب", "اوصني يا رسول الله قال لا تغضب", [BUK, TIR]),
    ("continuing_charity", "إذا مات الإنسان انقطع عنه عمله إلا من ثلاثة",
     ["انقطع عنه عمله إلا من ثلاثة", "انقطع عمله إلا من ثلاث"],
     "عن الأعمال التي يستمر أجرها بعد موت الإنسان", "اذا مات الانسان انقطع عمله الا من ثلاث", [MUS, ABD, TIR, NAS]),
    ("five_pillars", "بني الإسلام على خمس", ["بني الإسلام على خمس"],
     "عن أركان الإسلام الخمسة", "بني الاسلام على خمسة اركان", [BUK, MUS, TIR, NAS]),
    ("fajr_protection", "من صلى الصبح فهو في ذمة الله", ["فهو في ذمة الله"],
     "عن حماية الله لمن صلى الفجر", "من صلى الفجر فهو في حماية الله", [MUS, TIR, IBM]),
    ("no_harm", "لا ضرر ولا ضرار", ["لا ضرر ولا ضرار"],
     "عن منع الإضرار بالنفس وبالغير", "لا ضرر ولا اضرار", [IBM]),
    ("halal_clear", "الحلال بين والحرام بين", ["الحلال بين والحرام بين"],
     "عن وضوح الحلال والحرام وما بينهما من المشتبهات", "الحلال واضح والحرام واضح", [BUK, MUS, TIR, NAS, IBM]),
    ("change_evil", "من رأى منكم منكرا فليغيره بيده", ["من رأى منكم منكرا فليغيره بيده"],
     "عن تغيير المنكر باليد ثم باللسان ثم بالقلب", "من راى منكرا فليغيره بيده", [MUS]),
    ("belly", "ما ملأ آدمي وعاء شرا من بطن", ["ما ملأ آدمي وعاء شرا من بطن"],
     "عن ذم الإسراف في الأكل وأن البطن شر وعاء", "ما ملا ابن ادم وعاء اشر من بطنه", [TIR, IBM]),
    ("consistent_deeds", "أحب الأعمال إلى الله تعالى أدومها وإن قل",
     ["أحب الأعمال إلى الله تعالى أدومها", "أحب الأعمال إلى الله عز وجل أدومه"],
     "عن أن العمل القليل الدائم أحب إلى الله", "احب الاعمال الى الله ادومها ولو قلت", [MUS, NAS]),
    ("learn_quran", "خيركم من تعلم القرآن وعلمه", ["خيركم من تعلم القرآن وعلمه"],
     "عن فضل تعلم القرآن وتعليمه", "افضلكم من تعلم القران وعلمه", [BUK, ABD, TIR]),
    ("fiqh", "من يرد الله به خيرا يفقهه في الدين", ["يفقهه في الدين"],
     "عن أن من أراد الله به خيرا جعله فقيها في الدين", "من يرد الله به خيرا فقهه في الدين", [BUK, MUS, TIR]),
    ("arrogance", "لا يدخل الجنة من كان في قلبه مثقال ذرة من كبر", ["مثقال ذرة من كبر"],
     "عن تحريم الكبر وأنه يمنع دخول الجنة", "لا يدخل الجنة من في قلبه ذرة كبر", [MUS, TIR]),
    ("ihsan_everything", "إن الله كتب الإحسان على كل شيء", ["إن الله كتب الإحسان على كل شيء"],
     "عن الإحسان في كل شيء حتى في القتل والذبح", "ان الله كتب الاحسان في كل شيء", [TIR]),
]

TOPICS = ["الصلاة", "الصيام", "الزكاة", "الحج", "الوضوء", "بر الوالدين", "الصدق", "الجار",
          "طلب العلم", "الرحمة", "الغضب", "الدعاء", "الذكر", "الصدقة", "الصبر", "التوبة"]

NUMS = [  # (limit, phrases)
    (1, ["حديثا", "حديثا واحدا"]),
    (2, ["حديثين"]),
    (3, ["3 أحاديث", "ثلاثة أحاديث", "٣ أحاديث"]),
    (4, ["4 أحاديث", "أربعة أحاديث"]),
    (5, ["5 أحاديث", "خمسة أحاديث", "٥ أحاديث"]),
    (7, ["سبعة أحاديث"]),
    (10, ["10 أحاديث", "عشرة أحاديث", "١٠ أحاديث"]),
]
NUM_CAP = (10, ["20 حديثا", "عشرين حديثا"])         # spec: limit is capped at 10
NUM_UNSPEC = (3, ["أحاديث", "بعض الأحاديث"])         # plural without a number -> default 3

GRADE_ADJ = {"sahih": ("صحيحا", "صحيحين", "صحيحة"), "hasan": ("حسنا", "حسنين", "حسنة"),
             "daif": ("ضعيفا", "ضعيفين", "ضعيفة")}

Q_QUOTE = ["{HT}", "أريد الحديث الذي فيه {HT}", "ما هو الحديث الذي نصه {HT}", "أين أجد حديث {HT}",
           "ابحث لي عن حديث {HT}", "أعطني الحديث الكامل: {HT}", "هات لي حديث {HT}",
           "ما نص حديث {HT} كاملا؟", "حديث {HT}", "أريد معرفة الحديث الذي أوله {HT}"]
Q_MEANING = ["حديث {HT}", "أريد حديثا {HT}", "هل يوجد حديث {HT}؟", "ابحث لي عن حديث {HT}",
             "ما هو الحديث الذي يتحدث {HT}", "أعطني الحديث الذي يتكلم {HT}", "ما الحديث الوارد {HT}؟"]
Q_GRADE = ["ما صحة حديث {HT}", "ما درجة حديث {HT}", "هل حديث {HT} صحيح؟", "ما حكم حديث {HT}",
           "هل حديث {HT} ضعيف؟", "أريد معرفة درجة حديث {HT}", "ما مدى صحة هذا الحديث: {HT}",
           "هل هذا الحديث ثابت؟ {HT}", "{HT} ما درجة هذا الحديث؟"]
Q_BOOK = ["في أي كتاب ورد حديث {HT}", "من أخرج حديث {HT}", "في أي كتب يوجد حديث {HT}",
          "ما الكتب التي ذكرت حديث {HT}", "أين ورد حديث {HT} من كتب الحديث", "من أي كتاب هذا الحديث: {HT}"]
Q_CHAPTER = ["في أي باب ورد حديث {HT}", "ما اسم الباب الذي فيه حديث {HT}", "تحت أي باب جاء حديث {HT}",
             "ما هو باب حديث {HT}"]
COMB_LEAD = ["أريد حديث", "هات لي حديث", "ابحث لي عن حديث", "أعطني حديث"]
PART = {"grade": ["درجته", "صحته", "حكمه"],
        "book": ["الكتب التي ورد فيها", "اسم الكتاب", "الكتاب الذي ورد فيه"],
        "chapter": ["الباب الذي ورد فيه", "اسم الباب", "الباب"]}
SUBSETS = [("grade",), ("book",), ("chapter",), ("grade", "book"), ("grade", "chapter"),
           ("book", "chapter"), ("grade", "book", "chapter")]
BF_FIND = ["في {BK}: {HT}", "{HT} من {BK}", "أريد حديث {HT} في {BK}", "هل يوجد حديث {HT} في {BK}؟"]
BF_GRADE = ["ما درجة حديث {HT} في {BK}", "هل حديث {HT} الذي في {BK} صحيح؟", "ما حكم حديث {HT} في {BK}"]
BF_BOOKCHECK = ["هل حديث {HT} موجود في {BK}؟", "هل ورد حديث {HT} في {BK}؟"]
DIALECT_FIND = ["ابغى حديث {HT}", "عايز حديث {HT}", "بدي حديث {HT}", "عطيني حديث {HT}",
                "ممكن تجيبلي حديث {HT}", "نحب حديث {HT}"]
DIALECT_GRADE = ["شو درجة حديث {HT}", "واش هي درجة حديث {HT}", "حديث {HT} صحيح ولا ضعيف؟",
                 "ايش حكم حديث {HT}", "نحب نعرف درجة حديث {HT}"]
DIALECT_BOOK = ["حديث {HT} هذا في أي كتاب موجود", "وين لقيت حديث {HT} في أي كتاب"]
DIALECT_CHAPTER = ["حديث {HT} تحت أي باب"]

LIST_BOOK = ["أعطني {N} من {BK}", "قم بإعطائي {N} من {BK}", "هات لي {N} من {BK}",
             "أريد {N} من {BK}", "اعرض لي {N} من كتاب {SH}"]
TOPIC_Q = ["أعطني {N} عن {T}", "قم بإعطائي {N} عن {T} من كتاب {SH}", "أريد {N} عن {T} في {BK}",
           "هات {N} عن {T} من {BK}"]
CHAPTER_Q = ["أعطني {N} من {CH}", "قم بإعطائي {N} من {CH} في {BK}", "هات {N} من {CH} من {BK}",
             "أريد {N} من {CH}", "ما الأحاديث الواردة في {CH}", "اعرض لي {N} من {CH} في كتاب {SH}"]

CLARIFY = [  # (query, note)
    ("مرحبا", "chit-chat"), ("السلام عليكم", "chit-chat"), ("كيف حالك؟", "chit-chat"),
    ("من أنت؟", "chit-chat"), ("شكرا لك", "chit-chat"), ("ما هو الطقس اليوم؟", "unrelated"),
    ("اكتب لي قصيدة عن الوطن", "unrelated"),
    ("ما حكم الموسيقى في الإسلام؟", "fatwa question, not supported"),
    ("هل يجوز الصلاة بدون وضوء؟", "fatwa question, not supported"),
    ("هل الغيبة تفطر الصائم؟", "fatwa question, not supported"),
    ("كيف أصلي صلاة الاستخارة؟", "fiqh how-to, not supported"),
    ("أعطني أحاديث أبي هريرة", "narrator query: out of scope in v1"),
    ("أريد الأحاديث التي رواها ابن عمر عن النبي", "narrator query: out of scope in v1"),
    ("من هم رواة حديث إنما الأعمال بالنيات؟", "narrator chain question: out of scope in v1"),
    ("ما هو سند حديث الدين النصيحة؟", "narrator chain question: out of scope in v1"),
    ("أحاديث عائشة رضي الله عنها", "narrator query: out of scope in v1"),
    ("حديث", "too vague"), ("أعطني حديث", "too vague"), ("أريد حديثا", "too vague"),
    ("أحاديث", "too vague"), ("أعطني أحاديث", "too vague (no book/topic/chapter)"),
    ("هات 3 أحاديث", "no book/topic/chapter given"),
    ("أريد 5 أحاديث", "no book/topic/chapter given"),
    ("ما درجته؟", "grade of what? no hadith given"), ("وما صحته؟", "no referent"),
    ("هل هو صحيح؟", "no referent"), ("في أي كتاب؟", "no referent"),
    ("في أي باب؟", "no referent"), ("ما درجة الحديث في البخاري", "grade of which hadith? only a book given"),
    ("الصلاة", "single word, no request"), ("البخاري", "single word, no request"),
    ("صحيح", "single word"), ("؟؟؟", "no content"), ("...", "no content"),
    ("اشرح لي معنى الحديث", "no hadith given + explanation not supported"),
    ("ماذا قال النبي عن كل شيء", "far too broad"),
    ("أعطني حديثا ضعيفا", "only a grade given, no book/topic: ask which book or topic"),
]

MEDIUM = [  # (query, ht, accept, book, limit, note)
    ("حديث النية", "النية", ["النية", "حديث النية"], None, 1, "bare topic, few words"),
    ("أحاديث الصيام من مسلم", "الصيام", ["الصيام", "أحاديث الصيام"], MUS, 3, "no verb, plural without number"),
    ("حديث الصلاة في البخاري", "الصلاة", ["الصلاة", "حديث الصلاة"], BUK, 1, "no verb"),
    ("أحاديث عن الصبر", "الصبر", ["الصبر", "عن الصبر"], None, 3, "plural without number"),
    ("بعض الأحاديث عن الرحمة من الترمذي", "الرحمة", ["الرحمة", "عن الرحمة"], TIR, 3, "no verb"),
    ("حديث عن الجار", "الجار", ["الجار", "عن الجار"], None, 1, "short topic"),
]

NOISE_PREFIX = ["لو سمحت ", "من فضلك ", "السلام عليكم ", "ممكن ", ""]

TASHKEEL_KEYBOARD = {"ق": "ف", "ف": "ق", "ك": "ل", "ل": "ك", "ن": "م", "م": "ن", "ض": "ص",
                     "ص": "ض", "ط": "ظ", "ظ": "ط", "ذ": "د", "د": "ذ", "ت": "ث", "ث": "ت",
                     "ب": "ن", "ر": "ز", "ز": "ر", "ع": "غ", "غ": "ع", "ح": "خ", "خ": "ح",
                     "س": "ش", "ش": "س"}


class Gen:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.rows = []
        self.seen = set()

    # ---------- helpers ----------
    def pick(self, seq):
        return seq[self.rng.randrange(len(seq))]

    def book_name(self, bk, noisy=False):
        names = BOOK_NOISY[bk] if noisy else BOOK_NAMES[bk]
        return self.pick(names)

    def num(self, allow_unspec=True):
        pool = NUMS + [NUM_CAP] + ([NUM_UNSPEC] if allow_unspec else [])
        limit, phrases = self.pick(pool)
        return min(limit, 10), self.pick(phrases)

    def partial(self, text):
        w = text.split()
        if len(w) < 5:
            return None
        lo = 4 if len(w) >= 6 else 3
        n = self.rng.randint(lo, min(6, len(w) - 1))
        s = self.rng.randint(0, len(w) - n)
        return " ".join(w[s:s + n])

    def corrupt(self, text, mode):
        w = text.split()
        if mode == 1:    # spelling slips: hamza / ta marbuta / alef maqsura
            t = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ؤ", "و").replace("ئ", "ي")
            t = " ".join(x[:-1] + "ه" if x.endswith("ة") else x for x in t.split())
            return t.replace("ى", "ي")
        if len(w) >= 4:  # mode 2: drop one inner word + one keyboard-neighbour typo
            del w[self.rng.randrange(1, len(w) - 1)]
        idx = [i for i, x in enumerate(w) if len(x) >= 4 and any(c in TASHKEEL_KEYBOARD for c in x[1:-1])]
        if idx:
            i = self.pick(idx)
            chars = list(w[i])
            pos = [j for j in range(1, len(chars) - 1) if chars[j] in TASHKEEL_KEYBOARD]
            j = self.pick(pos)
            chars[j] = TASHKEEL_KEYBOARD[chars[j]]
            w[i] = "".join(chars)
        return " ".join(w)

    def tatweel(self, text):
        w = text.split()
        idx = [i for i, x in enumerate(w) if len(x) >= 4]
        if not idx:
            return text
        non_connecting = set("اأإآدذرزوؤةىء")
        cand = [(i, j) for i in idx for j in range(1, len(w[i]) - 1) if w[i][j] not in non_connecting]
        if not cand:
            return text
        i, j = self.pick(cand)
        w[i] = w[i][:j + 1] + "ـ" + w[i][j + 1:]
        return " ".join(w)

    # ---------- row builder ----------
    def add(self, cat, query, intents, ht=None, accept=None, book=None, chapter=None, grade=None,
            limit=1, action="retrieve", clarity="clear", gold=None, note=None, chapter_accept=None):
        if query in self.seen:
            return False
        self.seen.add(query)
        exp = {"intents": None if action == "clarify" else intents, "hadith_text": ht,
               "hadith_text_accept": accept if accept is not None else ([ht] if ht else []),
               "filters": {"book": book, "chapter": chapter, "grade": grade},
               "limit": limit, "action": action}
        if chapter_accept:
            exp["chapter_accept"] = chapter_accept
        row = {"id": f"q{len(self.rows) + 1:04d}", "category": cat, "query": query,
               "clarity": clarity, "expected": exp,
               "checks": ["router"] + (["retrieval"] if gold else []), "gold": gold}
        if note:
            row["note"] = note
        self.rows.append(row)
        return True

    def anchor_gold(self, h, book=None):
        return {"type": "anchor", "anchor_any": h[2], "book": book}

    def kinds(self, h):
        base, meaning, manual = h[1], h[3], h[4]
        return {"base": base, "partial": self.partial(base) or base, "meaning": meaning,
                "manual": manual, "corrupt1": self.corrupt(base, 1), "corrupt2": self.corrupt(base, 2)}

    def carrier(self, kind, bank_quote=Q_QUOTE):
        return self.pick(Q_MEANING if kind == "meaning" else bank_quote)

    # ---------- generation ----------
    def run(self):
        self.user_examples()
        for i, h in enumerate(H):
            k = self.kinds(h)
            gold = self.anchor_gold(h)
            # find_hadith: quote / partial / meaning / misremembered / typo variants
            for kind in ("base", "partial", "meaning", "manual", "corrupt1", "corrupt2"):
                ht = k[kind]
                if kind != "base" and kind in ("partial", "corrupt1", "corrupt2") and ht == k["base"]:
                    continue
                q = self.carrier(kind).format(HT=ht)
                self.add(f"find_{kind}", q, ["find_hadith"], ht, gold=gold)
            cyc = ["base", "partial", "manual", "meaning"]
            # grade / book / chapter single questions
            for cat, bank, intent in (("grade", Q_GRADE, "grade"), ("book", Q_BOOK, "book"),
                                      ("chapter", Q_CHAPTER, "chapter")):
                off = {"grade": 0, "book": 1, "chapter": 2}[cat]
                kind = cyc[(i + off) % 4]
                ht = k[kind]
                self.add(f"{cat}_question", self.pick(bank).format(HT=ht),
                         ["find_hadith", intent], ht, gold=gold)
            # combined questions (all 7 subsets of grade/book/chapter, two per hadith)
            for sub in (SUBSETS[i % 7], SUBSETS[(i + 3) % 7]):
                kind = cyc[(i + len(sub)) % 4]
                ht = k[kind]
                parts = [self.pick(PART[p]) for p in sub]
                self.rng.shuffle(parts_order := list(range(len(parts))))
                order = [sub[j] for j in parts_order]
                parts = [self.pick(PART[p]) for p in order]
                joined = " و".join(parts)
                style = self.pick("ABC")
                lead = self.pick(COMB_LEAD)
                if style == "A":
                    q = f"{lead} {ht} مع {joined}"
                elif style == "B":
                    q = f"{lead} {ht} وأخبرني عن {joined}"
                else:
                    q = f"{ht} أريد الحديث الكامل مع {joined}"
                self.add("combined", q, ["find_hadith"] + list(order), ht, gold=gold,
                         note="intents order is not significant")
            # book-filtered find / grade / book-check (only books where it very likely exists)
            bk = self.pick(h[5])
            ht = k[cyc[i % 4]]
            self.add("book_filtered_find", self.pick(BF_FIND).format(HT=ht, BK=self.book_name(bk)),
                     ["find_hadith"], ht, book=bk, gold=self.anchor_gold(h, bk))
            if i % 2 == 0:
                bk2 = self.pick(h[5])
                ht = k[cyc[(i + 1) % 4]]
                self.add("book_filtered_grade", self.pick(BF_GRADE).format(HT=ht, BK=self.book_name(bk2)),
                         ["find_hadith", "grade"], ht, book=bk2, gold=self.anchor_gold(h, bk2))
            if i % 3 != 0:
                bk3 = self.pick(h[5])
                ht = k[cyc[(i + 2) % 4]]
                self.add("book_check", self.pick(BF_BOOKCHECK).format(HT=ht, BK=self.book_name(bk3)),
                         ["find_hadith", "book"], ht, book=bk3, gold=self.anchor_gold(h, bk3))
        self.dialect_and_noise()
        self.lists()
        self.chapters()
        self.clarify_and_medium()
        return self.rows

    def user_examples(self):
        sib = next(h for h in H if h[0] == "sibab")
        qr = next(h for h in H if h[0] == "quran_opinion")
        self.add("user_example", "ما صحة حديث سباب المسلم فسوق و قتاله كفر", ["find_hadith", "grade"],
                 "سباب المسلم فسوق و قتاله كفر", gold=self.anchor_gold(sib), note="written by the project owner")
        self.add("user_example", "قم بإعطائي 5 أحاديث عن الصلاة من كتاب البخاري", ["find_hadith"],
                 "الصلاة", accept=["الصلاة", "عن الصلاة"], book=BUK, limit=5,
                 note="written by the project owner: topic + limit + book")
        self.add("user_example", "أريد منك إعطائي حديث من قال في القران فقط أخطا كالما و صحته",
                 ["find_hadith", "grade"], "من قال في القران فقط أخطا كالما", gold=self.anchor_gold(qr),
                 note="written by the project owner: wrong wording")

    def dialect_and_noise(self):
        kinds_cycle = ["base", "partial", "manual"]
        for i in range(30):
            h = H[(i * 7) % len(H)]
            k = self.kinds(h)
            ht = k[kinds_cycle[i % 3]]
            gold = self.anchor_gold(h)
            m = i % 4
            if m == 0:
                self.add("dialect", self.pick(DIALECT_FIND).format(HT=ht), ["find_hadith"], ht, gold=gold)
            elif m == 1:
                self.add("dialect", self.pick(DIALECT_GRADE).format(HT=ht), ["find_hadith", "grade"], ht, gold=gold)
            elif m == 2:
                self.add("dialect", self.pick(DIALECT_BOOK).format(HT=ht), ["find_hadith", "book"], ht, gold=gold)
            else:
                self.add("dialect", self.pick(DIALECT_CHAPTER).format(HT=ht), ["find_hadith", "chapter"], ht, gold=gold)
        for i in range(12):  # tatweel + polite prefixes + trailing question mark
            h = H[(i * 5 + 2) % len(H)]
            base = h[1]
            t = self.tatweel(base)
            pre = self.pick(NOISE_PREFIX)
            q = f"{pre}ما درجة حديث {t}؟"
            self.add("noise_tatweel", q, ["find_hadith", "grade"], t, accept=[t, base], gold=self.anchor_gold(h))
        for i in range(10):  # misspelled / alternative book names
            h = H[(i * 3 + 1) % len(H)]
            bk = self.pick(h[5])
            ht = self.kinds(h)["base"]
            q = self.pick(BF_FIND).format(HT=ht, BK=self.book_name(bk, noisy=True))
            self.add("noise_book_alias", q, ["find_hadith"], ht, book=bk, gold=self.anchor_gold(h, bk))

    def lists(self):
        books = list(BOOK_NAMES)
        # list_by_book: no hadith text, fetch N hadiths of a book
        for bi, bk in enumerate(books):
            for j in range(7):
                limit, phrase = self.num()
                tpl = LIST_BOOK[(bi + j) % len(LIST_BOOK)]
                q = tpl.format(N=phrase, BK=self.book_name(bk), SH=BOOK_SHORT[bk])
                self.add("list_by_book", q, ["list_by_book"], None, book=bk, limit=limit)
        # list_by_book with a grade filter
        for gi, g in enumerate(["sahih", "hasan", "daif"] * 4):
            bk = books[(gi * 2 + 1) % len(books)]
            limit = self.pick([1, 2, 3, 5])
            sing, dual, plur = GRADE_ADJ[g]
            noun = {1: f"حديثا {sing}", 2: f"حديثين {dual}", 3: f"3 أحاديث {plur}", 5: f"5 أحاديث {plur}"}[limit]
            self.add("list_by_book_grade", f"أعطني {noun} من {self.book_name(bk)}", ["list_by_book"], None,
                     book=bk, grade=g, limit=limit)
        # topic lists: find_hadith with a topic as hadith_text (+ optional book / grade)
        for ti, t in enumerate(TOPICS):
            for j in range(3):
                limit, phrase = self.num()
                bk = BUK if (ti + j) % 5 == 0 else self.pick(books) if (ti + j) % 2 else None
                tpl = TOPIC_Q[0] if bk is None else TOPIC_Q[1 + (ti + j) % 3]
                q = tpl.format(N=phrase, T=t, BK=self.book_name(bk) if bk else "", SH=BOOK_SHORT.get(bk, ""))
                self.add("topic_list", q, ["find_hadith"], t, accept=[t, f"عن {t}"], book=bk, limit=limit,
                         note="topic is the hadith_text; retrieval quality judged manually (no single gold)")
        for ti, g in enumerate(["sahih", "hasan", "daif", "sahih"]):
            t = TOPICS[ti * 3]
            sing, dual, plur = GRADE_ADJ[g]
            self.add("topic_list_grade", f"أعطني 3 أحاديث {plur} عن {t}", ["find_hadith"], t,
                     accept=[t, f"عن {t}"], grade=g, limit=3)

    def chapters(self):
        seeds = json.loads(CHAPTERS_SEED.read_text(encoding="utf-8"))
        for ci, c in enumerate(seeds):
            title = c["title"] if ci % 2 == 0 else c["title_plain"]
            ch_q = title if title.startswith(("باب", "بَاب", "بَابُ", "كتاب")) else "باب " + title
            accept = list({ch_q, c["title"], c["title_plain"]})
            gold_strict = {"type": "chapter", "book": c["book"], "chapter_title": c["title"],
                           "scope": "book_and_title"}
            gold_any = dict(gold_strict, scope="title_any_book")
            limit, phrase = self.num(allow_unspec=False)
            sh, bk = BOOK_SHORT[c["book"]], self.book_name(c["book"])
            self.add("list_by_chapter", CHAPTER_Q[1 + ci % 2].format(N=phrase, CH=ch_q, BK=bk, SH=sh),
                     ["list_by_chapter"], None, book=c["book"], chapter=ch_q, limit=limit, gold=gold_strict,
                     chapter_accept=accept)
            limit, phrase = self.num(allow_unspec=False)
            self.add("list_by_chapter_nobook", CHAPTER_Q[0 if ci % 2 else 3].format(N=phrase, CH=ch_q),
                     ["list_by_chapter"], None, chapter=ch_q, limit=limit, gold=gold_any,
                     chapter_accept=accept, clarity="medium",
                     note="book not stated: the same chapter title may exist in several books")
            if ci % 3 == 0:
                self.add("list_by_chapter_nobook", CHAPTER_Q[4].format(CH=ch_q), ["list_by_chapter"], None,
                         chapter=ch_q, limit=3, gold=gold_any, chapter_accept=accept, clarity="medium",
                         note="no number given -> default limit 3")
            if ci % 4 == 1:
                limit, phrase = self.num(allow_unspec=False)
                self.add("list_by_chapter", CHAPTER_Q[5].format(N=phrase, CH=ch_q, SH=sh), ["list_by_chapter"],
                         None, book=c["book"], chapter=ch_q, limit=limit, gold=gold_strict, chapter_accept=accept)

    def clarify_and_medium(self):
        for q, note in CLARIFY:
            self.add("clarify", q, [], None, limit=None, action="clarify", clarity="unclear", note=note)
        for q, ht, acc, bk, limit, note in MEDIUM:
            self.add("medium_clarity", q, ["find_hadith"], ht, accept=acc, book=bk, limit=limit,
                     clarity="medium", note=note)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "eval_queries.jsonl"))
    ap.add_argument("--seed", type=int, default=20261212)
    a = ap.parse_args()
    rows = Gen(a.seed).run()
    output = pathlib.Path(a.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cats = collections.Counter(r["category"] for r in rows)
    print(f"wrote {len(rows)} rows -> {output}")
    for c, n in sorted(cats.items()):
        print(f"  {c:24s} {n}")


if __name__ == "__main__":
    main()
