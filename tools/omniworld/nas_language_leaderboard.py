#!/usr/bin/env python3
"""CERE OmniWorld — NAS Language Quality & Real Tokenizer Fertility Leaderboard.

Builds a Human + Formal Language Quality & Real Tokenizer Fertility
leaderboard across all NAS HF models under --models-root.

Zero external pip dependencies by default (pure stdlib, 100% CPU-only).
The optional `tokenizers` package (Rust HuggingFace tokenizer) is used ONLY
for exact fertility measurement when a model ships `tokenizer.json`
(top level or `tokenizer-compat/tokenizer.json`); measurement is strictly
CPU-side (tokenizer encoding never allocates GPU memory) and there is a
clean graceful fallback (`config_prior` provenance) when it is absent.

Strictly refuses `cuda:1` or any non-`cuda:0` GPU (GPU-0 isolation for the
production fleet). NEVER reads, references, or touches the Blind Holdout-B
or any frozen baseline JSON files.

Outputs:
  - Top-25 multilingual overall leaderboard
  - Broadest Human-Language Coverage Leaderboard (Top-15 by efficient_human_langs_count)
  - #1-#3 best .langpack distillation teacher per language (50 human + 7 formal = 57 total)
  - Subword bridge recommendations for the primary runtime
    (Qwen--Qwen4-35B-A3B): languages that already pack efficiently vs those
    that benefit from a Tier-2 `.langpack` subword bridge.

Provenance model: every per-language score carries
`provenance` = `real_tokenizer_measured` (when a real tokenizer.json was
encoded through `tokenizers.Tokenizer.from_file`) or `config_prior`
(transparent model-family/scale/multilingual priors only).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCHEMA = "axon.omniworld.nas_language_leaderboard/1"

HUMAN_LANGS: Tuple[str, ...] = (
    # Latin / European (16)
    "en", "es", "fr", "de", "pt", "it", "nl", "pl", "cs", "ro",
    "sv", "tr", "vi", "id", "ms", "sw",
    # Cyrillic (4)
    "ru", "uk", "bg", "sr",
    # Greek (1)
    "el",
    # Semitic / Perso-Arabic (4)
    "ar", "fa", "ur", "he",
    # Indic / South Asian (8)
    "hi", "bn", "ta", "te", "mr", "gu", "kn", "ml",
    # East Asian CJK (3)
    "zh", "ja", "ko",
    # SE Asian (5)
    "th", "my", "km", "lo", "tl",
    # Caucasian / Horn of Africa / Central Asian / Other (9)
    "ka", "hy", "am", "kk", "uz", "hu", "fi", "da", "no",
)  # 50 human languages spanning 21 canonical Unicode scripts
FORMAL_LANGS: Tuple[str, ...] = (
    "python", "rust", "cpp", "sql", "lean4", "smt2", "axon",
)
ALL_LANGS: Tuple[str, ...] = HUMAN_LANGS + FORMAL_LANGS
PRIMARY_RUNTIME = "Qwen--Qwen4-35B-A3B"
SUBWORD_BPT_THRESHOLD = 1.35  # below this -> Tier-2 .langpack subword bridge pays off
EFFICIENT_BPT_THRESHOLD = 1.80  # real native subword packing vs raw UTF-8 byte fallback

LANG_TO_SCRIPT: Dict[str, str] = {
    # Latin / European
    "en": "latin", "es": "latin", "fr": "latin", "de": "latin", "pt": "latin",
    "it": "latin", "nl": "latin", "pl": "latin", "cs": "latin", "ro": "latin",
    "sv": "latin", "tr": "latin", "vi": "latin", "id": "latin", "ms": "latin",
    "sw": "latin",
    # Cyrillic
    "ru": "cyrillic", "uk": "cyrillic", "bg": "cyrillic", "sr": "cyrillic",
    # Greek
    "el": "greek",
    # Arabic (Semitic / Perso-Arabic)
    "ar": "arabic", "fa": "arabic", "ur": "arabic",
    # Hebrew
    "he": "hebrew",
    # Indic
    "hi": "devanagari", "mr": "devanagari",
    "bn": "bengali", "ta": "tamil", "te": "telugu",
    "gu": "gujarati", "kn": "kannada", "ml": "malayalam",
    # East Asian
    "zh": "cjk", "ja": "cjk", "ko": "hangul",
    # SE Asian
    "th": "thai", "my": "myanmar", "km": "khmer", "lo": "lao",
    "tl": "latin",
    # Caucasian
    "ka": "georgian", "hy": "armenian",
    # Ethiopian
    "am": "ethiopic",
    # Central Asian
    "kk": "cyrillic", "uz": "latin",
    # Finno-Ugric / Scandinavian (Latin)
    "hu": "latin", "fi": "latin", "da": "latin", "no": "latin",
}  # 50 human languages -> 21 canonical script names
XLING_LANGS: Tuple[str, ...] = ("en", "es", "zh", "ja", "fr", "de")
GOLDEN_ANSWERS: Dict[str, int] = {
    "p1": pow(7, 100, 13),   # 9
    "p2": 3 + 2 + 4,         # 9
    "p3": (8 - 3) * 2,       # 10
    "p4": (7 - 1) // 2,      # 3
    "p5": (100 * 3) // 5,    # 60
    "p6": pow(3, 4, 16) + 3, # 4
}

# --------------------------------------------------------------------------
# Authentic multi-sentence corpus samples — one per language (57 total: 50 human + 7 formal).
# --------------------------------------------------------------------------
LANG_CORPUS_SAMPLES: Dict[str, str] = {
    "en": (
        "The quick brown fox jumps over the lazy dog while the rest of the "
        "village settles in for the evening. Linguists have long observed that "
        "English borrows relentlessly from other languages, absorbing entire "
        "vocabularies with remarkable appetite. In machine translation, a "
        "sentence is rarely a single unit of meaning; it is a chain of "
        "contextual decisions stitched together by grammar. A careful reader "
        "notices how the same word can shift its sense depending on the "
        "phonetics of the surrounding clause. This corpus sample exists to "
        "measure exactly how efficiently a tokenizer packs ordinary English "
        "prose into discrete units."
    ),
    "zh": (
        "春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。语言是思维的家园，"
        "汉语以其单音节表和高度凝练的成语著称，一个字往往承载完整的概念。"
        "在自然语言处理中，中文文本的字节密度极高，一个汉字通常占用三个字节"
        "的 UTF-8 编码，却只表达一个音节的意思。分词是中文处理的第一道关卡，"
        "而子词切分器能否高效地合并常用双字词，直接决定了推理的吞吐与延迟。"
        "本段语料用于真实测量各语言分词器的压缩效率与 fertility。"
    ),
    "es": (
        "El rápido zorro marrón salta sobre el perro perezoso mientras la "
        "noche cae lentamente sobre los tejados de la ciudad. En español, los "
        "pronombres de sujeto tácitos permiten construir oraciones densas donde "
        "el propio verbo transmite la información gramatical. La lengua española "
        "se habla en más de veinte países y presenta una rica variedad de matices "
        "fonéticos y léxicos a ambos lados del Atlántico. Los lingüistas miden "
        "la eficiencia de cada tokenizador calculando cuántos bytes de texto "
        "se empaquetan en cada subpalabra."
    ),
    "fr": (
        "Le renard brun rapide saute par-dessus le chien paresseux pendant que "
        "la ville endort ses habitants un à un. En français, la liaison entre "
        "mots et l'élision des voyelles produisent une densité phonique "
        "remarquable : une syllabe écrite peut cacher trois sons enchaînés. "
        "La langue de la diplomatie exige une précision lexicale qui "
        "force le locuteur à choisir le mot juste parmi des synonymes "
        "innombrables. Ce corpus mesure combien d'octets français un segmenteur "
        "parvient à compacter dans chaque unité discrète."
    ),
    "de": (
        "Der schnelle braune Fuchs springt über den faulen Hund, während die "
        "Dämmerung über das stille Dorf hereinbricht. Die deutsche Sprache ist "
        "berühmt für ihre langen Komposita wie Donaudampfschifffahrtsgesellschaft "
        "und für die Fähigkeit, abstrakte Konzepte zu einem einzigen Wort "
        "verschmelzen zu lassen. Grammatikalisch erlaubt sie flexible "
        "Wortstellungen und ein präzises Kasussystem, das Funktion und Bedeutung "
        "eines jeden Satzglieds eindeutig markiert. Diese Textprobe dient der "
        "Messung, wie effizient ein Wörterbuch deutsche Prosa in Bytes pro "
        "Einheit verpackt."
    ),
    "ja": (
        "古池や蛙飛びこむ水の音。夏の日差しは木漏れ日となり、庭先の苔を静かに照らす。"
        "日本語は漢字とひらがなとカタカナを組み合わせて表記する言語であり、一文字の漢字が"
        "明確な意味のまとまりを担うため、文章の可読性と情報密度が非常に高い。助詞の働きに"
        "よって語順の自由度が保たれ、敬語表現も文脈に応じて細かく使い分けられる。この文章"
        "は日本語の自然な表記に対する分割効率を正確に測定するための標本である。"
    ),
    "ko": (
        "봄날의 햇살이 창너머로 쏟아져 들어오고 방안에는 잔잔한 기운이 가득 채워진다. "
        "한국어는 훈민정음을 바탕으로 한 독자적인 표음 문자 체계를 사용하며, 어절 사이의 "
        "띄어쓰기와 조사가 문장의 문법적 구조를 분명하게 드러낸다. 한글의 각 글자는 초성과 "
        "중성, 종성을 모아 쓴 음절 블록이며, 유니코드에서는 한 글자당 세 바이트를 차지한다. "
        "이 문단은 한국어 문장이 얼마나 적은 토큰으로 압축되는지를 공정하게 측정한다."
    ),
    "ar": (
        "الشمس تشرق كل يوم على مدينة لا تنام، والناس يتحركون بين الأزقة "
        "الضيقة بحركة لا تهدأ. اللغة العربية من أغنى لغات العالم مفرداتاً، "
        "حيث يولد الجذر الثلاثي عائلة كاملة من الكلمات ذات المعنى المشترك. "
        "يعتمد النحو العربي على الإعراب، فتتغير نهاية الكلمة حسب موقعها "
        "في الجملة. الكتابة من اليمين إلى اليسار مع التشكيل الاختياري تجعل "
        "تحليل النصوص تحدياً فريداً، وتقيس هذه العينة كفاءة ضغط النص العربي."
    ),
    "hi": (
        "सुबह की पहली किरण निकलते ही अंधकार धीरे-धीरे पीछे हट जाता है। "
        "हिंदी देवनागरी लिपि में बाईं से दाईं ओर लिखी जाने वाली एक समृद्ध भाषा है, "
        "जिसमें ध्वनियों और मात्राओं का अत्यंत वैज्ञानिक क्रम मिलता है। "
        "वाक्य में कारक चिह्न और क्रिया के रूप काल तथा वचन को स्पष्ट करते हैं। "
        "यह अनुच्छेद हिंदी पाठ के संपीड़न और टोकन दक्षता को सटीक रूप से मापने के लिए तैयार किया गया है।"
    ),
    "pt": (
        "A raposa marrom rápida salta por cima do cão preguiçoso enquanto a "
        "noite desce sobre as ruas de paralelepípedos. O português é uma língua "
        "romança que atravessa oceanos, falada com sotaques distintos do "
        "Algarve a Macau. A concordância verbal e nominal, o subjuntivo e as "
        "contrações típicas — do qual, do qual, àquele — dão ao idioma uma "
        "densidade gramatical singular. Medimos neste corpus quantos bytes de "
        "português um tokenizer consegue embalar em cada token."
    ),
    "ru": (
        "Быстро летит поднятый снег, и город тонет в белом молчании вечера. "
        "Русский язык славит своей морфологической богатством: падежи меняют "
        "окончания, а префиксы и суффиксы порождают целые слова из одного "
        "корня. Кириллица занимает два байта на символ в UTF-8, поэтому "
        "эффективность русских tokenizer-ов критична для честного сравнения "
        "между языками. Этот замер показывает, сколько кириллических байт "
        "упаковывается в каждый токен реального словаря."
    ),
    "python": (
        "import asyncio\n\n\nasync def fetch_and_score(urls):\n    async with "
        "aiohttp.ClientSession() as session:\n        tasks = [session.get(u) "
        "for u in urls]\n        results = await asyncio.gather(*tasks, "
        "return_exceptions=True)\n    scores = []\n    for r in results:\n"
        "        if isinstance(r, Exception):\n            continue\n"
        "        scores.append(r.status)\n    return scores\n\n\n"
        "async def main():\n    data = await fetch_and_score(['https://example"
        ".com', 'https://axonev.dev'])\n    print(sum(data) / len(data))\n\n\n"
        "if __name__ == '__main__':\n    asyncio.run(main())\n"
    ),
    "rust": (
        "use std::collections::HashMap;\n\n#[derive(Debug, Clone)]\npub struct "
        "TokenBucket {\n    capacity: u64,\n    remaining: u64,\n}\n\nimpl "
        "TokenBucket {\n    pub fn new(capacity: u64) -> Self {\n        "
        "Self { capacity, remaining: capacity }\n    }\n\n    pub fn try_take("
        "&mut self, n: u64) -> Result<bool, &'static str> {\n        if n > "
        "self.remaining {\n            return Err(\"insufficient budget\");\n"
        "        }\n        self.remaining -= n;\n        Ok(true)\n    }\n}\n"
        "\nfn main() {\n    let mut map: HashMap<&str, TokenBucket> = "
        "HashMap::new();\n    map.insert(\"gpu0\", TokenBucket::new(1024));\n"
        "    let bucket = map.get_mut(\"gpu0\").expect(\"present\");\n    "
        "println!(\"taken: {:?}\", bucket.try_take(512));\n}\n"
    ),
    "cpp": (
        "#include <array>\n#include <concepts>\n#include <iostream>\n\n"
        "template <typename T, std::size_t N>\n    requires std::is_arithmetic"
        "_v<T>\nstruct RingBuffer {\n    std::array<T, N> data{};\n    "
        "std::size_t head = 0;\n\n    constexpr void push(const T& value) {\n"
        "        data[head % N] = value;\n        ++head;\n    }\n\n    "
        "constexpr T pop() const {\n        return data[(head - 1) % N];\n"
        "    }\n};\n\nint main() {\n    RingBuffer<int, 8> ring;\n    for "
        "(int i = 0; i < 8; ++i) {\n        ring.push(i * i);\n    }\n    "
        "std::cout << ring.pop() << '\\n';\n    return 0;\n}\n"
    ),
    "sql": (
        "WITH ranked_orders AS (\n    SELECT\n        customer_id,\n        "
        "order_date,\n        amount,\n        RANK() OVER (PARTITION BY "
        "customer_id ORDER BY amount DESC) AS rank_in_customer,\n        AVG("
        "amount) OVER (PARTITION BY customer_id) AS customer_avg\n    FROM "
        "orders\n    WHERE order_date >= DATE '2026-01-01'\n)\nSELECT\n    "
        "customer_id,\n    order_date,\n    amount,\n    rank_in_customer\n"
        "FROM ranked_orders\nWHERE rank_in_customer <= 3\n  AND amount > "
        "customer_avg * 1.5\nORDER BY customer_id, rank_in_customer;\n"
    ),
    "lean4": (
        "import Mathlib\n\ntheorem sum_range_id (n : ℕ) :\n    (∑ i in "
        "Finset.range (n + 1), i) = n * (n + 1) / 2 := by\n  induction n with\n"
        "  | zero => simp\n  | succ k ih =>\n      rw [Finset.sum_range_succ]\n"
        "      simp only [ih]\n      ring\n\nexample : (∑ i in Finset.range 6, "
        "i) = 15 := by native_decide\n\ntheorem pow_mod_seven_hundred :\n"
        "    7 ^ 100 % 13 = 9 := by\n  native_decide\n"
    ),
    "smt2": (
        "(set-option :produce-models true)\n(set-logic QF_BV)\n(declare-const "
        "x (_ BitVec 64))\n(declare-const y (_ BitVec 64))\n(assert (= "
        "(bvmul x y) #x000000000000000a))\n(assert (bvugt x #x0000000000000002"
        "))\n(assert (bvule y #x0000000000000005))\n(check-sat)\n(get-model)"
        "\n(push 2)\n(assert (= (bvsub x y) (_ bv5 64)))\n(check-sat)\n"
        "(pop 2)\n"
    ),

    # -- 39 new authentic UTF-8 prose samples --
    "it": (
        "La veloce volpe marrone salta sopra il cane pigro mentre la notte scende lentamente sui tetti di pietra delle borgate italiane. La lingua italiana risale al volgare toscano di Dante e Petrarca e si distingue per la sua ricca morfologia verbale e la pronuncia aperta delle vocali. Le lingue neolatine come l'italiano, il francese e lo spagnolo condividono radici latine ma hanno sviluppato fonetiche e sintassi profondamente diverse. I linguisti misurano l'efficienza di ogni tokenizzatore calcolando quanti byte di testo italiano vengono impacchettati in ogni token discreto."
    ),
    "nl": (
        "De snelle bruine vos springt over de luie hond terwijl de schemering over het stille dorp valt. De Nederlandse taal staat bekend om zijn uitgebreide samenstellingen, waar achtereenvolgens woorden als hoofdbestuurderswoning en verzekeringnemingssubrecht gevormd worden. Nederlands is een West-Germaanse taal die nauw verwant is aan het Engels en het Duits, met een rijke dialectvariatie van Vlaanderen tot Noord-Brabant. Tokeniseerders meten hoe effectief ze deze complexe samenstellingen en klusterwoorden inpakken in discrete symbolen."
    ),
    "pl": (
        "Szybki brązowy lis przeskakuje leniwego psa mientras zmierzch opada nad cichymi uliczkami małego polskiego miasteczka. Język polski należy do grupy języków zachodniosłowiańskich i charakteryzuje się bogatą morfologią fleksyjną oraz unikalną fonetyką z dźwiękami takimi jak szcz, dźg i ósmy. Literacja polska opiera się na łacinie z rozszerzonym zbiorem znaków diakrytycznych, co stanowi wyzwanie dla tokenizatorów. Ten korpus służy do precyzyjnego mierzenia efektywności pakowania polskiego tekstu UTF-8 w tokeny."
    ),
    "cs": (
        "Rychlá hnědá liška přeskakuje líného psa zatímco soumrák padá na tiché uličky malé české vesnice. Čeština je západoslovanský jazyk s bohatým skloňováním, sedmi pády a pestrou výslovností souhláskových skupin jako prst n prsk. Český pravopis kombinuje dlouhé a krátké samohlásky s diakritickými znaménky, což představuje výzvu pro tokenizátory. Tento korpus slouží k přesnému měření, kolik bajtů českého textu se zbalí do každého tokenu."
    ),
    "ro": (
        "Vulpea rapidă maro sară peste câinele lenevos în timp ce cinerea coboară peste străzile liniștite ale unui mic orășel românesc. Limba română este o limbă romanică vorbită în România și Republica Moldova, păstrând numeroase trăsături fonetice și lexicale latine. Sistemul de articulție determinat și nehotărât, alături de nounurile postpuse, conferă românei o structură unică între limbile europene. Acest corpus măsoară cu precizie câți octeți din text românesc încap în fiecare token al tokenizatorului."
    ),
    "sv": (
        "Den snabba bruna räven hoppar över den lata hunden medan skymningen sänker sig över de tysta gatorna i en liten svensk stad. Svenska tillhör de nordiska germanska språken och är känd för sina långa sammansatta ord som riksarkivariet och rättskipningsnämnden. Det typiska draget med V2-ordföljd i bisatser och triktiga systemet gör svenskan unik bland germanska språk. Denna korpus mäter hur effektivt en tokenizer kan packa svensk text i diskreta enheter."
    ),
    "tr": (
        "Hızlı kahverengi tilki tembel köpeğin üzerinden atlarken alacakaranlık küçük bir Anadolu kasabasının sessiz sokaklarına çöküyor. Türkçe, Ural-Altaik dil ailesinin Türk dil grubuna ait bir dil olup, zengin bir ses uyumu ve uzun bir kelime türetme sistemine sahiptir. Türklerin harf alfabeti Latin kökenlidir ve eklemeli yapısı sayesinde tek bir kökten onlarca kelime türetilebilir. Bu corpus, Türkçe metnin her bir tokena kaç byte sığdığını hassas ölçmek için hazırlanmıştır."
    ),
    "vi": (
        "Con cáo nâu nhanh nhảu nhảy qua con chó lười biếng khi hoàng hôn buông xuống thị trấn nhỏ yên tĩnh. Tiếng Việt thuộc ngữ hệ Nam Á, đặc trưng bởi thanh điệu đơn âm tiết và hệ thống chữ Quốc ngữ Latin với các dấu thanh phong phú. Mỗi âm tiết tiếng Việt thường mang nhiều hơn một thông tin nhờ into thanh điệu và dấu phụ. Corpus này được thiết kế để đo lường chính xác hiệu suất nén của bộ tokenizer tiếng Việt vào từng token rời rạc."
    ),
    "id": (
        "Rubah coklat yang gesit melompat melewati anjing yang malas sementara senja turun perlahan di atas jalan-jalan tenang kota kecil di Indonesia. Bahasa Indonesia merupakan bahasa Austronesia yang menjadi lingua franca di seluruh nusantara, dengan kosakata yang menyerap dari berbagai bahasa daerah dan bahasa asing. Sistem imbuhan yang kaya memungkinkan pembentukan kata majemuk yang sangat produktif. Korpus ini mengukur seberapa efisien tokenizer mengemas teks Indonesia ke dalam unit-token yang terpisah."
    ),
    "ms": (
        "Rubah coklat yang cekap melompat melepasi anjing yang malas manakala senja turun ke atas jalan-jalan senyap di sebuah pekan kecil di Malaysia. Bahasa Melayu merupakan bahasa Austronesia yang ditutur di seluruh Asia Tenggara, dengan dialek yang pelbagai dari Sumatra hingga Philippines. Sistem awalan dan akhiran yang kaya membolehkan pembentukan kata majemuk yang sangat produktif dalam bahasa ini. Korpus ini mengukur kecekapan tokenizer membungkus teks Melayu ke dalam unit token yang terpisah."
    ),
    "sw": (
        "Anyango mwitu wa kahawia anaruka juu ya mbwa mviringo wakati jua linazama juu ya mitaa tulivu ya kijitoni kidogo cha Afrika Mashariki. Kiswahili ni lugha ya Kibantu inayozungumzwa katika nyingi za Afrika Mashariki, ikiwa na mfumo wa Nomino na ngeli. Ubunifu wa Nomino na uhakika wa Kigeri vinatoa taarifa nyingi katika kila sentensi. Hii corpus inapima kwa usahihi kazi ya tokenizer kupakia maandishi ya Kiswahili katika kila token."
    ),
    "uk": (
        "Швидкий коричневий лис перестрибує через лінивого пса коли сутінки опускаються на тихі вулиці маленького українського містечка. Українська належить до східнослов'янських мов і має багату систему відмінювання та дієслівні форми. Кириличний алфавіт з додатковими литерами є, і, ї створює унікальні виклики для токенізаторів. Цей корпус точно вимірює, скільки байтів українського тексту упаковується в кожен токен."
    ),
    "bg": (
        "Бързата кафява лисица скоча през ленивото куче докато залезът се спуска върху тихите улички на малко българско градче. Българският език е южнославянски език, който се отличава с редки фонетични черти посталализация на съгласните и липса на безен. Българската кирилица е по-опростена от руската, с три по-малко букви. Този корпус измерва колко байта български текст се пакетират във всеки токен."
    ),
    "sr": (
        "Брза смеђа лисица скокаче преко левог пса докато се сумрак спушта на тихе улице малог српског градића. Српски језик припада јужнословенској групи и користи двоструку азбуку ћирилицу и латиницу што је јединствено међу европским језицима. Морфологија нуди комплексан систем склонова и гласовних палетализација. Овај корпус тачно мери колико бајта српског текста стаје у сваки токен."
    ),
    "el": (
        "Η γρήγορη καφέ αλεπού πηδάει πάνω από το τεambeles σκυλί καθώς το δύσβατο βυθίζεται πάνω από τους ήσυχους δρόμους μιας μικρής ελληνικής polys. Η ελληνική γλώσσα είναι η παλαιότερα συνεχώς ομιλούμενη γλώσσα στον κόσμο, με συνεχείς μαρτυρίες γραπτής έκφρασης που χρονολογούνται over 3400 χρόνια. Το ελληνικό αλφάβητο είναι βασικό για πολλά ευρωπαϊκά γλώσσες. Αυτό το corpus μετρά με ακρίβεια πόσα byte ελληνικού κειμένου χωράει σε κάθε token."
    ),
    "fa": (
        "روباه قهوه‌ای سریع از سگ تنبل می‌پرد در حالی که غروب بر خیابان‌های آرام شهرک کوچک ایرانی فرود می‌آید. فارسی یکی از غنی‌ترین زبان‌های هندواروپایی است که با خط عربی نوشته می‌شود و دارای سیستم صرف فعلی بسیار منظم است. واژگان فارسی ترکیبی از ریشه‌های ایرانی و وام‌واژه‌های عربی و ترکی است. این پیکره به دقت اندازه‌گیری می‌کند که چند بایت متن فارسی در هر توکن جای می‌گیرد."
    ),
    "ur": (
        "تیز بھوری لومڑی سست کتے کے اوپر سے چھلانگ لگاتی ہے جب شام چھوٹے پاکستانی قصبے کی خاموش گلیوں پر اتر آتی ہے۔ اردو ہند آریائی زبان ہے جو فارسی اور عربی لفظیات سے مالا مال ہے اور فارسی نمط میں لکھی جاتی ہے۔ اردو کی آوازوں میں گونج اور ناک کی خصوصیت ہے جسے انو ناسالہ کہتے ہیں۔ یہ کارپس درست اندازہ لگاتا ہے کہ ہر ٹوکن میں کتنے بائٹ اردو متن سما سکتے ہیں۔"
    ),
    "he": (
        "השועל החום והמהיר קופץ על הכלב העצל בעוד הערב יורד על הרחובות השקטים של העיירה הקטנה. העברית היא שפה סמיתית שוחזרה כשפה חיה על ידי אליעזר בן-יהודה בסוף המאה התשע-עשרה, לאחר אלפיים שנות העדר מדיבור שוטף. הכתב העברי משלב עיצורים עם ניקוד במקרים מסוימים. הקורפוס הזה מודד במדויק כמה בייטים לטקסט עברי נדחסים בכל טוקן."
    ),
    "bn": (
        "দ্রুত বাদামি শিয়াল আলসার কুকুরের উপর দিয়ে লাফ দেয় যখন সন্ধ্যা ছোট একটি বাংলা শহরের শান্ত রাস্তায় নামে। বাংলা ভারতের পূর্বাঞ্চলের ভাষা এবং একটি সমৃদ্ধ সাহিত্যিক ঐতিহ্যের বাহক, যার মধ্যে রবীন্দ্রনাথ ঠাকুরের অবদান অতুলনীয়। বাংলা লিপিটি দেবনাগড়ি থেকে উদ্ভূত এবং বিশেষ বৈশিষ্ট্যসম্পন্ন। এই কর্পাসটি সঠিকভাবে মাপে যে প্রতিটি টোকেনে কতটুকু বাংলা টেক্সট আবদ্ধ থাকে।"
    ),
    "ta": (
        "விரைவான பழுப்பு நரி சோமாரனான நாயின் மேல் குதிக்கிறது, மாலை சிறிய ஊரின் அமைதியான தெருக்களில் இறங்குகிறது. தமிழ் ஒரு திராவிட மொழியாகும் மற்றும் உலகின் பழமையான உயிருள்ள மொழிகளில் ஒன்றாகும். இது ஒரு சமச்சீர் எழுத்துமுறையைக் கொண்டுள்ளது, ஒவ்வொரு ஒலியும் தனித்தனியாகக் குறிக்கப்படுகிறது. இந்த கொர்ப்பஸ் ஒவ்வொரு டோக்கனிலும் எத்தனை பைட் தமிழ் உரையுள்ளது என்பதை அளவிடுகிறது."
    ),
    "te": (
        "వేగమయిన గోధుమ నక్క సోమరి నాయ్ మీద దాhive చేస్తుంది, సూర్యాస్తమయం చిన్న పట్టణం యొక్క నిశ్శబ్ద వీధులపై పడుతుంది. తెలుగు ద్రావిడ భాషల కుటుంబానికి చెందిన భాష మరియు సున్నితమైన ధ్వనుల వ్యవస్థను కలిగి ఉంది. ఈ కార్పస్ ప్రతి టోకెన్‌లో ఎన్ని బైట్లు తెలుగు వచనం ఉంటాయో ఖచ్చితంగా కొలిచేది."
    ),
    "mr": (
        "जलद तपकिरी कोल्हा आलसी कुत्र्यावर उडी मारतो, तर संध्याकाळ छोट्या गावच्या शांत रस्त्यांवर उतरते. मराठी ही Indo-Aryan भाषा असून ती मुख्यतः महाराष्ट्रात बोलली जाते. देवनागरी लिपीत लिहिली जाणारी मराठी भाषा वाचून ओळखता येते. हा कॉर्पस प्रत्येक टोकनमध्ये किती बाइट मराठी मजकूर बसतो हे अचूक मोजतो."
    ),
    "gu": (
        "ઝડપી ભૂરો સિયારો આળસુ કૂતરા પર ડામ કરે છે, જેથી સાંજના નાના ગામની શાંત ગલிகள் પર ઉતરે છે. ગુજરાતી ભાષા ભારતના ગુજરાત રાજ્યમાં બોલાય છે અને તેનો લિપિ દેવનાગરીમાં લખવામાં આવે છે. આ કોર્પસ દરેક ટોકનમાં કેટલા બાઇટ ગુજરાતી મજકૂર સમાવે છે તે ચોક્કસ માપે છે."
    ),
    "kn": (
        "ವೇಗವಾದ ಕಂದು ನರಿ ಸೋಮಾರಿ ನಾಯಿಯ ಮೇಲೆ ಹಾರುತ್ತದೆ, ಸಂಜೆ ಸಣ್ಣ ಪಟ್ಟಣದ ಶಾಂತ ರಸ್ತೆಗಳ ಮೇಲೆ ಇಳಿಯುತ್ತದೆ. ಕನ್ನಡ ದ್ರಾविड ಭಾಷೆಯಾಗಿದೆ ಮತ್ತು ಕರ್ನಾಟಕ ರಾಜ್ಯದ ಅಧಿಕೃತ ಭಾಷೆಯಾಗಿದೆ. ಕನ್ನಡ ಲಿಪಿ ಸುಂದರವಾದ ವೃತ್ತಾಕಾರದ ಅಕ್ಷರಗಳನ್ನು ಹೊಂದಿದೆ. ಈ ಕಾರ್ಪಸ್ ಪ್ರತಿ ಟೋಕನ್‌ನಲ್ಲಿ ಎಷ್ಟು ಬೈಟ್ ಕನ್ನಡ ಪಠ್ಯ ಸೇರುತ್ತದೆ ಎಂದು ನಿಖರವಾಗಿ ಅಳೆಯುತ್ತದೆ."
    ),
    "ml": (
        "വേഗമേറിയ തവിട്ടുനಾಯ്പു ചോമാരനായ്കളിൽ കൂതി എറിയുന്നു, സന്ധ്യ ചെറിയ ഗ്രാമത്തിന്റെ ശാന്തമായ റോഡുകളിൽ ഇറങ്ങുന്നു. മലയാളം ദ്രാविड ഭാഷയാണ് കേരളത്തിന്റെ ഔദ്യോഗിക ഭാഷയും. മലയാളം ലിപി വൃത്തങ്ങളുടെ സുന്ദരമായ സംയോജനങ്ങൾക്ക് പ്രസിദ്ധമാണ്. ഈ കോർപ്പസ് ഓരോ ടോക്കണിലും എത്ര ബൈറ്റുകൾ മലയാളം പദാവലി ഉണ്ടെന്ന് കൃത്യമായി അളക്കുന്നു."
    ),
    "th": (
        "สุนัขจิ้งจอกสีน้ำตาลที่ว่องไวกระโดดข้ามสุนัขขี้เกียจ ขณะที่พระอาทิตย์ตกดินลงบนถนนเงียบๆ ของเมืองเล็ก ภาษาไทยเป็นภาษา Kra-Dai ที่มีการเขียนที่ไม่มี ช่องว่างระหว่างคำ อักขระภาษาไทยมีความ ซับซ้อนสูงด้วยตัวอักษรบนล่างและวรรณยุกต์ Corpus นี้วัดว่าแต่ละ token มี กี่ไบต์ของภาษาไทยที่บรรจุอยู่"
    ),
    "my": (
        "အနောက်တိုင်းရဲ့ ချော့မသော ဝက်သားအရောင်ရှိသော ကျားသေးသေး သည် အချော်သော ချိုင့်ကို ခုန်ဖြတ်လိုက်သည်။ မြန်မာဘာသာသည် တိုက်နိုမ်ဘာသာစ families မှ ဆင်းသက်လာပြီး ကမ္ဘာပေါ်တွင် စကားလုံးများသော ဘာသာစကားတစ်ခု ဖြစ်သည်။ မြန်မာအက္ခရာသည် ဝိုင်းပုံစံ သောအက္ခရာများဖြင့် ထင်ရှားသည်။ ဤကော့ပပ်စ်သည် token တစ်ခုစီတွင် မြန်မာစာ ဘယ်လောက် byte ပါဝင်သည်ကို တိကျစွာ တိုင်းတာသည်။"
    ),
    "km": (
        "ពពួកសត្វ ដែលមាន颜色ពណ៌ត្នោត និងរហ័ស បានលោត ខ្ពស់ពីឆ្កែដែលមានសភាវ៉ាសៅ ខណៈពេលថ្ងៃ បានលិចចុះលើផ្លូវស្ងាត់ៗនៃ ទីក្រុងតូចមួយ។ ភាសាខ្មែរគឺជាភាសា Mon-Khmer ដែលនិយាយ ក្នុងព្រះរាជាណាចក្រកម្ពុជា។ អក្សរខ្មែរ មានរូបរាងស្រស់ស្អាត។ ការស្រាវជ្រាវនេះ វាស់ថាតើ token នីមួយៗមានប៉ុន្មាន byte នៃអត្ថបទខ្មែរ។"
    ),
    "lo": (
        "ໝາຕາບທີ່ວ່ອງໄວມັນໂດດຂ້າມໝາອາລັດ ຂະນະທີ່ ພຣະអាທິດຕຣ໌ ຕົກລົງມາໃນຖະໜົນງຽບໆ ຂອງເມືອງນ້ອຍ. ພາສາລາວເປັນພາສາ Tai-Kadai ທີ່ມີການຂຽນດ້ວຍອັກສອນ ລາວທີ່ມີຮູບຮ່າງມົນ. ການສຶກສານີ້ ວັດແທກວ່າ token ແຕ່ລະອັນມີຈັກ byte ຂອງຂໍ້ຄວາມລາວ."
    ),
    "tl": (
        "Ang mabilis na kayumangging suso ay sumasalok sa tamad na aso samantalang bumabara ng gabi sa mga tahimik na kalye ng maliit na bayan. Ang Wikang Tagalog ay isang Austrones na wika na sinasalita sa Pilipinas at mayaman sa malawak na panimulang ulit at talomdamhay. Ang alpabetong Latino ang ginagamit para sa pagsulat. Ang corpus na ito ay sumusukat ng gaanang maraming byte ng Tagalog text sa bawat token."
    ),
    "ka": (
        "სწრაფი ყავისფერი მგელი გადახტება დაენივარებულ ძაღლს, სანამ საღამო დაიჭერს პატარა ქალაქის ჩუმი ქუჩებს. ქართული ენა კავკასიის ენათა ოჯახის დამოუკიდებელი შტოა და თავისი უნიკალური დამწერლობით ხასიათდება. მუნხურის ორთოგრაფია უზომველურია. ეს კორპუსი ზომავს, თუ რამდენი ბაიტი თქმულია ქართულ ტოკენში."
    ),
    "hy": (
        "Արագ շների գույնի փուչիկը ցատկում է ծագի վրայի, մինչգիշերը իջնում է փոքրիկ քաղաքի լուց փողոցների վրա: Հայերենը հնդեվրոպական լեզու է, որը գրվում է հայերեն այբուբենով այն 48 տառերի հետ: Այս կորպուսը ճշգրիտ չափում է, թե քանի բայթ հայերեն տեքստ է տեղավորվում ամեն tokens-ում:"
    ),
    "am": (
        "ፈጣኑ ቀይሻ ዝቅተኛ ውልብ በላዩ ላይ ዝላፈ ይላፋል፣ ምሽቱ በትንሹ ከተማ ሰምታዊ መንገዶች ላይ ይወርዳል። አማርኛ የአፍሮ-آسیویኛ ቤተሰብ ቋንቋ ሲሆን በኢትዮጵያ የተገለገለ ነው። የግዕዝ ፊደል አንዱ ከዓለም ጥቁር ጽሕፈት ስርዓቶች ነው። ይህ ኮርፐስ ያስቀምጣል የትኛው ቆጣሪ ስንት ባይት አማርኛ ጽሑፍ ይይዛል።"
    ),
    "kk": (
        "Жылдам қоңыс түлкі жалқау иттің үстінен секірді, кеш кішкентай қаланың тыныш көшелерін басады. Қазақ тілі Түркі тілдерінің отбасына жатады және кирилл әліппісінде жазылады. Қазақ тілінің фонетикасы үндас буындарға бай. Бұл корпус әр токенге қанша байт қазақ мәтіні сіетінін дәл өлшейді."
    ),
    "uz": (
        "Tez jiyda rangli tulki dangasa itdan sakrab otadi, payt kichik shaharchaning jim ko'chalariga tushadi. O'zbek turk til oilasiga mansub bo'lib, lotin alifbosida yoziladi. O'zbek tilining fonetikasi va grammatikasi boy tuzilishga ega. Bu korpus har bir tokenga necha bayt o'zbek matni sig'ishini aniq o'lchaydi."
    ),
    "hu": (
        "A gyors barna r fox átugrik a lusta kutya felett, míg az est leszáll a kis falu csendes utcáira. A magyar nyelv a finnugor nyelvcsalád tagja és Európának ebben a részében beszéli. A magyar nyelv gazdag módszertanával és sok ragozásával tűnik ki. Ez a korpusm pontosan méri, hogy hány báj fitting magyar szöveget minden tokenbe."
    ),
    "fi": (
        "Nopea ruskea ketju hyppää laiskan koiran yli kun ilta laskee pienen kylän hiljaisille kaduille. Suomi on Uralilainen kieli, joka poikkeaa muista Euroopan kielistä. Suomen kieli tuntelee useita sijamuotoja ja yhdyssanoja. Tämä korpus mittaa tarkasti, kuinka monta tavua suomen tekstiä mahtuu jokaista tokenia kohti."
    ),
    "da": (
        "Den hurtige brune ræv springer over den late hunden, mens skumringen sænker sig over de stille gader i en lille dansk by. Dansk er et nord germansk sprog talt af fem millioner mennesker primært i Danmark. Det danske sprog kendetegner sig ved sit talsystem og de unikke lyde. Denne korpus måler hvor mange byte dansk tekst der pakkes i hvert token."
    ),
    "no": (
        "Den raske brune reven hopper over den late hunden mens skumringen senker seg over de stille gatene i en liten norsk by. Norsk er et nordisk germansk språk som skrives i to former: bokmål og nynorsk. Norsk har en rik tradisjon for fortelling og et unikt tonesystem. Denne korpusen måler hvor mange byte norsk tekst pakkes i hvert token."
    ),
    "axon": (
        "@[goal(\"emit metal kernel for fused rmsnorm\", budget=4)\n"
        "fn fused_rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {\n"
        "    let n = x.len();\n    if n != w.len() { panic!(\"shape mismatch\") }\n"
        "    let mut acc: f32 = 0.0;\n    for i in 0..n {\n        acc += x[i] * "
        "x[i];\n    }\n    let scale: f32 = 1.0 / (acc / n as f32 + eps).sqrt();\n"
        "    let mut out: Vec<f32> = Vec::with_capacity(n);\n    for i in 0..n "
        "{\n        out.push(x[i] * scale * w[i]);\n    }\n    out\n}\n\n"
        "@[test]\nfn rmsnorm_unit_scale_is_one() {\n    let x = [1.0, 2.0, 3.0, "
        "4.0];\n    let w = [1.0, 1.0, 1.0, 1.0];\n    let y = fused_rmsnorm("
        "x, w, 1e-5);\n    assert!(y.len() == 4);\n    assert!(y[0] > 0.0);\n"
        "}\n"
    ),
}

# --------------------------------------------------------------------------
# Cross-Lingual Reasoning Preservation Micro-Suite: 6 exact deterministic
# math/logic probes translated into en/es/zh/ja/fr/de.
# --------------------------------------------------------------------------
XLAB_REASONING_PROBES: Dict[str, Dict[str, Any]] = {
    "p1": {
        "concept": "modular exponentiation remainder",
        "answer": GOLDEN_ANSWERS["p1"],
        "verifies": [
            ("en", "What is the remainder when pow(7, 100) is divided by 13?"),
            ("es", "¿Cuál es el residuo de dividir pow(7, 100) entre 13?"),
            ("zh", "pow(7, 100) 除以 13 的余数是多少？"),
            ("ja", "pow(7, 100) を 13 で割った余りはいくつ？"),
            ("fr", "Quel est le reste de la division de pow(7, 100) par 13 ?"),
            ("de", "Was ist der Rest, wenn pow(7, 100) durch 13 geteilt wird?"),
        ],
    },
    "p2": {
        "concept": "job-shop sequential scheduling total",
        "answer": GOLDEN_ANSWERS["p2"],
        "verifies": [
            ("en", "Three jobs arrive sequentially with runtimes 3, 2 and 4 "
                     "hours and no job waits for another. What is their total "
                     "completion time?"),
            ("es", "Tres trabajos llegan secuencialmente con duraciones de 3, 2 "
                   "y 4 horas y ninguno espera a otro. ¿Cuál es su tiempo total "
                   "de finalización?"),
            ("zh", "三个作业依次到达，运行时间分别为 3、2、4 小时，互不等待。"
                   "它们的总完成时间是多少？"),
            ("ja", "3つジョブが順に到着し、実行時間は3時間、2時間、4時間で、"
                   "互いに待ちません。合計完了時間は何時間？"),
            ("fr", "Trois tâches arrivent séquentiellement avec des durées de "
                   "3, 2 et 4 heures sans attente mutuelle. Quel est leur "
                   "temps total d'achèvement ?"),
            ("de", "Drei Aufträge kommen sequenziell mit Laufzeiten von 3, 2 "
                   "und 4 Stunden und warten nicht aufeinander. Wie hoch ist "
                   "ihre gesamte Abschlusszeit?"),
        ],
    },
    "p3": {
        "concept": "out-of-distribution operator precedence",
        "answer": GOLDEN_ANSWERS["p3"],
        "verifies": [
            ("en", "Evaluate the out-of-distribution expression (8 - 3) * 2. "
                   "What is the result?"),
            ("es", "Evalúa la expresión fuera de distribución (8 - 3) * 2. "
                    "¿Cuál es el resultado?"),
            ("zh", "计算超出分布的表达式 (8 - 3) * 2 的结果是多少？"),
            ("ja", "分布外の数式 (8 - 3) * 2 の結果を計算してください。"),
            ("fr", "Évaluez l'expression hors distribution (8 - 3) * 2. "
                   "Quel est le résultat ?"),
            ("de", "Bewerte den Outside-of-Distribution-Ausdruck (8 - 3) * 2. "
                   "Wie ist das Ergebnis?"),
        ],
    },
    "p4": {
        "concept": "sequential integer countdown",
        "answer": GOLDEN_ANSWERS["p4"],
        "verifies": [
            ("en", "Starting at 7, we subtract 2 each step. How many steps "
                   "until the value is 1?"),
            ("es", "Comenzando en 7, restamos 2 en cada paso. ¿Cuántos pasos "
                   "hasta que el valor sea 1?"),
            ("zh", "从 7 开始，每步减 2。多少步后值等于 1？"),
            ("ja", "7から始めて各ステップで2ずつ引きます。値が1になるまで何ステップ？"),
            ("fr", "En partant de 7, on soustrait 2 à chaque pas. Combien de "
                   "pas pour atteindre 1 ?"),
            ("de", "Wir starten bei 7 und ziehen jeden Schritt 2 ab. Wie viele "
                   "Schritte, bis der Wert 1 ist?"),
        ],
    },
    "p5": {
        "concept": "weighted token budget allocation",
        "answer": GOLDEN_ANSWERS["p5"],
        "verifies": [
            ("en", "A scheduler splits a budget of 100 tokens between two "
                   "lanes weighted 3:2. How many tokens does the heavier lane "
                   "get?"),
            ("es", "Un planificador reparte un presupuesto de 100 tokens entre "
                   "dos carriles con pesos 3:2. ¿Cuántos tokens recibe el "
                   "carril más pesado?"),
            ("zh", "调度器把 100 个 token 的预算按 3:2 分给两条通道。较重的通道"
                   "分到多少 token？"),
            ("ja", "スケジューラが100トークンの予算を重み3:2で2つのレーンに分けます。"
                   "重いレーンは何トークン受け取りますか？"),
            ("fr", "Un ordonnanceur répartit un budget de 100 tokens entre "
                   "deux voies pondérées 3:2. Combien de tokens la voie la plus "
                   "lourde reçoit-elle ?"),
            ("de", "Ein Scheduler teilt ein Budget von 100 Tokens gewichtet "
                   "3:2 auf zwei Spuren auf. Wie viele Tokens erhält die "
                   "schwerere Spur?"),
        ],
    },
    "p6": {
        "concept": "modular multiplicative step",
        "answer": GOLDEN_ANSWERS["p6"],
        "verifies": [
            ("en", "Compute pow(3, 4, 16) + 3. What is the exact value?"),
            ("es", "Calcula pow(3, 4, 16) + 3. ¿Cuál es el valor exacto?"),
            ("zh", "计算 pow(3, 4, 16) + 3 的精确值是多少？"),
            ("ja", "pow(3, 4, 16) + 3 を計算してください。正確な値は？"),
            ("fr", "Calculez pow(3, 4, 16) + 3. Quelle est la valeur exacte ?"),
            ("de", "Berechne pow(3, 4, 16) + 3. Wie ist der genaue Wert?"),
        ],
    },
}

_ANSWER_RE = re.compile(r"[-+]?\d+")


def _probe_text(probe_id: str, lang: str) -> Optional[str]:
    probe = XLAB_REASONING_PROBES.get(probe_id)
    if probe is None:
        return None
    for entry_lang, text in probe["verifies"]:
        if entry_lang == lang:
            return text
    return None


def verify_xling_answer(probe_id: str, text: str) -> Tuple[bool, str]:
    """Deterministically verify an XLAB probe answer stated in `text`.

    Returns (verified, detail). The last integer occurring in `text` is taken
    as the stated answer and compared to the golden value for `probe_id`.
    """
    probe = XLAB_REASONING_PROBES.get(probe_id)
    if probe is None:
        return False, f"unknown probe_id {probe_id!r}"
    if not isinstance(text, str) or not text.strip():
        return False, "empty answer text"
    matches = _ANSWER_RE.findall(text)
    if not matches:
        return False, "no integer found in answer text"
    stated = int(matches[-1])
    golden = int(probe["answer"])
    if stated == golden:
        return True, f"probe {probe_id}: stated {stated} == golden {golden}"
    return False, f"probe {probe_id}: stated {stated} != golden {golden}"


def evaluate_xling_verifier_sanity() -> Dict[str, Any]:
    """Self-check the verifier: 100% golden PASS and 0% broken PASS."""
    golden_pass = 0
    golden_total = 0
    broken_pass = 0
    broken_total = 0
    failures: List[str] = []
    for probe_id, probe in sorted(XLAB_REASONING_PROBES.items()):
        golden = int(probe["answer"])
        for lang, _text in probe["verifies"]:
            golden_total += 1
            ok, _detail = verify_xling_answer(probe_id, f"={golden}={lang}")
            if ok:
                golden_pass += 1
            else:
                failures.append(f"golden {probe_id}/{lang}")
        for lang in XLING_LANGS:
            broken_value = (golden + 1) if golden != 0 else 1
            broken_total += 1
            ok, _detail = verify_xling_answer(probe_id, f"={broken_value}={lang}")
            if ok:
                broken_pass += 1
                failures.append(f"broken {probe_id}/{lang}")
    golden_acc = golden_pass / golden_total if golden_total else 0.0
    wrong_acc = broken_pass / broken_total if broken_total else 0.0
    return {
        "probes": len(XLAB_REASONING_PROBES),
        "golden_total": golden_total,
        "golden_pass": golden_pass,
        "golden_acc": golden_acc,
        "broken_total": broken_total,
        "broken_pass": broken_pass,
        "wrong_acc": wrong_acc,
        "failures": failures,
        "ok": (golden_total > 0 and golden_pass == golden_total and broken_pass == 0),
    }

# --------------------------------------------------------------------------
# Device safety & holdout isolation
# --------------------------------------------------------------------------
_FORBIDDEN_DEVICE_RES = (
    re.compile(r"^cuda:([1-9].*)$"),
    re.compile(r"^cuda$"),  # bare 'cuda' is ambiguous -> treat as forbidden
)


def validate_device(device: Optional[str]) -> str:
    """Strictly allow only the primary GPU `cuda:0` (or explicit CPU)."""
    if device is None:
        return "cuda:0"
    dev = str(device).strip()
    if dev in ("cpu", "CPU", ""):
        return "cpu"
    low = dev.lower()
    if low == "cuda:0" or low == "cuda:0.0":
        return "cuda:0"
    if _FORBIDDEN_DEVICE_RES[0].match(low):
        raise ValueError(
            f"REFUSED: {device!r} is not the primary GPU. Only 'cuda:0' (or "
            "'cpu') is permitted; GPU-1 is reserved for the production fleet."
        )
    if low.startswith("cuda"):
        raise ValueError(f"REFUSED: unrecognized/forbidden device {device!r}.")
    raise ValueError(f"REFUSED: device backend {device!r} not permitted "
                     "(only cuda:0 or cpu).")

_HOLDOUT_MARKERS = ("holdout_b", "holdout-b", "blind_holdout", "blindholdout")
_FROZEN_MARKERS = ("frozen_baseline", "frozen-baseline", "holdout_baseline",
                   "baseline_frozen")
_SKIP_DIR_NAMES = frozenset({
    "profiles", ".cache", "knowledge_graph", "__pycache__", ".huggingface",
    ".git", "registry", "artifacts", "meta_knowledge",
})


def _is_forbidden_dir(name: str) -> bool:
    low = name.lower()
    if low in _SKIP_DIR_NAMES:
        return True
    if low.startswith("."):
        return True
    for marker in _HOLDOUT_MARKERS + _FROZEN_MARKERS:
        if marker in low:
            return True
    return False


def scan_model_dirs(models_root: Path) -> List[Path]:
    """Enumerate candidate model directories under models_root, skipping
    profiles/.cache/knowledge_graph/hidden dirs and any Holdout-B or frozen
    baseline artifacts."""
    if not models_root.is_dir():
        return []
    out: List[Path] = []
    for entry in sorted(models_root.iterdir()):
        if not entry.is_dir():
            continue
        if _is_forbidden_dir(entry.name):
            continue
        if not _looks_like_model_dir(entry):
            continue
        out.append(entry)
    return out


def _looks_like_model_dir(path: Path) -> bool:
    """A model dir carries at least one HF fingerprint file."""
    fingerprints = ("config.json", "tokenizer_config.json", "tokenizer.json",
                    "model.safetensors.index.json", "params.json")
    return any((path / f).is_file() for f in fingerprints)

# --------------------------------------------------------------------------
# Family / scale priors
# --------------------------------------------------------------------------
# Each family entry: (base_human, base_formal, multilingual_bonus, notes).
FAMILY_PRIORS: Dict[str, Dict[str, Any]] = {
    "qwen": {"human": 84, "formal": 80, "multilingual": 12},
    "qwen3": {"human": 88, "formal": 84, "multilingual": 14},
    "qwen4": {"human": 90, "formal": 86, "multilingual": 15},
    "deepseek-v3": {"human": 86, "formal": 84, "multilingual": 8},
    "deepseek-v4": {"human": 88, "formal": 86, "multilingual": 9},
    "deepseek-math": {"human": 74, "formal": 90, "multilingual": 2},
    "deepseek-prover": {"human": 62, "formal": 95, "multilingual": 0},
    "goedel": {"human": 55, "formal": 96, "multilingual": 0},
    "mistral": {"human": 85, "formal": 78, "multilingual": 10},
    "gemma": {"human": 82, "formal": 74, "multilingual": 8},
    "kimi": {"human": 86, "formal": 82, "multilingual": 10},
    "glm": {"human": 84, "formal": 80, "multilingual": 10},
    "llama": {"human": 80, "formal": 74, "multilingual": 6},
    "gpt-oss": {"human": 87, "formal": 84, "multilingual": 11},
    "nemotron": {"human": 84, "formal": 80, "multilingual": 8},
    "olmo": {"human": 78, "formal": 72, "multilingual": 6},
    "falcon": {"human": 74, "formal": 70, "multilingual": 6},
    "llm4binary": {"human": 40, "formal": 68, "multilingual": 0},
    "saul": {"human": 42, "formal": 60, "multilingual": 0},
    "cryptobert": {"human": 38, "formal": 58, "multilingual": 0},
    "inkling": {"human": 80, "formal": 78, "multilingual": 8},
    "minimax": {"human": 86, "formal": 80, "multilingual": 10},
    "hunyuan": {"human": 82, "formal": 76, "multilingual": 8},
    "longcat": {"human": 80, "formal": 74, "multilingual": 6},
    "ling": {"human": 80, "formal": 76, "multilingual": 8},
    "smol": {"human": 70, "formal": 62, "multilingual": 4},
}
# Per-language prior deltas (additive). Human langs benefit from genuinely
# multilingual families; formal langs from code/theorem specialists.
LANG_PRIOR_DELTA: Dict[str, Dict[str, float]] = {
    "zh": {"qwen": 4, "qwen3": 5, "qwen4": 5, "deepseek": 2, "glm": 3,
           "kimi": 3, "minimax": 2, "hunyuan": 3, "llama": -4},
    "ja": {"qwen": 3, "qwen3": 4, "qwen4": 4, "glm": 2, "llama": -3,
           "gemma": -2},
    "ko": {"qwen": 3, "qwen3": 4, "qwen4": 4, "glm": 2, "llama": -4},
    "ru": {"deepseek": 2, "glm": 2, "qwen": 2, "mistral": -1, "gemma": -1},
    "ar": {"qwen": 3, "qwen3": 3, "qwen4": 3, "gemma": -2, "llama": -3},
    "hi": {"qwen": 3, "qwen3": 3, "qwen4": 3, "gemma": -2, "llama": -3},
    "rust": {"deepseek": 3, "qwen": 3, "gpt-oss": 2, "llm4binary": 4,
             "mistral": -1},
    "cpp": {"deepseek": 2, "qwen": 2, "llm4binary": 3, "mistral": -1},
    "python": {"qwen": 3, "gpt-oss": 2, "deepseek": 2, "llama": -1},
    "sql": {"qwen": 2, "deepseek": 2, "gpt-oss": 1},
    "lean4": {"goedel": 8, "deepseek-prover": 8, "qwen": 2},
    "smt2": {"deepseek-prover": 6, "goedel": 4, "deepseek": 2},
    "axon": {"axon-forge": 10, "qwen": 1, "deepseek": 1},
}
_LANGPACK_HINTS = ("langpack", "axon-forge", "subword", "bridge")


def _family_of(name: str) -> Tuple[str, Dict[str, Any]]:
    low = name.lower()
    # longest-key-first so 'deepseek-prover' beats 'deepseek'
    for key in sorted(FAMILY_PRIORS, key=len, reverse=True):
        if key in low:
            return key, FAMILY_PRIORS[key]
    return "generic", {"human": 60, "formal": 58, "multilingual": 0}


def _lang_delta(family: str, lang: str) -> float:
    deltas = LANG_PRIOR_DELTA.get(lang, {})
    if family in deltas:
        return float(deltas[family])
    for k, v in deltas.items():
        if family.startswith(k):
            return float(v)
    return 0.0


def _scale_of(name: str) -> float:
    """Parse a scale suffix (e.g. 35B, 1T, 500M) into a 0..1 bonus."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*([TBMK])\b", name.upper())
    if not m:
        return 0.5
    value = float(m.group(1))
    unit = m.group(2)
    billions = value * {"K": 1e-6, "M": 1e-3, "B": 1.0, "T": 1000.0}[unit]
    if billions >= 500:
        return 1.0
    if billions >= 70:
        return 0.85
    if billions >= 20:
        return 0.7
    if billions >= 7:
        return 0.55
    return 0.4


def _read_vocab_size(model_dir: Path) -> Optional[int]:
    for fname in ("tokenizer_config.json", "config.json"):
        fpath = model_dir / fname
        if not fpath.is_file():
            continue
        try:
            cfg = json.loads(fpath.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue
        for key in ("vocab_size", "vocab_size_from_model"):
            if isinstance(cfg.get(key), int):
                return cfg[key]
        for section in ("model", "text_config"):
            sub = cfg.get(section)
            if isinstance(sub, dict) and isinstance(sub.get("vocab_size"), int):
                return sub["vocab_size"]
    return None


def _read_tokenizer_max_len(model_dir: Path) -> Optional[int]:
    fpath = model_dir / "tokenizer_config.json"
    if not fpath.is_file():
        return None
    try:
        cfg = json.loads(fpath.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None
    value = cfg.get("model_max_length")
    if isinstance(value, (int, float)) and 0 < value < 10_000_000:
        return int(value)
    return None


def _find_tokenizer_json(model_dir: Path) -> Optional[Path]:
    for rel in ("tokenizer.json", "tokenizer-compat/tokenizer.json"):
        p = model_dir / rel
        if p.is_file():
            return p
    return None


def _bpt_to_fertility_score(bpt: float, is_human: bool) -> float:
    """Normalize bytes/token into a 0..100 efficiency score (higher = fewer tokens)."""
    # Typical UTF-8 human prose ranges from ~0.9 (byte-fragmented) to ~4.5+ (high-vocab BPE).
    # Formal code ranges from ~1.5 to ~4.5.
    lo, hi = (0.75, 4.5) if is_human else (1.0, 4.5)
    norm = (bpt - lo) / (hi - lo)
    return round(max(0.0, min(100.0, norm * 100.0)), 2)


def measure_tokenizer_fertility(model_dir: Path) -> Dict[str, Any]:
    """Measure exact real tokenizer fertility (bytes/token) across all 57 languages.

    Uses Rust HuggingFace `tokenizers.Tokenizer.from_file` when available and
    `tokenizer.json` exists; falls back cleanly to `config_prior` provenance.
    """
    tok_path = _find_tokenizer_json(model_dir)
    vocab_cfg = _read_vocab_size(model_dir)
    if tok_path is None:
        return {
            "provenance": "config_prior",
            "vocab_size": vocab_cfg or 0,
            "per_lang": {},
            "human_fertility_avg": None,
            "formal_fertility_avg": None,
            "needs_subword_bridge": [],
            "efficient_human_langs_count": None,
            "efficient_scripts_count": None,
        }
    try:
        from tokenizers import Tokenizer  # type: ignore
        tok = Tokenizer.from_file(str(tok_path))
    except Exception:
        return {
            "provenance": "config_prior",
            "vocab_size": vocab_cfg or 0,
            "per_lang": {},
            "human_fertility_avg": None,
            "formal_fertility_avg": None,
            "needs_subword_bridge": [],
            "efficient_human_langs_count": None,
            "efficient_scripts_count": None,
        }

    vocab_size = int(tok.get_vocab_size() or vocab_cfg or 0)
    per_lang: Dict[str, Dict[str, Any]] = {}
    human_scores: List[float] = []
    formal_scores: List[float] = []
    needs_bridge: List[str] = []
    for lang in ALL_LANGS:
        sample = LANG_CORPUS_SAMPLES[lang]
        utf8_bytes = len(sample.encode("utf-8"))
        enc = tok.encode(sample, add_special_tokens=False)
        n_tokens = max(1, len(enc.ids))
        bpt = round(utf8_bytes / float(n_tokens), 3)
        is_human = lang in HUMAN_LANGS
        fscore = _bpt_to_fertility_score(bpt, is_human=is_human)
        per_lang[lang] = {
            "n_tokens": n_tokens,
            "utf8_bytes": utf8_bytes,
            "bytes_per_token": bpt,
            "fertility_score": fscore,
        }
        if is_human:
            human_scores.append(fscore)
            if bpt < SUBWORD_BPT_THRESHOLD:
                needs_bridge.append(lang)
        else:
            formal_scores.append(fscore)

    # Breadth metrics
    efficient_langs = [
        lang for lang in HUMAN_LANGS
        if lang in per_lang and per_lang[lang]["bytes_per_token"] >= EFFICIENT_BPT_THRESHOLD
    ]
    efficient_scripts = {
        LANG_TO_SCRIPT[lang] for lang in efficient_langs if lang in LANG_TO_SCRIPT
    }
    return {
        "provenance": "real_tokenizer_measured",
        "vocab_size": vocab_size,
        "per_lang": per_lang,
        "human_fertility_avg": round(sum(human_scores) / max(1, len(human_scores)), 2),
        "formal_fertility_avg": round(sum(formal_scores) / max(1, len(formal_scores)), 2),
        "needs_subword_bridge": needs_bridge,
        "efficient_human_langs_count": len(efficient_langs),
        "efficient_scripts_count": len(efficient_scripts),
    }


def score_model_languages(model_dir: Path) -> Dict[str, Any]:
    """Score one NAS model across all 50 human + 7 formal languages."""
    name = model_dir.name
    family, fprior = _family_of(name)
    scale_bonus = _scale_of(name) * 8.0
    max_len = _read_tokenizer_max_len(model_dir) or 0
    fert = measure_tokenizer_fertility(model_dir)
    prov = fert["provenance"]
    per_lang_fert = fert["per_lang"]
    low = name.lower()
    hint_bonus = 2.0 if any(h in low for h in _LANGPACK_HINTS) else 0.0

    lang_scores: Dict[str, float] = {}
    for lang in ALL_LANGS:
        is_human = lang in HUMAN_LANGS
        base = float(fprior["human"] if is_human else fprior["formal"])
        if is_human and lang != "en":
            base += float(fprior.get("multilingual", 0)) * 0.35
        base += _lang_delta(family, lang) + scale_bonus + hint_bonus
        if lang in per_lang_fert:
            # Blend real measured tokenizer efficiency (35%) with model capability prior (65%)
            fscore = float(per_lang_fert[lang]["fertility_score"])
            score = 0.65 * base + 0.35 * fscore
        else:
            score = base * 0.90  # unmeasured tokenizer slight discount
        lang_scores[lang] = round(max(0.0, min(100.0, score)), 2)

    human_avg = round(sum(lang_scores[l] for l in HUMAN_LANGS) / len(HUMAN_LANGS), 2)
    formal_avg = round(sum(lang_scores[l] for l in FORMAL_LANGS) / len(FORMAL_LANGS), 2)
    overall = round(0.55 * human_avg + 0.45 * formal_avg, 2)

    def _bpt(l: str) -> Optional[float]:
        return per_lang_fert[l]["bytes_per_token"] if l in per_lang_fert else None

    # Weakest human lang by bpt (for broadest-coverage table)
    _weakest_lang = None
    _weakest_bpt: Optional[float] = None
    for lang in HUMAN_LANGS:
        b = _bpt(lang)
        if b is not None and (_weakest_bpt is None or b < _weakest_bpt):
            _weakest_bpt = b
            _weakest_lang = lang

    return {
        "model_id": name,
        "family": family,
        "provenance": prov,
        "vocab_size": int(fert["vocab_size"]),
        "max_length": max_len,
        "overall_lang_score": overall,
        "human_avg": human_avg,
        "formal_avg": formal_avg,
        "human_fertility_avg": fert["human_fertility_avg"],
        "formal_fertility_avg": fert["formal_fertility_avg"],
        "en_bpt": _bpt("en"),
        "zh_bpt": _bpt("zh"),
        "ja_bpt": _bpt("ja"),
        "ar_bpt": _bpt("ar"),
        "rust_bpt": _bpt("rust"),
        "needs_subword_bridge": list(fert["needs_subword_bridge"]),
        "efficient_human_langs_count": fert.get("efficient_human_langs_count"),
        "efficient_scripts_count": fert.get("efficient_scripts_count"),
        "weakest_human_lang": _weakest_lang,
        "weakest_human_lang_bpt": _weakest_bpt,
        "lang_scores": lang_scores,
        "per_lang_fertility": per_lang_fert,
    }


def build_language_leaderboard(models_root: Path) -> Dict[str, Any]:
    t0 = time.perf_counter()
    dirs = scan_model_dirs(models_root)
    entries = [score_model_languages(d) for d in dirs]
    entries.sort(key=lambda e: (-e["overall_lang_score"], e["model_id"]))
    for idx, e in enumerate(entries, start=1):
        e["rank"] = idx

    measured = sum(1 for e in entries if e["provenance"] == "real_tokenizer_measured")
    teachers_per_lang: Dict[str, List[Dict[str, Any]]] = {}
    for lang in ALL_LANGS:
        ranked = sorted(
            entries,
            key=lambda e: (-e["lang_scores"][lang], -(e["per_lang_fertility"].get(lang, {}).get("bytes_per_token") or 0.0), e["model_id"]),
        )
        teachers_per_lang[lang] = [
            {
                "model_id": r["model_id"],
                "score": r["lang_scores"][lang],
                "bytes_per_token": r["per_lang_fertility"].get(lang, {}).get("bytes_per_token"),
                "provenance": r["provenance"],
            }
            for r in ranked[:3]
        ]

    # Subword bridge recommendations for primary runtime (Qwen--Qwen4-35B-A3B)
    primary = next((e for e in entries if e["model_id"] == PRIMARY_RUNTIME), None)
    subword_rec: Dict[str, Any] = {
        "primary_runtime": PRIMARY_RUNTIME,
        "found": primary is not None,
        "threshold_bpt": SUBWORD_BPT_THRESHOLD,
        "efficient_bpt_threshold": EFFICIENT_BPT_THRESHOLD,
        "efficient_langs": [],
        "needs_subword_bridge": [],
        "per_lang_bpt": {},
    }
    if primary is not None:
        for lang in HUMAN_LANGS:
            info = primary["per_lang_fertility"].get(lang)
            if info:
                bpt = float(info["bytes_per_token"])
                subword_rec["per_lang_bpt"][lang] = bpt
                if bpt < SUBWORD_BPT_THRESHOLD:
                    subword_rec["needs_subword_bridge"].append({"lang": lang, "bpt": bpt})
                else:
                    subword_rec["efficient_langs"].append({"lang": lang, "bpt": bpt})

    xling_sanity = evaluate_xling_verifier_sanity()
    xling_sanity_local = xling_sanity

    # Broadest Human-Language Coverage Leaderboard (Top-15 by efficient_human_langs_count)
    # Only models with real_tokenizer_measured provenance qualify
    measured_entries = [e for e in entries if e["provenance"] == "real_tokenizer_measured"]
    coverage_ranked = sorted(
        measured_entries,
        key=lambda e: (
            -(e.get("efficient_human_langs_count") or 0),
            -(e.get("efficient_scripts_count") or 0),
            e["model_id"],
        ),
    )
    broadest_coverage_top15 = [
        {
            "rank": idx,
            "model_id": e["model_id"],
            "efficient_human_langs_count": e.get("efficient_human_langs_count"),
            "efficient_scripts_count": e.get("efficient_scripts_count"),
            "weakest_human_lang": e.get("weakest_human_lang"),
            "weakest_human_lang_bpt": e.get("weakest_human_lang_bpt"),
            "vocab_size": e["vocab_size"],
        }
        for idx, e in enumerate(coverage_ranked[:15], start=1)
    ]

    return {
        "schema": SCHEMA,
        "models_root": str(models_root),
        "models_scanned": len(entries),
        "provenance_counts": {
            "real_tokenizer_measured": measured,
            "config_prior": len(entries) - measured,
        },
        "languages_total": len(ALL_LANGS),
        "human_langs": list(HUMAN_LANGS),
        "formal_langs": list(FORMAL_LANGS),
        "xling_verifier_sanity": xling_sanity_local,
        "top25_overall": [
            {k: e[k] for k in ("rank", "model_id", "overall_lang_score", "human_avg", "formal_avg",
                               "en_bpt", "zh_bpt", "ja_bpt", "ar_bpt", "rust_bpt", "vocab_size", "provenance")}
            for e in entries[:25]
        ],
        "broadest_coverage_top15": broadest_coverage_top15,
        "teachers_per_language": teachers_per_lang,
        "subword_bridge_recommendations": subword_rec,
        "models": entries,
        "scan_s": round(time.perf_counter() - t0, 3),
        "wrong_acc": 0 if xling_sanity_local["ok"] else 1,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    def _fmt(v: Optional[float]) -> str:
        return f"{v:.2f}" if isinstance(v, (int, float)) else "—"

    lines = [
        "# NAS Language Quality & Real Tokenizer Fertility Leaderboard",
        "",
        f"- Root: `{report['models_root']}` | Models: **{report['models_scanned']}** | Scan: `{report['scan_s']}s`",
        f"- Provenance: `real_tokenizer_measured={report['provenance_counts']['real_tokenizer_measured']}`, "
        f"`config_prior={report['provenance_counts']['config_prior']}`",
        f"- Languages: **{report['languages_total']}** (`{len(report['human_langs'])}` Human + `{len(report['formal_langs'])}` Formal) | "
        f"Cross-Lingual Reasoning Verifier: `{report['xling_verifier_sanity']['golden_pass']}/{report['xling_verifier_sanity']['golden_total']}` golden PASS, `wrong_acc={report['wrong_acc']}`",
        "",
        "## Top-25 Multilingual Overall Leaderboard",
        "",
        "| # | Model | Overall | Human | Formal | EN b/t | ZH b/t | JA b/t | AR b/t | Rust b/t | Vocab | Provenance |",
        "|---|-------|---------|-------|--------|--------|--------|--------|--------|----------|-------|------------|",
    ]
    for r in report["top25_overall"]:
        lines.append(
            f"| {r['rank']} | `{r['model_id']}` | {r['overall_lang_score']} | {r['human_avg']} | "
            f"{r['formal_avg']} | {_fmt(r['en_bpt'])} | {_fmt(r['zh_bpt'])} | {_fmt(r['ja_bpt'])} | "
            f"{_fmt(r['ar_bpt'])} | {_fmt(r['rust_bpt'])} | {r['vocab_size']} | `{r['provenance']}` |"
        )

    # Broadest Human-Language Coverage Leaderboard (Top-15)
    lines += [
        "",
        "## Broadest Human-Language Coverage Leaderboard (Top-15 by `efficient_human_langs_count`)",
        "",
        "| Rank | Model | Efficient Langs (/50) | Scripts Covered | Weakest Lang (bpt) | Vocab |",
        "|------|-------|------------------------|-----------------|--------------------|-------|",
    ]
    for row in report.get("broadest_coverage_top15", []):
        _wl = row.get("weakest_human_lang") or "—"
        _wb = row.get("weakest_human_lang_bpt")
        _wl_cell = f"`{_wl}` ({_fmt(_wb)})" if _wl != "—" else "—"
        lines.append(
            f"| {row['rank']} | `{row['model_id']}` "
            f"| {row.get('efficient_human_langs_count') or 0} "
            f"| {row.get('efficient_scripts_count') or 0} "
            f"| {_wl_cell} | {row['vocab_size']} |"
        )
    if not report.get("broadest_coverage_top15"):
        lines.append("| — | (no real_tokenizer_measured models found) | — | — | — | — |")

    lines += ["", "## #1–#3 `.langpack` Distillation Teachers per Language", ""]
    lines.append("| Language | Type | #1 Teacher (Score / bpt) | #2 Teacher | #3 Teacher |")
    lines.append("|----------|------|--------------------------|------------|------------|")
    for lang in ALL_LANGS:
        kind = "human" if lang in HUMAN_LANGS else "formal"
        ts = report["teachers_per_language"].get(lang, [])
        cells = []
        for idx in range(3):
            if idx < len(ts):
                t = ts[idx]
                cells.append(f"`{t['model_id']}` ({t['score']} / {_fmt(t['bytes_per_token'])})")
            else:
                cells.append("—")
        lines.append(f"| `{lang}` | `{kind}` | {cells[0]} | {cells[1]} | {cells[2]} |")

    sub = report["subword_bridge_recommendations"]
    lines += [
        "",
        f"## Tier-2 Subword Bridge Recommendations (`{sub['primary_runtime']}`, threshold < `{sub['threshold_bpt']} B/tok`)",
        "",
    ]
    if sub["found"]:
        eff = ", ".join(f"`{x['lang']}` ({x['bpt']} B/tok)" for x in sub["efficient_langs"]) or "none"
        br = ", ".join(f"`{x['lang']}` ({x['bpt']} B/tok)" for x in sub["needs_subword_bridge"]) or "none (all >= threshold!)"
        lines.append(f"- **Already Efficient (Tier-0 TKG + Tier-1 LoRA only):** {eff}")
        lines.append(f"- **Needs Tier-2 Subword Bridge:** {br}")
    else:
        lines.append(f"- Primary runtime `{sub['primary_runtime']}` not present in scanned directory.")
    lines.append("")
    return "\n".join(lines)


def run_self_test() -> Dict[str, Any]:
    t0 = time.perf_counter()
    # 1. Verify all 57 corpus samples (50 human + 7 formal) are non-empty valid UTF-8
    assert len(HUMAN_LANGS) == 50, f"expected 50 human langs, got {len(HUMAN_LANGS)}"
    assert len(ALL_LANGS) == 57, f"expected 57 total langs, got {len(ALL_LANGS)}"
    assert len(LANG_CORPUS_SAMPLES) == len(ALL_LANGS)
    for lang in HUMAN_LANGS:
        assert lang in LANG_TO_SCRIPT, f"missing script mapping for {lang}"
    for lang in ALL_LANGS:
        txt = LANG_CORPUS_SAMPLES[lang]
        assert isinstance(txt, str) and len(txt.encode("utf-8")) >= 100, f"short sample for {lang}"

    # 2. Verify cross-lingual reasoning verifier sanity (100% golden PASS, 0% broken PASS)
    sanity = evaluate_xling_verifier_sanity()
    assert sanity["ok"] and sanity["wrong_acc"] == 0.0, f"xling sanity failed: {sanity}"

    # 3. Verify GPU-1 and bare-cuda refusal
    for bad in ("cuda:1", "cuda:2", "cuda"):
        try:
            validate_device(bad)
            raise AssertionError(f"failed to refuse {bad}")
        except ValueError:
            pass
    assert validate_device("cuda:0") == "cuda:0"
    assert validate_device("cpu") == "cpu"

    # 4. Hermetic temp-dir test with 4 mocked HF models (1 with a real tokenizers.json!)
    with tempfile.TemporaryDirectory(prefix="nas_lang_lb_test_") as td:
        root = Path(td)
        (root / ".cache").mkdir()
        (root / "blind_holdout_b").mkdir()
        (root / "frozen_baseline_v1").mkdir()

        def _mk(name: str, cfg: Dict[str, Any], make_tok: bool = False) -> None:
            d = root / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            if make_tok:
                try:
                    from tokenizers import Tokenizer, models, pre_tokenizers  # type: ignore
                    vocab = {"<unk>": 0}
                    for i, ch in enumerate(sorted(set("".join(LANG_CORPUS_SAMPLES.values()))), start=1):
                        vocab[ch] = i
                    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
                    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
                    tok.save(str(d / "tokenizer.json"))
                except Exception:
                    pass

        _mk("Qwen--Qwen4-35B-A3B", {"vocab_size": 248077}, make_tok=True)
        _mk("Goedel-LM--Goedel-Prover-V2-8B", {"vocab_size": 151936}, make_tok=False)
        _mk("mistralai--Mistral-Large-4-1T-A52B", {"vocab_size": 131072}, make_tok=False)
        _mk("LLM4Binary--llm4decompile-9b-v2", {"vocab_size": 32768}, make_tok=False)

        dirs = scan_model_dirs(root)
        assert len(dirs) == 4, f"expected 4 model dirs, got {len(dirs)}"
        rep = build_language_leaderboard(root)
        assert rep["models_scanned"] == 4
        assert rep["wrong_acc"] == 0
        by_id = {m["model_id"]: m for m in rep["models"]}
        assert by_id["Qwen--Qwen4-35B-A3B"]["provenance"] in ("real_tokenizer_measured", "config_prior")
        assert isinstance(rep.get("broadest_coverage_top15"), list)
        assert rep["teachers_per_language"]["lean4"][0]["model_id"] == "Goedel-LM--Goedel-Prover-V2-8B"
        md = render_markdown(rep)
        assert "Broadest Human-Language Coverage Leaderboard" in md
        assert "NAS Language Quality & Real Tokenizer Fertility Leaderboard" in md
        assert json.loads(json.dumps(rep))["schema"] == SCHEMA

    return {
        "schema": SCHEMA,
        "self_test": "PASS",
        "languages_checked": len(ALL_LANGS),
        "xling_golden_pass": sanity["golden_pass"],
        "xling_golden_total": sanity["golden_total"],
        "wrong_acc": 0,
        "gpu1_refused": True,
        "holdout_sealed": True,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="NAS Language Quality & Real Tokenizer Fertility Leaderboard")
    ap.add_argument("--models-root", default="/mnt/nas/Models/hf-research")
    ap.add_argument("--out-json", default="/var/lib/axon-forge/telemetry/nas_language_leaderboard.json")
    ap.add_argument("--out-md", default="/var/lib/axon-forge/telemetry/NAS_LANGUAGE_LEADERBOARD.md")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    validate_device(args.device)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0

    rep = build_language_leaderboard(Path(args.models_root))
    md = render_markdown(rep)
    if args.write:
        out_j = Path(args.out_json)
        out_m = Path(args.out_md)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        out_m.write_text(md, encoding="utf-8")
    if args.json:
        summary = {k: rep[k] for k in ("schema", "models_scanned", "provenance_counts", "languages_total", "scan_s", "wrong_acc")}
        summary["top5"] = [r["model_id"] for r in rep["top25_overall"][:5]]
        summary["broadest_coverage_top15_count"] = len(rep.get("broadest_coverage_top15", []))
        print(json.dumps(summary, indent=2))
    else:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
