import re


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])[\s,]+|\n+|(?<=\d\.),", str(text))
    return [p.strip(" ,;:") for p in parts if len(p.strip(" ,;:")) > 2]

CONDITIONS = {
    "hypertension": r"hypertension|high blood pressure",
    "diabetes": r"diabet(?:es|ic)",
    "asthma": r"\basthma\b",
    "coronary artery disease": r"coronary artery disease|\bCAD\b",
    "COPD": r"\bCOPD\b|emphysema",
    "obesity": r"\bobes(?:e|ity)\b",
    "depression": r"\bdepression\b",
    "cancer": r"\bcancer\b|\bcarcinoma\b",
}

NEGATION = re.compile(
    r"\b(no|not|denies|denied|without|negative for|free of|"
    r"absence of|no evidence of|ruled out)\b",
    re.I
)

UNCERTAIN = re.compile(
    r"\b(possible|possibly|suspected|suspect|probable|"
    r"questionable|rule out|may have|might have)\b",
    re.I
)

FAMILY = re.compile(
    r"\b(mother|father|brother|sister|son|daughter|"
    r"grandmother|grandfather|aunt|uncle|family history)\b",
    re.I
)


def first(pattern, text):
    match = re.search(pattern, text, re.I)
    return match.group(1) if match else None


def extract_patient_info(text):
    age = None
    sex = None

    sentences = split_sentences(text)

    for sentence in sentences:

        if FAMILY.search(sentence):
            continue

        if age is None:
            match = re.search(
                r"\b(\d{1,3})[- ]?(?:year|yr)s?[- ]?old\b",
                sentence,
                re.I
            )

            if match:
                value = int(match.group(1))
                if 0 <= value <= 120:
                    age = value

        if sex is None:
            if re.search(r"\b(female|woman|girl)\b", sentence, re.I):
                sex = "female"

            elif re.search(r"\b(male|man|boy|gentleman)\b", sentence, re.I):
                sex = "male"

        if age is not None and sex is not None:
            break

    return {
        "age": age,
        "sex": sex
    }


def extract_conditions(text):
    signals = {}

    for sentence in split_sentences(text):

        for name, pattern in CONDITIONS.items():

            match = re.search(pattern, sentence, re.I)

            if not match:
                continue

            if FAMILY.search(sentence):
                status = "family_history"

            else:
                before = sentence[:match.start()]

                # Limit the scope of negation to the nearest clause
                before = re.split(
                    r"\bbut\b|;|,",
                    before,
                    flags=re.I
                )[-1]

                if UNCERTAIN.search(before):
                    status = "uncertain"

                elif NEGATION.search(before):
                    status = "absent"

                else:
                    status = "present"

            priority = {
                "family_history": 1,
                "absent": 2,
                "uncertain": 3,
                "present": 4
            }

            previous = signals.get(name)

            if previous is None or priority[status] > priority[previous]:
                signals[name] = status

    return signals


def extract(text):

    patient_info = extract_patient_info(text)

    signals = extract_conditions(text)

    return {
        "age": patient_info["age"],
        "sex": patient_info["sex"],

        "vitals": {
            "blood_pressure": first(
                r"(?:blood pressure|\bBP)\D{0,15}(\d{2,3}/\d{2,3})",
                text
            ),

            "heart_rate": first(
                r"(?:heart rate|pulse)\D{0,15}(\d{2,3})",
                text
            ),

            "temperature": first(
                r"temperature\D{0,15}(\d{2,3}(?:\.\d)?)",
                text
            ),
        },

        "condition_signals": signals
    }
