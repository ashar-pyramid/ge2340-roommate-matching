"""Survey questions and how each answer is turned into a number.

Column titles match the live Google Form exactly, because a Google Sheets
export uses the question titles as column headers. See survey/questions.md.
"""

CONSENT = "Do you agree to take part?"
GENDER = "Gender"
STAY = "How long do you plan to live in the student residence?"
YEAR = "Year of study"
BEDTIME = "What time do you usually go to bed on weekdays?"
WAKETIME = "What time do you usually wake up on weekdays?"
TIDINESS = "How important is a spotless and clutter-free room to you?"
CLEANING = "How often do you clean your living space?"
MESSY_OK = "A messy or cluttered room does not bother me."
SILENCE = "I prefer studying in absolute silence inside the dorm room."
STUDY_GROUPS = "I frequently host study groups or peers in my room."
ATTENTION = 'To show you are reading carefully, please select "Strongly Agree" for this question.'
GUESTS = "How frequently do you expect to have guests or friends over in the room?"
NOISE_OK = "I am comfortable with noise (music, talking, gaming) during evening hours."
TEMPERATURE = "I prefer the room temperature to be:"
TEXT = "Describe yourself as a roommate (optional)"
PROFILE_PREFIXES = ["Profile A:", "Profile B:", "Profile C:", "Profile D:", "Profile E:"]

CONSENT_YES = "Yes, I agree"
ATTENTION_PASS = "Strongly Agree"

GENDERS_POOLABLE = ["Male", "Female"]  # "Prefer not to say" is kept but not paired

STAY_WEIGHT = {
    "One semester": 1 / 3,
    "One academic year": 2 / 3,
    "More than one academic year": 1.0,
}

BEDTIME_CODE = {
    "Before 11:00 PM": 1,
    "11:00 PM – 12:00 AM": 2,
    "12:00 – 1:00 AM": 3,
    "1:00 – 2:00 AM": 4,
    "After 2:00 AM": 5,
}
WAKETIME_CODE = {
    "Before 7:00 AM": 1,
    "7:00 – 8:00 AM": 2,
    "8:00 – 9:00 AM": 3,
    "9:00 – 10:00 AM": 4,
    "After 10:00 AM": 5,
}
TEMPERATURE_CODE = {
    "Cooler / AC running frequently": 1,
    "Moderate / Balanced": 2,
    "Warmer / Minimal AC": 3,
}

# The 9 lifestyle features used in the pair score: name -> (question, how to encode, min, max).
# "scale" means the answer is already a number 1-5.
FEATURES = {
    "bedtime": (BEDTIME, BEDTIME_CODE, 1, 5),
    "waketime": (WAKETIME, WAKETIME_CODE, 1, 5),
    "tidiness": (TIDINESS, "scale", 1, 5),
    "cleaning": (CLEANING, "scale", 1, 5),
    "silence": (SILENCE, "scale", 1, 5),
    "study_groups": (STUDY_GROUPS, "scale", 1, 5),
    "guests": (GUESTS, "scale", 1, 5),
    "noise_ok": (NOISE_OK, "scale", 1, 5),
    "temperature": (TEMPERATURE, TEMPERATURE_CODE, 1, 3),
}
FEATURE_NAMES = list(FEATURES)

FEATURE_LABELS = {
    "bedtime": "bedtime",
    "waketime": "wake-up time",
    "tidiness": "tidiness",
    "cleaning": "cleaning habits",
    "silence": "need for silence",
    "study_groups": "hosting study groups",
    "guests": "guests",
    "noise_ok": "noise tolerance",
    "temperature": "room temperature",
}

# Profiles A-E from the rating section, encoded on the same scales (see PLAN.md).
# The group should confirm these before the real ratings are analysed.
PROFILES = {
    "A": dict(bedtime=1, waketime=1, tidiness=5, cleaning=5, silence=5, study_groups=1, guests=2, noise_ok=1, temperature=1),
    "B": dict(bedtime=5, waketime=5, tidiness=1, cleaning=1, silence=1, study_groups=3, guests=4, noise_ok=5, temperature=2),
    "C": dict(bedtime=3, waketime=3, tidiness=3, cleaning=3, silence=3, study_groups=2, guests=3, noise_ok=3, temperature=2),
    "D": dict(bedtime=2, waketime=2, tidiness=2, cleaning=2, silence=1, study_groups=4, guests=4, noise_ok=4, temperature=3),
    "E": dict(bedtime=4, waketime=4, tidiness=5, cleaning=5, silence=5, study_groups=1, guests=2, noise_ok=1, temperature=1),
}
