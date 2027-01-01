"""Passage des diagnostics sources aux étiquettes GlowScan.

« Grave » signifie : cancer cutané, maladie bulleuse auto-immune, toxidermie sévère,
ou atteinte cutanée nécrosante ou infectieuse pouvant engager la vie.
Cette liste reste à valider par un dermatologue.
Les kératoses actiniques sont précancéreuses, mais ne sont pas comptées comme graves.
"""
from __future__ import annotations

from collections.abc import Mapping

FAMILIES = ("maligne", "premaligne", "tumeur_benigne", "infection", "inflammation")

# Libellés SCIN exacts (comparés sans tenir compte de la casse).
SCIN_MALIGNANT = frozenset(s.lower() for s in (
    "SCC/SCCIS", "Basal Cell Carcinoma", "Melanoma", "Kaposi's sarcoma of skin", "Skin cancer",
    "Cutaneous T Cell Lymphoma", "Primary cutaneous lymphoma", "B-Cell Cutaneous Lymphoma",
    "Cutaneous metastasis", "Leukemia cutis", "Angiosarcoma of skin", "Paget disease",
    "Dermatofibrosarcoma protuberans", "Adnexal neoplasm",
))
SCIN_SEVERE_OTHER = frozenset(s.lower() for s in (
    "Bullous Pemphigoid", "Pemphigus vulgaris", "Pemphigus foliaceus", "Pemphigus",
    "Acute generalised exanthematous pustulosis", "Stevens-Johnson syndrome",
    "Toxic epidermal necrolysis",
    "Linear IgA disease", "Pemphigoid gestationis",  # doi:10.1159/000131452
    "Pyoderma Gangrenosum",  # doi:10.1111/iwj.70733
    "Calciphylaxis cutis",  # doi:10.1007/s00105-010-2026-4
    "Ecthyma gangrenosum",  # doi:10.1111/j.1525-1470.2003.20608.x
    "RMSF - Rocky Mountain spotted fever",  # doi:10.1016/j.jemermed.2018.02.043
))
SCIN_GRAVE = SCIN_MALIGNANT | SCIN_SEVERE_OTHER

# Ni graves ni bénins tant qu'un dermatologue n'a pas tranché : ces cas sont écartés
# de l'apprentissage et des mesures, sauf si un diagnostic grave suffit à les classer.
SCIN_TO_VALIDATE = frozenset(s.lower() for s in (
    # Prolifération classée bénigne mais associée à des lymphomes : doi:10.1177/1203475417716366
    "Lymphomatoid papulosis", "Neoplasm of uncertain behavior of skin of arm",
    # Bulles sans cause précisée
    "Bullous dermatosis", "Bullous dermatitis", "Bullous dermatitis, NOS",
    "On examination - hemorrhagic bullae",
    # Vascularite nécrosante et ulcères sans cause précisée
    "Cutaneous polyarteritis nodosa", "Skin ulcer", "Chronic ulcer of skin", "Acute ulcer of skin",
    "Foot ulcer", "Mixed diabetic ulcer - foot",
    # Infections profondes : traitement nécessaire, degré d'urgence à fixer
    "Cutaneous leishmaniasis", "Mycetoma", "Leprosy", "Tuberculosis of skin and subcutaneous tissue",
    "Skin and soft tissue atypical mycobacterial infection", "Deep fungal infection",
    "Lymphocutaneous sporotrichosis",
))

_SCIN_FAMILY = {
    "premaligne": ("Actinic Keratosis", "Atypical Nevus"),
    "tumeur_benigne": (
        "SK/ISK", "Melanocytic Nevus", "Hemangioma", "Dermatofibroma", "Cyst", "Lentigo",
        "Epidermal nevus", "Lymphangioma", "Pyogenic granuloma", "Angiokeratoma of skin",
        "Porokeratosis", "Milia"),
    "infection": (
        "Tinea", "Tinea Versicolor", "Herpes Zoster", "Herpes Simplex", "Impetigo", "Folliculitis",
        "Molluscum Contagiosum", "Scabies", "Verruca vulgaris", "Cellulitis", "Abscess", "Syphilis",
        "Viral Exanthem", "Candida intertrigo", "Candida", "Deep fungal infection", "Ecthyma",
        "Skin infection", "Localized skin infection", "Onychomycosis", "Paronychia",
        "Cutaneous larva migrans", "Condyloma acuminatum", "Hand foot and mouth disease",
        "Skin and soft tissue atypical mycobacterial infection", "Leprosy"),
    "inflammation": (
        "Eczema", "Allergic Contact Dermatitis", "Irritant Contact Dermatitis", "Urticaria", "Psoriasis",
        "Acute dermatitis, NOS", "Hypersensitivity", "Leukocytoclastic Vasculitis", "Acne", "Drug Rash",
        "Pigmented purpuric eruption", "Lichen planus/lichenoid eruption", "Pityriasis rosea",
        "Lichen Simplex Chronicus", "Stasis Dermatitis", "CD - Contact dermatitis", "Granuloma annulare",
        "Rosacea", "Acute and chronic dermatitis", "Seborrheic Dermatitis", "Photodermatitis",
        "Erythema multiforme", "Cutaneous lupus", "Intertrigo", "Pityriasis lichenoides",
        "Prurigo nodularis", "Chronic dermatitis, NOS", "Perioral Dermatitis", "Infected eczema",
        "Insect Bite", "Contact dermatitis, NOS", "Hidradenitis"),
}
SCIN_FAMILY = {label.lower(): fam for fam, labels in _SCIN_FAMILY.items() for label in labels}
SCIN_FAMILY.update({label: "maligne" for label in SCIN_MALIGNANT})

# Poids minimal du diagnostic différentiel pour qu'un cas SCIN soit étiqueté grave.
SCIN_GRAVE_MIN_WEIGHT = 1 / 3


def scin_labels(differential: Mapping[str, float]) -> tuple[float | None, str | None]:
    """Renvoie (grave, famille) pour un diagnostic différentiel pondéré.

    grave = 1 si le poids grave atteint le seuil, 0 s'il est nul, None entre les deux
    ou si un diagnostic à valider est cité. Un cas ambigu n'est ni appris ni compté bénin.
    """
    if not differential:
        return None, None
    total = sum(differential.values())
    if total <= 0:
        return None, None
    weight = sum(w for k, w in differential.items() if k.lower() in SCIN_GRAVE) / total
    unsettled = any(k.lower() in SCIN_TO_VALIDATE for k in differential)
    if weight >= SCIN_GRAVE_MIN_WEIGHT:
        grave = 1.0
    else:
        grave = 0.0 if weight == 0 and not unsettled else None
    top = max(differential, key=differential.__getitem__).lower()
    return grave, SCIN_FAMILY.get(top)


def isic_labels(diagnosis_1: str | None, diagnosis_3: str | None) -> tuple[float | None, str | None]:
    """Renvoie (grave, famille) pour une image ISIC."""
    if diagnosis_1 == "Malignant":
        return 1.0, "maligne"
    if diagnosis_1 == "Benign":
        return 0.0, "tumeur_benigne"
    if diagnosis_1 == "Indeterminate" and diagnosis_3 == "Solar or actinic keratosis":
        return 0.0, "premaligne"
    return None, None


# Groupes d'infections. Un diagnostic absent de ces listes compte comme non infectieux.
INFECTION_GROUPS = ("mycose", "bacterie", "virus", "parasite")
_SCIN_INFECTION = {
    "mycose": (
        "Tinea", "Tinea Versicolor", "Candida", "Candida intertrigo", "Candidal intertrigo",
        "Candida infection of flexural skin", "Onychomycosis", "Fungal dermatosis", "Fungal dermatitis",
        "Majocchi granuloma", "Majocchi's granuloma", "Deep fungal infection", "Mycetoma",
        "Lymphocutaneous sporotrichosis", "Infection of toe web"),
    "bacterie": (
        "Impetigo", "Secondary impetiginization", "Folliculitis", "Ecthyma", "Ecthyma gangrenosum",
        "Cellulitis", "Cellulitis of hand excluding finger", "Erysipelas", "Abscess", "Furuncle",
        "Paronychia", "Skin infection", "Infection of skin", "Localized skin infection",
        "Localised skin infection", "Local infection of wound", "Infection of tick bite", "Pyoderma",
        "Bacterial pyoderma", "Infected eczema", "Syphilis", "Leprosy", "Erythema migrans",
        "Cutaneous lyme disease", "RMSF - Rocky Mountain spotted fever", "Cat scratch disease",
        "Skin and soft tissue atypical mycobacterial infection",
        "Tuberculosis of skin and subcutaneous tissue"),
    "virus": (
        "Herpes Zoster", "Herpes Simplex", "Molluscum Contagiosum", "Verruca vulgaris",
        "Condyloma acuminatum", "Viral Exanthem", "Hand foot and mouth disease", "Chicken pox exanthem",
        "Viral dermatological disorders", "Viral infection of skin", "Papular acrodermatitis of childhood",
        "unilateral laterothoracic exanthem"),
    "parasite": (
        "Scabies", "Infestation caused by Sarcoptes scabiei var bovis", "Cutaneous larva migrans",
        "Cutaneous leishmaniasis", "Dermatosis caused by lice"),
}
SCIN_INFECTION = {label.lower(): group for group, labels in _SCIN_INFECTION.items() for label in labels}
NOT_INFECTIOUS = "non_infectieux"


def infection_weights(differential: Mapping[str, float]) -> dict[str, float]:
    """Répartit le diagnostic différentiel entre les groupes d'infections et « non infectieux »."""
    total = sum(differential.values())
    if total <= 0:
        return {}
    shares = dict.fromkeys((NOT_INFECTIOUS, *INFECTION_GROUPS), 0.0)
    for label, weight in differential.items():
        shares[SCIN_INFECTION.get(label.lower(), NOT_INFECTIOUS)] += weight / total
    return shares
