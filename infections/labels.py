"""Maladies infectieuses suivies et lecture de l'avis des dermatologues (différentiel pondéré SCIN)."""
from __future__ import annotations

from collections.abc import Mapping

from glowscan_model.taxonomy import SCIN_INFECTION

FAMILIES = {
    "dermatophytose": "fongique", "pityriasis_versicolor": "fongique", "candidose": "fongique",
    "impetigo": "bacterienne", "folliculite": "bacterienne", "cellulite": "bacterienne", "furoncle": "bacterienne",
    "herpes": "virale", "zona": "virale", "verrue": "virale", "molluscum": "virale",
    "gale": "parasitaire",
}
_SCIN = {
    "dermatophytose": ("Tinea", "Onychomycosis", "Majocchi granuloma", "Majocchi's granuloma"),
    "pityriasis_versicolor": ("Tinea Versicolor",),
    "candidose": ("Candida", "Candida intertrigo", "Candidal intertrigo", "Candida infection of flexural skin"),
    "impetigo": ("Impetigo", "Secondary impetiginization"),
    "folliculite": ("Folliculitis",),
    "cellulite": ("Cellulitis", "Erysipelas", "Cellulitis of hand excluding finger"),
    "furoncle": ("Furuncle", "Abscess"),
    "herpes": ("Herpes Simplex",),
    "zona": ("Herpes Zoster",),
    "verrue": ("Verruca vulgaris",),
    "molluscum": ("Molluscum Contagiosum",),
    "gale": ("Scabies", "Infestation caused by Sarcoptes scabiei var bovis"),
}
SCIN_DISEASE = {label.lower(): disease for disease, labels in _SCIN.items() for label in labels}
# Seules maladies de la liste présentes parmi les 114 étiquettes de Fitzpatrick17k.
FITZPATRICK17K_DISEASE = {"scabies": "gale", "folliculitis": "folliculite"}

NOT_INFECTIOUS = "non_infectieux"
OTHER_INFECTION = "autre_infection"


def read_differential(differential: Mapping[str, float]) -> str | None:
    """Maladie retenue pour un cas, ou None si l'avis est trop incertain.

    Infection : une infection arrive en tête, seule ou à égalité. « Non infectieux » : aucune
    infection n'est citée. Entre les deux, le cas n'est ni appris ni compté.
    """
    if not differential or max(differential.values()) <= 0:
        return None
    top = max(differential.values())
    leaders = {label.lower() for label, weight in differential.items() if weight >= top - 1e-9}
    named = {SCIN_DISEASE[label] for label in leaders if label in SCIN_DISEASE}
    for disease in FAMILIES:  # à égalité entre infections, l'ordre de la liste départage
        if disease in named:
            return disease
    if leaders & SCIN_INFECTION.keys():
        return OTHER_INFECTION
    if not any(label.lower() in SCIN_INFECTION for label in differential):
        return NOT_INFECTIOUS
    return None
