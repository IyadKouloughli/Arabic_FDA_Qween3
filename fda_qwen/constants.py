"""Core Arabic Unicode constants, 17-class diacritic inventory, and slot tables."""

FATHA = chr(0x064E)
DAMMA = chr(0x064F)
KASRA = chr(0x0650)
SUKUN = chr(0x0652)
SHADDA = chr(0x0651)
TANW_F = chr(0x064B)
TANW_D = chr(0x064C)
TANW_K = chr(0x064D)
SUP_ALEF = chr(0x0670)
TATWEEL = chr(0x0640)


def is_mark(ch: str) -> bool:
    """Return True if `ch` is an Arabic combining mark removed from surface text."""
    o = ord(ch)
    return (
        0x0610 <= o <= 0x061A
        or 0x064B <= o <= 0x065F
        or o == 0x0670
        or 0x06D6 <= o <= 0x06DC
        or 0x06DF <= o <= 0x06E4
        or o in (0x06E7, 0x06E8)
        or 0x06EA <= o <= 0x06ED
    )


COMBOS = [
    frozenset(),
    frozenset({FATHA}),
    frozenset({DAMMA}),
    frozenset({KASRA}),
    frozenset({SUKUN}),
    frozenset({SHADDA}),
    frozenset({TANW_F}),
    frozenset({TANW_D}),
    frozenset({TANW_K}),
    frozenset({SHADDA, FATHA}),
    frozenset({SHADDA, DAMMA}),
    frozenset({SHADDA, KASRA}),
    frozenset({SHADDA, TANW_F}),
    frozenset({SHADDA, TANW_D}),
    frozenset({SHADDA, TANW_K}),
    frozenset({SUP_ALEF}),
    frozenset({SHADDA, SUP_ALEF}),
]

COMBO2ID = {c: i for i, c in enumerate(COMBOS)}

ID2MARKS = [
    "",
    FATHA,
    DAMMA,
    KASRA,
    SUKUN,
    SHADDA,
    TANW_F,
    TANW_D,
    TANW_K,
    SHADDA + FATHA,
    SHADDA + DAMMA,
    SHADDA + KASRA,
    SHADDA + TANW_F,
    SHADDA + TANW_D,
    SHADDA + TANW_K,
    SUP_ALEF,
    SHADDA + SUP_ALEF,
]

N_CLS = len(COMBOS)       # 17 predicted classes, ids 0..16
OTHER = N_CLS             # factorize internal class 17, label -100
OTHER_IN = N_CLS + 1      # 18: unknown mark combination in diac_in
UNK_IN = N_CLS + 2        # 19: neutral/missing diacritic (plain, drop_p, bidirectional, non-Arabic)
N_IN = N_CLS + 3          # 20: 0=pad, 1..17=cls+1, 18=OTHER_IN, 19=UNK_IN
MAX_SLOTS = 16

CHARS = [chr(c) for c in range(0x0621, 0x064B)] + [chr(0x0671)]
CHAR2ID = {c: i + 2 for i, c in enumerate(CHARS)}  # 0 = pad/empty-owned, 1 = non-Arabic/unknown
N_CHARS = len(CHARS) + 2  # 45

