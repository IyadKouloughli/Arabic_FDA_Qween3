"""Linguistically constrained exposure-bias corruption table for Arabic diacritics."""

from typing import Optional

import torch

from .constants import CHAR2ID, N_CHARS, N_CLS, N_IN


def _build_corrupt_table() -> torch.Tensor:
    """Build [N_CHARS, N_IN, 4] lookup of plausible wrong input ids per (char_id, diac_in)."""
    base_alts = {
        1: [2, 3, 4, 5],       # none -> fatha, damma, kasra, sukun
        2: [3, 4, 5, 1],       # fatha -> damma, kasra, sukun, none
        3: [2, 4, 5, 1],       # damma -> fatha, kasra, sukun, none
        4: [2, 3, 5, 1],       # kasra -> fatha, damma, sukun, none
        5: [2, 3, 4, 1],       # sukun -> fatha, damma, kasra, none
        6: [10, 11, 12, 1],    # shadda -> sh+vowels, none
        7: [8, 9, 2, 1],       # tanwin_f -> other tanwins, fatha, none
        8: [7, 9, 3, 1],       # tanwin_d -> other tanwins, damma, none
        9: [7, 8, 4, 1],       # tanwin_k -> other tanwins, kasra, none
        10: [11, 12, 2, 6],    # sh+fatha
        11: [10, 12, 3, 6],    # sh+damma
        12: [10, 11, 4, 6],    # sh+kasra
        13: [14, 15, 7, 10],   # sh+tanwin_f
        14: [13, 15, 8, 11],   # sh+tanwin_d
        15: [13, 14, 9, 12],   # sh+tanwin_k
        16: [2, 1, 2, 1],      # sup_alef
        17: [10, 16, 6, 2],    # sh+sup_alef
    }
    table = torch.arange(N_IN).view(1, -1, 1).repeat(N_CHARS, 1, 4)
    no_corrupt = {chr(0x0627), chr(0x0622), chr(0x0649), chr(0x0671)}  # ا آ ى ٱ
    # و (0x0648) and ي (0x064A) stay corruptible as consonants/glides taking short vowels/sukun/shadda
    std_consonants = (
        {chr(c) for c in range(0x0628, 0x063B) if c != 0x0629}
        | {chr(c) for c in range(0x0641, 0x064B) if c != 0x0649}
        | {chr(0x0621), chr(0x0624), chr(0x0626)}
    )
    for ch, cid in CHAR2ID.items():
        if ch in no_corrupt:
            continue
        if ch == chr(0x0623):  # أ: fatha(2), damma(3), sukun(5), none(1)
            allowed = [1, 2, 3, 5]
            for d in range(1, N_CLS + 1):
                alts = [a for a in allowed if a != d][:4]
                while len(alts) < 4:
                    alts.append(alts[0])
                table[cid, d] = torch.tensor(alts)
        elif ch == chr(0x0625):  # إ: kasra(4), none(1)
            for d in range(1, N_CLS + 1):
                alt = 1 if d == 4 else 4
                table[cid, d] = torch.tensor([alt, alt, alt, alt])
        elif ch == chr(0x0629):  # ة: vowels + tanwins
            tm_alts = {
                1: [2, 3, 4, 7],
                2: [3, 4, 7, 1],
                3: [2, 4, 8, 1],
                4: [2, 3, 9, 1],
                7: [8, 9, 2, 1],
                8: [7, 9, 3, 1],
                9: [7, 8, 4, 1],
            }
            for d, alts in tm_alts.items():
                table[cid, d] = torch.tensor(alts)
        elif ch in std_consonants:
            for d, alts in base_alts.items():
                table[cid, d] = torch.tensor(alts)
    return table


CORRUPT_TABLE = _build_corrupt_table()


def corrupt_inputs(
    diac_in: torch.Tensor,
    char_ids: torch.Tensor,
    diac_labels: Optional[torch.Tensor],
    p: float = 0.1,
    table: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Replace labeled Arabic letter slots on selected tokens with plausible wrong marks."""
    if diac_labels is None or p <= 0:
        return diac_in
    eligible = (diac_labels != -100) & (char_ids >= 2) & (diac_in >= 1) & (diac_in <= N_CLS)
    tok_has_label = eligible.any(dim=-1, keepdim=True)
    tok_mask = (torch.rand(diac_in.shape[:2], device=diac_in.device).unsqueeze(-1) < p) & tok_has_label
    if table is None or table.device != diac_in.device:
        table = CORRUPT_TABLE.to(diac_in.device)
    choice = torch.randint(0, 4, diac_in.shape, device=diac_in.device)
    plausible = table[char_ids, diac_in, choice]
    return torch.where(eligible & tok_mask, plausible, diac_in)

