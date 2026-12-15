"""Split a continuous donor into skin and textile along real garment edges."""
from __future__ import annotations

import struct
import numpy as np

import couture_materials as cm
import hosiery

# Pattern ordinates in mm above the 1 m line. Read each row from -X to +X
# (the right shoulder is -X): front neckline, back neckline, front and back
# hem. Front neck stations are 22 mm apart, the other three rows 33 mm;
# outer stations at ±132 mm shape the two returns to the arm openings.
# Last row: extra side-seam rise in mm at right/left arm and right/left hem.
_DRAFTS = {
    '010': (  # pearl scallops / round back
        (185, 221, 257, 229, 261, 229, 213, 229, 261, 229, 257, 221, 185),
        (187, 220, 187, 167, 162, 167, 187, 220, 187),
        (101, 111,  94, 109,  86, 109,  94, 111, 101),
        ( 97,  91,  79,  73,  71,  73,  79,  91,  97),
        (-14, -14,   4,   4)),
    '021': (  # lancet arch, long front point
        (202, 247, 284, 273, 245, 206, 161, 206, 245, 273, 284, 247, 202),
        (192, 226, 193, 201, 242, 201, 193, 226, 192),
        ( 96,  96,  90,  72,  35,  72,  90,  96,  96),
        ( 88,  85,  74,  68,  56,  68,  74,  85,  88),
        (-17, -17,   9,   9)),
    '021x': (  # broken wing rising over one shoulder
        (187, 216, 233, 229, 214, 208, 223, 248, 244, 279, 311, 260, 211),
        (175, 188, 157, 144, 142, 151, 176, 242, 207),
        ( 88,  86,  96, 110, 103,  92,  87,  91, 101),
        ( 83,  79,  70,  67,  66,  71,  85, 102, 107),
        ( 18,  -7,  -9,   3)),
    '022': (  # blade from the right shoulder
        (212, 264, 313, 287, 264, 241, 218, 195, 204, 216, 228, 216, 177),
        (206, 256, 226, 200, 177, 164, 161, 178, 182),
        (102,  99,  89,  75,  60,  48,  71,  90,  96),
        (106, 101,  93,  88,  83,  79,  74,  80,  91),
        (  5, -13, -18,   4)),
    '022e': (  # three crown points above a shallow basque
        (198, 237, 275, 248, 226, 247, 291, 247, 226, 248, 275, 237, 198),
        (201, 244, 196, 203, 245, 203, 196, 244, 201),
        (109, 107,  96,  84,  79,  84,  96, 107, 109),
        (102,  96,  89,  86,  86,  86,  89,  96, 102),
        ( -3,  -3,   7,   7)),
    '022x': (  # deep folded V and swan wings
        (180, 224, 263, 276, 237, 195, 148, 195, 237, 276, 263, 224, 180),
        (189, 222, 257, 217, 183, 217, 257, 222, 189),
        ( 96,  73,  57,  52,  61,  52,  57,  73,  96),
        ( 91,  84,  63,  51,  44,  51,  63,  84,  91),
        ( 20,  20, -12, -12)),
    '022y': (  # flat band, diagonal waist, swallow tails
        (196, 238, 247, 247, 245, 245, 245, 245, 245, 247, 247, 238, 196),
        (188, 209, 193, 181, 181, 181, 193, 209, 188),
        ( 64,  66,  74,  82,  91, 100, 109, 117, 110),
        ( 63,  72,  56,  38,  84,  52,  70,  96, 109),
        (-16,  -7,  -4,   7)),
    '023': (  # flamenco wrap pulled to one side
        (205, 244, 296, 291, 268, 245, 225, 211, 198, 194, 209, 217, 181),
        (200, 239, 224, 210, 197, 182, 166, 176, 180),
        ( 93,  84,  72,  65,  69,  79,  99, 115,  83),
        ( 92,  83,  77,  75,  80,  86,  95, 108,  83),
        (-16,  -5,   1,  23)),
    '023q': (  # crossed silk, high cut
        (181, 226, 263, 247, 228, 209, 228, 244, 257, 270, 271, 238, 201),
        (179, 200, 182, 168, 173, 190, 207, 214, 204),
        ( 99, 114, 120, 109, 105, 114, 115, 110, 100),
        (101,  97,  95, 101, 106, 101,  95,  95,  99),
        ( 10,  12,   5,  -7)),
    '023y': (  # twin dance peaks and an arched lower edge
        (191, 221, 250, 291, 272, 240, 225, 240, 272, 291, 250, 221, 191),
        (189, 226, 242, 230, 198, 230, 242, 226, 189),
        (102,  83,  65,  53,  49,  53,  65,  83, 102),
        ( 97,  87,  77,  74,  80,  74,  77,  87,  97),
        ( -8,  -8, -15, -15)),
    '024': (  # porcelain crossover / teardrop
        (176, 212, 229, 233, 233, 228, 236, 255, 273, 291, 293, 250, 208),
        (178, 204, 229, 202, 137, 202, 229, 237, 210),
        ( 74,  78,  87,  98,  89,  76,  61,  68,  86),
        ( 77,  85,  84,  71,  56,  71,  84,  87,  86),
        ( 19, -14,   3,  -7)),
    '024y': (  # asymmetrical lapel over a pointed waist
        (210, 258, 298, 254, 270, 241, 208, 194, 208, 229, 237, 219, 182),
        (202, 237, 219, 209, 208, 211, 220, 210, 185),
        (108,  91,  79,  66,  41,  56,  78,  91,  94),
        (105,  99,  93,  89,  86,  85,  85,  89,  95),
        ( 10,  -8, -13,  11)),
    '025y': (  # faceted crystal, short back
        (190, 235, 279, 243, 245, 223, 202, 223, 245, 243, 279, 235, 190),
        (195, 213, 180, 193, 222, 193, 180, 213, 195),
        ( 98,  90,  71,  88,  79,  88,  71,  90,  98),
        (102, 111, 117, 112, 112, 112, 117, 111, 102),
        (-15, -15,  13,  13)),
    '027': (  # sweeping scoop / V back
        (202, 251, 276, 242, 215, 205, 203, 205, 215, 242, 276, 251, 202),
        (203, 244, 210, 176, 142, 176, 210, 244, 203),
        (106, 104,  85,  80, 107,  80,  85, 104, 106),
        ( 97,  92,  81,  68,  60,  68,  81,  92,  97),
        (-17, -17,  -9,  -9)),
    '027y': (  # black lily double arch with a front spear
        (184, 220, 235, 265, 278, 256, 189, 256, 278, 265, 235, 220, 184),
        (181, 206, 222, 218, 205, 218, 222, 206, 181),
        ( 87,  80,  78,  70,  35,  70,  78,  80,  87),
        ( 89,  91,  86,  79,  74,  79,  86,  91,  89),
        ( 15,  15,   7,   7)),
    '031': (  # pleated band / heart back
        (199, 242, 266, 254, 249, 250, 249, 250, 249, 254, 266, 242, 199),
        (201, 218, 246, 230, 180, 230, 246, 218, 201),
        ( 87,  85,  83,  83,  83,  83,  83,  85,  87),
        ( 84,  76,  67,  66,  79,  66,  67,  76,  84),
        (-14, -14,   8,   8)),
    '031y': (  # one-shoulder tulip on a bias hem
        (172, 207, 225, 246, 235, 209, 203, 225, 266, 305, 289, 260, 210),
        (177, 181, 162, 156, 164, 188, 222, 241, 203),
        (105, 113, 105,  95,  84,  74,  63,  52,  66),
        (100,  96,  93,  88,  80,  72,  65,  63,  68),
        ( 19,   5, -10,  11)),
    '033y': (  # riding lapels and split tails
        (200, 242, 290, 254, 263, 225, 177, 225, 263, 254, 290, 242, 200),
        (198, 227, 236, 231, 227, 231, 236, 227, 198),
        ( 88,  89,  97,  99, 115,  99,  97,  89,  88),
        ( 81,  72,  51,  34,  79,  34,  51,  72,  81),
        (-13, -13, -15, -15)),
    '034': (  # slim blazer and straight back
        (206, 258, 283, 276, 261, 237, 184, 237, 261, 276, 283, 258, 206),
        (202, 224, 224, 224, 224, 224, 224, 224, 202),
        (102, 105, 105, 106, 121, 106, 105, 105, 102),
        (108, 107, 107, 107, 107, 107, 107, 107, 108),
        ( -8,  -8,   0,   0)),
    '034y': (  # turned collar, abbreviated shirttail
        (178, 210, 247, 264, 228, 248, 219, 248, 228, 264, 247, 210, 178),
        (178, 201, 198, 176, 161, 176, 198, 201, 178),
        (101, 119, 125, 121, 119, 121, 125, 119, 101),
        ( 96, 108, 119, 103,  92, 103, 119, 108,  96),
        ( 14,  14, -15, -15)),
    '036y': (  # knotted bow and five-sided back
        (194, 247, 269, 281, 272, 248, 259, 248, 272, 281, 269, 247, 194),
        (198, 225, 226, 177, 160, 177, 226, 225, 198),
        (100,  99,  98,  94,  80,  94,  98,  99, 100),
        ( 96,  95,  88,  80,  75,  80,  88,  95,  96),
        (-17, -17,   4,   4)),
    '037': (  # ballet band with a smooth round hem
        (189, 222, 250, 254, 249, 241, 238, 241, 249, 254, 250, 222, 189),
        (187, 204, 191, 180, 176, 180, 191, 204, 187),
        (103,  94,  83,  76,  74,  76,  83,  94, 103),
        ( 99,  88,  82,  77,  76,  77,  82,  88,  99),
        (-11, -11,  13,  13)),
    '037y': (  # swallow in flight, slanted back
        (212, 255, 299, 284, 246, 235, 241, 248, 247, 228, 220, 223, 175),
        (205, 244, 230, 209, 186, 165, 156, 159, 170),
        ( 72,  68,  59,  64,  79,  98, 114, 110,  94),
        ( 71,  82,  91, 100, 102,  91,  86,  88,  90),
        (  6,  18, -12,  -9)),
    '039y': (  # gothic rose tracery / pointed waist
        (185, 238, 286, 251, 278, 235, 179, 235, 278, 251, 286, 238, 185),
        (182, 205, 230, 195, 170, 195, 230, 205, 182),
        ( 95,  86,  68,  71,  41,  71,  68,  86,  95),
        ( 91,  77,  65,  78,  69,  78,  65,  77,  91),
        (-18, -18,  -9,  -9)),
    '041': (  # open butterfly wings and a raised bow centre
        (190, 243, 292, 278, 247, 254, 229, 254, 247, 278, 292, 243, 190),
        (196, 234, 250, 213, 188, 213, 250, 234, 196),
        ( 81,  72,  50,  45,  65,  45,  50,  72,  81),
        ( 79,  68,  64,  76,  83,  76,  64,  68,  79),
        ( 10,  10, -15, -15)),
    '044y': (  # broad diagonal and cropped polygon
        (185, 210, 221, 224, 231, 239, 248, 257, 266, 275, 284, 256, 204),
        (179, 198, 194, 185, 188, 196, 214, 235, 202),
        (102, 105, 124, 124, 107, 107, 107,  96, 102),
        (100, 108, 117, 117, 108, 108, 108, 105, 100),
        ( 11,  -9,  -8,   9)),
    '048y': (  # curved ivy leaves, pointed rear
        (183, 225, 264, 260, 238, 247, 252, 236, 226, 260, 279, 237, 198),
        (187, 217, 235, 215, 165, 205, 221, 227, 198),
        (107,  85,  77,  82,  98,  85,  73,  86,  99),
        (106,  97,  84,  72,  38,  72,  84,  95, 101),
        (-10,  15,   4,  -6)),
    '049': (  # narrow plunging V / pointed back
        (191, 244, 280, 279, 267, 222, 149, 222, 267, 279, 280, 244, 191),
        (193, 235, 219, 190, 134, 190, 219, 235, 193),
        ( 96,  83,  73,  61,  56,  61,  73,  83,  96),
        ( 96,  89,  74,  61,  44,  61,  74,  89,  96),
        (-17, -17,  10,  10)),
    '049y': (  # tango fold and offset waist
        (215, 259, 307, 266, 265, 238, 213, 186, 201, 222, 229, 217, 177),
        (202, 234, 225, 216, 209, 193, 171, 184, 183),
        ( 83,  86,  98, 115, 102,  79,  62,  67,  91),
        ( 84,  83,  77,  72,  77,  90, 104, 106,  93),
        (  4,  23, -10,  -6)),
    '050': (  # off-centre wave over a fishtail
        (184, 212, 231, 243, 234, 210, 195, 217, 264, 299, 303, 258, 209),
        (182, 214, 218, 202, 191, 195, 211, 235, 207),
        ( 86,  68,  77,  94,  99,  94,  77,  68,  86),
        ( 87,  78,  52,  40,  63,  40,  52,  78,  87),
        ( 15,  -7, -11,   9)),
    '050y': (  # squared sailor fold / level cropped band
        (196, 249, 279, 266, 218, 215, 215, 215, 218, 266, 279, 249, 196),
        (189, 214, 200, 164, 154, 164, 200, 214, 189),
        (110, 118, 118, 118, 118, 118, 118, 118, 110),
        (104, 101, 100,  98,  85,  98, 100, 101, 104),
        (-17, -17,  -5,  -5)),
    '052': (  # snow-soft scoop and deep round back
        (185, 235, 260, 256, 250, 246, 245, 246, 250, 256, 260, 235, 185),
        (178, 207, 160, 138, 132, 138, 160, 207, 178),
        ( 94,  92,  84,  89,  92,  89,  84,  92,  94),
        ( 93,  82,  72,  62,  57,  62,  72,  82,  93),
        ( 16,  16,  -9,  -9)),
    '052y': (  # paired ice folds / diamond
        (200, 244, 283, 246, 264, 224, 197, 224, 264, 246, 283, 244, 200),
        (199, 217, 238, 207, 221, 207, 238, 217, 199),
        ( 85,  93, 105,  78,  49,  78, 105,  93,  85),
        ( 86,  95,  86,  72,  52,  72,  86,  95,  86),
        (-15, -15,   8,   8)),
    '054': (  # draped cowl, low back
        (196, 248, 288, 266, 231, 205, 198, 205, 231, 266, 288, 248, 196),
        (182, 179, 150, 144, 143, 144, 150, 179, 182),
        ( 89,  87,  74,  62,  59,  62,  74,  87,  89),
        ( 91,  86,  79,  73,  70,  73,  79,  86,  91),
        (-18, -18, -11, -11)),
    '054y': (  # pleated fan on one shoulder, bias back
        (182, 216, 249, 239, 217, 208, 217, 254, 244, 287, 302, 259, 211),
        (183, 174, 181, 194, 210, 227, 241, 246, 209),
        (103, 110, 115, 112, 104,  91,  84,  89, 102),
        (101,  91,  87,  92, 105, 112, 113, 102, 101),
        ( 18,   4,   6,  -6)),
    '090': (  # pointed petals / sash
        (210, 251, 269, 246, 285, 225, 201, 225, 285, 246, 269, 251, 210),
        (201, 230, 204, 189, 216, 189, 204, 230, 201),
        ( 76,  76,  78,  77,  65,  77,  78,  76,  76),
        ( 82,  83,  86,  85,  84,  85,  86,  83,  82),
        ( -6,  -6,  -5,  -5)),
    '090y': (  # long lunar diagonal with one side notch
        (206, 253, 306, 288, 267, 244, 222, 201, 189, 190, 203, 208, 171),
        (197, 225, 212, 183, 157, 146, 150, 169, 172),
        ( 79,  64,  52,  44,  46,  56,  74, 106,  72),
        ( 78,  68,  63,  66,  69,  74,  80,  98,  74),
        (-21,  20,  -4,  29)),
    '091': (  # sweetheart / front point
        (189, 235, 267, 278, 270, 246, 207, 246, 270, 278, 267, 235, 189),
        (190, 222, 210, 193, 188, 193, 210, 222, 190),
        ( 94,  88,  77,  64,  40,  64,  77,  88,  94),
        ( 96,  96,  89,  85,  86,  85,  89,  96,  96),
        (-17, -17,   8,   8)),
    '091y': (  # wide shallow arc and back tails
        (201, 239, 251, 244, 239, 237, 236, 237, 239, 244, 251, 239, 201),
        (202, 227, 238, 216, 197, 216, 238, 227, 202),
        (103, 111, 111, 106, 101, 106, 111, 111, 103),
        (101,  92,  71,  46,  97,  46,  71,  92, 101),
        ( 10,  10, -14, -14)),
    '092': (  # sailor V / spiral sash
        (200, 250, 283, 272, 235, 199, 164, 199, 235, 272, 283, 250, 200),
        (198, 223, 228, 227, 213, 227, 228, 223, 198),
        ( 64,  60,  64,  77,  90, 103, 113, 115, 106),
        ( 62,  70,  85, 102, 114, 116, 112, 110, 106),
        (-15, -15,  -7,   6)),
    '092y': (  # diagonal shoulder / square low back
        (210, 256, 302, 299, 279, 257, 240, 222, 207, 202, 211, 214, 183),
        (204, 228, 166, 148, 148, 148, 153, 181, 181),
        ( 94,  91,  81,  77,  71,  65,  67,  77,  85),
        ( 95,  87,  75,  68,  68,  68,  69,  74,  87),
        (  9,  19,   8, -15)),
    '093': (  # pomegranate arcs / curved waist
        (185, 220, 254, 269, 252, 223, 214, 223, 252, 269, 254, 220, 185),
        (189, 215, 202, 176, 164, 176, 202, 215, 189),
        ( 79,  71,  66,  78,  94,  78,  66,  71,  79),
        ( 80,  91,  94,  82,  72,  82,  94,  91,  80),
        ( -9,  -9,   8,   8)),
    '093y': (  # diagonal side knot and deep drape
        (177, 213, 221, 203, 198, 219, 245, 269, 286, 293, 270, 246, 200),
        (180, 190, 167, 141, 126, 143, 183, 206, 195),
        ( 87, 110,  92,  70,  59,  55,  63,  81,  94),
        ( 85, 101,  79,  53,  44,  54,  71,  84,  92),
        ( 20,  13,  18,  -9)),
    '097': (  # feather crest to the right and a hem notch
        (212, 267, 317, 298, 260, 264, 239, 216, 207, 220, 224, 206, 169),
        (201, 242, 239, 211, 189, 179, 169, 166, 173),
        ( 82,  72,  53,  49,  58,  69, 101,  68,  76),
        ( 80,  76,  62,  56,  55,  58,  72,  81,  78),
        ( -3,  17, -12,  23)),
    '097y': (  # two blades / drawn bow
        (184, 226, 246, 292, 259, 216, 185, 216, 259, 292, 246, 226, 184),
        (186, 204, 220, 230, 236, 230, 220, 204, 186),
        ( 98,  91,  87,  85, 112,  85,  87,  91,  98),
        ( 97,  98, 102,  96,  93,  96, 102,  98,  97),
        (-19, -19,   5,   5)),
    '098': (  # tea wrap, inverted arc
        (178, 205, 215, 206, 198, 209, 224, 247, 268, 280, 269, 231, 188),
        (179, 195, 206, 211, 210, 201, 194, 198, 191),
        ( 86,  72,  89, 104, 111, 104,  89,  72,  86),
        ( 87,  77,  70,  73,  79,  87,  95,  94,  87),
        ( 12, -14,  -5,   8)),
    '099': (  # shallow square / arrow tail
        (197, 241, 273, 241, 220, 220, 220, 220, 220, 220, 273, 241, 197),
        (190, 224, 218, 209, 201, 209, 218, 224, 190),
        ( 95, 104,  92,  62,  43,  62,  92, 104,  95),
        ( 97, 102,  78,  52,  90,  52,  78, 102,  97),
        (-17, -17,   9,   9)),
    '099y': (  # folded-paper shoulder / straight back
        (213, 253, 305, 269, 251, 263, 219, 223, 215, 196, 207, 216, 173),
        (203, 217, 216, 216, 216, 216, 216, 209, 179),
        (101,  83,  69,  91, 100, 106, 114, 108,  89),
        ( 99,  98, 103, 105, 105, 105, 103,  95,  92),
        (  0,  18, -10,  -8)),
    '100': (  # winding bias and long narrow waist
        (171, 208, 221, 216, 207, 208, 226, 263, 288, 285, 281, 243, 201),
        (175, 177, 159, 167, 198, 222, 220, 227, 196),
        (101,  98,  88,  59,  36,  48,  78,  96, 102),
        (101,  97,  83,  56,  53,  68,  89,  99, 102),
        (-14,   5,  -7,   7)),
    '107': (  # orchid overlap and short band
        (190, 233, 255, 262, 264, 256, 226, 203, 223, 257, 267, 239, 194),
        (195, 218, 215, 222, 230, 222, 215, 218, 195),
        (101, 106, 109, 107, 106, 118, 113, 108, 103),
        (103, 109, 111, 107, 101, 107, 111, 109, 103),
        ( -6,  -6,  -9,  -9)),
    '107q': (  # phoenix wings and a low sweeping back
        (187, 237, 290, 288, 251, 225, 232, 225, 251, 288, 290, 237, 187),
        (181, 198, 179, 163, 147, 138, 145, 166, 173),
        ( 88,  79,  55,  70,  80,  70,  55,  79,  88),
        ( 84,  71,  54,  48,  58,  68,  73,  78,  80),
        ( 14,  14,  10,  10)),
    '113': (  # crossing arcs and two waist points
        (180, 223, 265, 268, 247, 218, 193, 228, 257, 278, 274, 235, 195),
        (180, 202, 204, 191, 186, 204, 228, 220, 190),
        ( 86,  78,  61,  40,  72,  40,  61,  78,  86),
        ( 89,  91,  88,  79,  69,  79,  88,  91,  89),
        (-13,  10,   4,  11)),
    '114': (  # arrowhead / blade back
        (185, 236, 255, 225, 260, 223, 172, 223, 260, 225, 255, 236, 185),
        (206, 238, 255, 224, 186, 144, 177, 207, 187),
        ( 95,  91,  86,  81,  61,  81,  86,  91,  95),
        (101,  89,  80,  72,  63,  44,  70,  87,  97),
        (-15,  -6,   8, -12)),
    '114y': (  # square notch over an oblique waist
        (196, 243, 269, 259, 256, 205, 202, 205, 256, 259, 269, 243, 196),
        (189, 205, 178, 161, 155, 161, 178, 205, 189),
        (105, 115, 105,  95,  85,  75,  66,  56,  67),
        (104, 102,  95,  78,  68,  58,  52,  57,  71),
        ( 16,  16, -11,  -2)),
    '145': (  # kite cowl / deep V back
        (204, 258, 295, 276, 247, 211, 187, 178, 184, 211, 266, 236, 189),
        (206, 246, 222, 179, 131, 179, 222, 246, 206),
        ( 94,  81,  64,  54,  59,  64,  71,  80,  89),
        ( 89,  75,  52,  49,  39,  49,  52,  75,  89),
        (-14, -12,  -8,  -8)),
    '163': (  # scarlet fold / cropped point
        (187, 239, 262, 226, 252, 224, 203, 224, 252, 226, 262, 239, 187),
        (190, 212, 206, 184, 174, 184, 206, 212, 190),
        (108, 117, 120, 112,  87, 112, 120, 117, 108),
        (102, 102, 101, 106, 110, 106, 101, 102, 102),
        ( 15,  15,   7,   7)),
}


def _spline(row):
    """Monotone Hermite spans, with level tangents at folds and outer ends."""
    y = 1. + .001*np.asarray(row, dtype=float)
    d = np.diff(y)
    slope = np.zeros_like(y)
    a,b = d[:-1],d[1:]
    np.divide(2*a*b, a+b, out=slope[1:-1], where=a*b>0)
    left,right = slope[:-1],slope[1:]
    return np.column_stack((y[:-1],left,3*d-2*left-right,left+right-2*d))


# The cutter evaluates the same spans during refinement and root finding.
_CUTS = {code: (*map(_spline, rows[:4]), rows[4]) for code,rows in _DRAFTS.items()}


def _line(x, spans):
    count = len(spans)
    u = np.clip(x * (count/.264) + count/2, 0, count)
    index = np.minimum(u.astype(np.intp), count-1)
    t = u - index.astype(u.dtype)
    a,b,c,d = spans.astype(u.dtype,copy=False)[index].T
    return a + t*(b + t*(c + t*d))


def edges(code, xyz):
    neck,back,hem,tail,(arm_r,arm_l,hem_r,hem_l) = _CUTS[code]
    x, _, z = xyz.T
    u = abs(x)
    # Blend across the depth of each side panel, in physical X, so that
    # different front and rear cuts meet without a step or a centre seam.
    front = cm._step(z+.002, .102)
    rear = _line(x,back)
    top = rear + (_line(x,neck)-rear)*front
    lower = _line(x,tail)
    bottom = lower + (_line(x,hem)-lower)*front
    # The allowance vanishes towards both faces and inside the side darts.
    side = .004*front*(1-front)*cm._step(u-.094, .064)
    top += side*np.where(x<0,arm_r,arm_l)
    bottom += side*np.where(x<0,hem_r,hem_l)
    curve = np.clip(u/.128,0,1)**1.4
    waist = .988 + .012*curve if hosiery.LOOK[code].top is None else .928 + .022*curve
    return top,bottom,waist


def _interpolate(mesh, a, b, h):
    """Add edge samples, interpolating influences in joint space."""
    p,n,uv,_,ib,w,t,hand = mesh
    def interp(values, unit=False):
        extra = values[a] + (values[b]-values[a])*h
        if unit:
            extra /= np.linalg.norm(extra,axis=1,keepdims=True)
        return np.vstack((values,extra))
    weights = np.zeros((len(a),256),'f')
    rows = np.arange(len(a))[:,None]
    np.add.at(weights,(rows,ib[a]),w[a]*(1-h))
    np.add.at(weights,(rows,ib[b]),w[b]*h)
    ids = np.argsort(-weights,axis=1,kind='stable')[:,:4]
    extra = np.take_along_axis(weights,ids,axis=1)
    extra /= extra.sum(1,keepdims=True)
    return (interp(p),interp(n,True),interp(uv),None,np.vstack((ib,ids.astype('u1'))),
            np.vstack((w,extra)),interp(t,True),np.concatenate((hand,hand[a])))


def _refine(code, level):
    """Bisect donor edges whose chord visibly flattens the pattern.

    Decide per edge, including across UV charts. Split its incident faces
    together so a refined dart never terminates in a T-junction.
    """
    p,faces = level[0],level[3]
    a = faces.ravel()
    b = faces[:,[1,2,0]].ravel()
    mid = (p[a]+p[b])*.5
    near = np.flatnonzero((abs(mid[:,0])<.14)&(mid[:,1]>1.)&(mid[:,1]<1.35))
    q = mid[near]
    divide = np.zeros(len(q),bool)
    for edge,height in zip(edges(code,p)[:2],edges(code,q)[:2]):
        chord = (edge[a[near]]+edge[b[near]])*.5
        divide |= (abs(height-q[:,1])<.035)&(abs(height-chord)>.0007)
    select = near[divide]
    # A single very long donor edge can span an entire curved leg opening.
    # Resolve the facing before lifting it; leave the untouched legs alone.
    detail = (mid[:,1]>.79)&(mid[:,1]<.957)&(abs(mid[:,0])<.135)
    if code=='041':
        # Refine the bow interior only. Leave the boundary and the narrow
        # central dart to the curvature-based splits above.
        detail |= (mid[:,1]>1.105)&(mid[:,1]<1.202)&(abs(mid[:,0])<.052)&(mid[:,2]>.069)
    selected = np.flatnonzero(detail)
    length = np.linalg.norm(p[a[selected]]-p[b[selected]],axis=1)
    select = np.union1d(select,selected[length>.009])
    if not len(select):
        return level,faces
    links = np.sort(np.column_stack((a[select],b[select])))
    links,index = np.unique(links,axis=0,return_inverse=True)
    mids = np.full(faces.shape,-1)
    mids.flat[select] = len(p)+index
    count = (mids>=0).sum(1)
    out = [faces[count==0]]
    for k in (1,2,3):
        take = count==k
        # Rotate so AB is divided for one split, and BC, CA for two.
        m = mids[take]
        start = m.argmin(1) if k==2 else m.argmax(1)
        order = (start[:,None]+[0,1,2])%3
        a,b,c = np.take_along_axis(faces[take],order,axis=1).T
        x,y,z = np.take_along_axis(m,order,axis=1).T
        if k==1:
            pieces = ((a,x,c),(x,b,c))
        elif k==2:
            pieces = ((a,b,y),(a,y,z),(z,y,c))
        else:
            pieces = ((a,x,z),(x,b,y),(z,y,c),(x,y,z))
        out.extend(np.column_stack(piece) for piece in pieces)
    return _interpolate(level,*links.T,.5),np.vstack(out)


def _split(mesh, faces, d, field=None):
    """Clip both halves in one pass, sharing each intersection."""
    p = mesh[0]
    # Snap near an existing corner rather than producing subpixel slivers.
    d[abs(d)<.00055] = 0
    sdf = d[faces]
    outer = sdf.min(1)>=0
    inner = (sdf.max(1)<=0) & ~outer
    crossing = faces[~(inner|outer)]
    if not len(crossing):
        return mesh,faces[outer],faces[inner]
    links = {}
    segments = []
    parts = ([],[])
    for face in crossing:
        polys = ([],[])
        cut = []
        for prev,cur in zip((face[2],face[0],face[1]),face):
            if d[prev]*d[cur] < 0:
                edge = (prev,cur) if d[prev]>0 else (cur,prev)
                idx = links.setdefault(edge,len(p)+len(links))
                cut.append(idx)
                polys[0].append(idx)
                polys[1].append(idx)
            if d[cur]>=0:
                polys[0].append(cur)
            if d[cur]<=0:
                polys[1].append(cur)
        if len(cut)==2:
            segments.append(cut)
        for out,poly in zip(parts,polys):
            for k in range(2,len(poly)):
                out.append((poly[0],poly[k-1],poly[k]))
    a,b = np.asarray(list(links)).T
    if field is None:
        h = (d[a]/(d[a]-d[b]))[:,None]
    else:
        # Solve on the donor segment, rather than vertically projecting a
        # linear approximation (which can turn adjacent slivers inside out).
        lo,hi = np.zeros_like(a,dtype=p.dtype),np.ones_like(a,dtype=p.dtype)
        origin,delta = p[a],p[b]-p[a]
        for _ in range(14):
            mid = (lo+hi)*.5
            inside = field(origin+delta*mid[:,None])>0
            lo = np.where(inside,mid,lo)
            hi = np.where(inside,hi,mid)
        h = ((lo+hi)*.5)[:,None]
    mesh = _interpolate(mesh,a,b,h)
    # Successive clips on a coarse triangle can intersect both sides of a
    # narrow wedge at the same 0.1 mm position. Collapse that cut segment on
    # both panels, never across independent UV charts.
    left,right = (np.asarray(part) for part in parts)
    if segments:
        pairs = np.asarray(segments)
        points = mesh[0][pairs]
        if field is not None:
            same = pairs[np.linalg.norm(points[:,0]-points[:,1],axis=1)<.00018]
        else:
            keys = np.rint(points.astype(float)*10000)
            same = pairs[(keys[:,0]==keys[:,1]).all(1)]
        if len(same):
            for src,dst in same:
                if field is not None:
                    # The short segment may end on a chart boundary. Move
                    # every copy of that corner without merging their UVs.
                    twins = np.all(mesh[0]==mesh[0][src],axis=1)
                    for values in (mesh[0],mesh[4],mesh[5]):
                        values[twins] = values[dst]
                    # A following segment may refer to the retired index.
                    same[same==src] = dst
                for panel in (left,right):
                    panel[panel==src] = dst
            def live(tri):
                a,b,c = tri.T
                return tri[(a!=b)&(b!=c)&(c!=a)]
            left,right = live(left),live(right)
    return mesh,np.vstack((faces[outer],left)),np.vstack((faces[inner],right))


def _bind(code, mesh, skin, cloth):
    """Lift the textile and turn its free edges down to the skin.

    The side wall uses the original cut UVs and weights at both heights.
    Only the cloth faces move to the raised row; there is no body underneath.
    """
    p,n,uv,_,ib,w,t,hand = mesh
    fabric = np.unique(cloth)
    # UV seams may put adjacent faces in different vertex fans. Identify
    # the actual interface by welded edges, not common vertex indices.
    _,group = np.unique(p,axis=0,return_inverse=True)
    def boundary(faces):
        a,b = faces.ravel(),faces[:,[1,2,0]].ravel()
        u,v = group[a],group[b]
        return a,b,np.minimum(u,v)*len(p)+np.maximum(u,v)
    a,b,key = boundary(cloth)
    shared = np.isin(key,boundary(skin)[2])
    a,b = a[shared],b[shared]
    rim = np.unique(np.r_[a,b])
    raised = np.arange(len(p))
    raised[rim] = len(p)+np.arange(len(rim))
    outer = raised[fabric]
    # A smooth radial field is identical on both sides of a UV split,
    # even at the centre dart where donor normals point in opposite directions.
    panel = p[fabric]
    x,y,z = panel.T
    # At the centre dart a short neckline edge can run straight outwards.
    # Roll the facing up there, keeping its wall transverse to the cut.
    roll = .055*cm._bell(x,.016)*cm._step(z-.062,.04)*cm._bell(y-1.225,.046)
    lift = np.column_stack((x,roll,1.5*(z-.01)))
    lift /= np.linalg.norm(lift,axis=1,keepdims=True)
    top,bottom,waist = edges(code,panel)
    inset = np.minimum(abs(y-waist),np.minimum(abs(y-bottom),abs(y-top)))
    thickness = .0016*cm._step(y-.88,.080) + .0018*cm._step(.006-inset,.012)
    if code=='041':
        # Sculpt the knot and both rolled lobes in the same local frame as
        # the embroidered ribbon. The mirrored chart seam shares this crest.
        scale = np.clip((top-bottom)/.125,.8,2.4)
        u = .125*np.arctan2(abs(x)*(11/14),z)/scale
        v = (y-bottom-.60*(top-bottom))/scale
        knot = cm._bell(u,.005)*cm._bell(v,.007)
        fold = cm._bell(u-.014,.008)*cm._bell(v-.002,.009)
        thickness += .0055*knot+.0042*fold
    thickness[np.isin(fabric,rim)] = .0034
    xyz = np.vstack((p,p[rim]))
    xyz[outer] += lift*thickness[:,None]
    # Blend the outward face of the turned edge into the bound crest.
    side = np.cross(p[b]-p[a],xyz[raised[a]]-p[a])
    normal = np.vstack((n,n[rim]))
    wall = np.zeros_like(n)
    np.add.at(wall,group[a],side)
    np.add.at(wall,group[b],side)
    wall = wall[group[rim]]
    wall /= np.maximum(np.linalg.norm(wall,axis=1,keepdims=True),1e-12)
    normal[raised[rim]] += .70*wall
    normal[raised[rim]] /= np.linalg.norm(normal[raised[rim]],axis=1,keepdims=True)
    def extend(values):
        return np.concatenate((values,values[rim]))
    mesh = xyz,normal,extend(uv),None,extend(ib),extend(w),extend(t),extend(hand)
    return mesh,skin,np.vstack((raised[cloth],np.column_stack((a,b,raised[b])),
                                np.column_stack((a,raised[b],raised[a]))))


def cut(code, level):
    # Arms fall beside the torso in bind pose. Exclude them by a continuous
    # lateral boundary, not by material name, triangle centre or VB capacity.
    def neckline(p):
        x,y,_ = p.T
        side = .128 + .32*np.maximum(1.23-y,0.) - abs(x)
        side[y<.98] = np.maximum(side[y<.98],.18-abs(x[y<.98]))
        return np.minimum(edges(code,p)[0]-y,side)
    def hem(p):
        return p[:,1]-edges(code,p)[1]
    def waistband(p):
        return p[:,1]-edges(code,p)[2]
    mesh,faces = _refine(code,level)
    mesh,cloth,skin = _split(mesh,faces,neckline(mesh[0]),neckline)
    mesh,bodice,lower = _split(mesh,cloth,hem(mesh[0]),hem)
    mesh,waist,lower = _split(mesh,lower,waistband(mesh[0]),waistband)
    return _bind(code,mesh,np.vstack((skin,waist)),np.vstack((bodice,lower)))


def single_shoulder(level):
    """CD_022 has no right arm. Close the shoulder on the shared skin mesh."""
    p = level[0]
    plane = p[:,0]+.153+np.clip(1.16-p[:,1],0,.050)
    mesh,faces,_ = _split(level,level[3],plane)
    p,n,uv,_,ib,w,t,hand = mesh
    # The plane crosses a single convex arm section. Reverse each cut edge
    # in the cap, keeping both copies of every UV seam on the original rim.
    rim = np.r_[plane==0, np.ones(len(p)-len(plane),bool)]
    border = faces[rim[faces].sum(1)==2]
    j = (~rim[border]).argmax(1)
    a,b = border[np.arange(len(j))[:,None],(j[:,None]+[1,2])%3].T
    return cap_section(mesh,faces,a,b,[-1.,0.,0.],.019)


def cap_section(mesh, faces, a, b, normal, rise):
    p,n,uv,_,ib,w,t,hand = mesh
    center = p[a].mean(0) + np.asarray(normal,dtype=p.dtype)*rise
    tangent = t[a].mean(0)
    tangent -= np.dot(tangent,normal)*np.asarray(normal)
    tangent /= np.linalg.norm(tangent)
    weights = np.bincount(ib[a].ravel(),w[a].ravel())
    ids = np.argsort(-weights)[:4]
    cap = np.column_stack((b,a,np.full_like(a,len(p))))
    return (np.vstack((p,center)),np.vstack((n,normal)),np.vstack((uv,uv[a].mean(0))),
            np.vstack((faces,cap)),np.vstack((ib,ids.astype(ib.dtype))),
            np.vstack((w,weights[ids]/weights[ids].sum())),np.vstack((t,tangent)),
            np.append(hand,hand[a[0]]))


def _span(first, second, need):
    """Allocate in the two original GPU spans, never over a third draw."""
    lo,end = first
    start,limit = second
    if end+7 < start:
        if need[0]<=end-lo and need[1]<=limit-start:
            return lo,start
        # A smaller body slot can borrow the large dress allocation, even
        # when an unrelated vertex stream lives in the gap between them.
        lo = start
    if lo+sum(need)>limit:
        raise ValueError(f'Insufficient contiguous pool: {need} > {limit-lo}')
    return lo,lo+need[0]


def layout(buf, skin, cloth, levels):
    """Retain FVTX formats and FSHP relocations; repack only pooled payloads."""
    shapes = (skin,cloth)
    info = struct.unpack_from('<Q',buf,0xb0)[0]
    pool = struct.unpack_from('<Q',buf,info+8)[0]
    counts = [[len(np.unique(l[k])) for l in levels] for k in (1,2)]
    sizes = [[(l[k].size*2+7)&~7 for l in levels] for k in (1,2)]
    starts,indices,needs = [],[],[]
    for i,sh in enumerate(shapes):
        vb = sh['vb']
        starts.append((vb['file_off'],vb['file_off']+vb['v_cnt']*vb['stride']))
        needs.append((sum(counts[i])*vb['stride']+7)&~7)
        first,last = sh['lods'][0],sh['lods'][-1]
        indices.append((first['idx_off'],(last['idx_off']+last['idx_cnt']*2+7)&~7))
    vertex = _span(*starts,needs)
    index = _span(*indices,list(map(sum,sizes)))
    for i,sh in enumerate(shapes):
        vb = sh['vb']
        fv,ma = struct.unpack_from('<QQ',buf,sh['fshp_off']+16)
        size = struct.unpack_from('<Q',buf,fv+0x30)[0]
        vb['file_off'],vb['v_cnt'] = vertex[i],sum(counts[i])
        struct.pack_into('<I',buf,fv+0x48,vertex[i]-pool)
        struct.pack_into('<I',buf,fv+0x50,vb['v_cnt'])
        struct.pack_into('<I',buf,size,vb['v_cnt']*vb['stride'])
        v,off = 0,index[i]
        for j,ld in enumerate(sh['lods']):
            if ld['idx_fmt']!=1 or ld['sub_cnt']!=1:
                raise ValueError(f"Unexpected index layout: {sh['name']}")
            rec = ma+56*j
            sub,_,_,size = struct.unpack_from('<4Q',buf,rec)
            count = levels[j][i+1].size
            struct.pack_into('<I',buf,sub+4,count)
            struct.pack_into('<I',buf,size,count*2)
            struct.pack_into('<I',buf,rec+0x20,off-pool)
            struct.pack_into('<II',buf,rec+0x2c,count,v)
            ld.update(idx_off=off,idx_cnt=count,first_v=v,end_v=v+counts[i][j])
            v += counts[i][j]
            off += sizes[i][j]
