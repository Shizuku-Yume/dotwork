"""Split a continuous donor into skin and textile along real garment edges."""
from __future__ import annotations

import struct
import numpy as np

import couture_materials as cm
import figure
import hosiery

# Pattern ordinates in mm above the 1 m line. Read each row from -X to +X
# (the right shoulder is -X): front neckline, back neckline, front and back
# hem. Front neck stations are 22 mm apart, the other three rows 33 mm;
# outer stations at ±132 mm shape the two returns to the arm openings.
# Last row: extra side-seam rise in mm at right/left arm and right/left hem.
_DRAFTS = {
    '010': (  # pearl triple scallop vest; reverse stair facing
        (184, 222, 276, 246, 272, 225, 254, 232, 282, 243, 267, 214, 190),
        (192, 232, 232, 192, 174, 192, 218, 232, 199),
        (91, 107, 63, 113, 53, 116, 70, 108, 88),
        (88, 68, 69, 104, 104, 66, 60, 60, 85),
        (-8, -6, -3, 12)),
    '021': (  # lancet V longline; curved high bridge behind
        (199, 240, 289, 277, 234, 200, 150, 191, 226, 276, 295, 241, 211),
        (200, 230, 212, 246, 272, 246, 213, 225, 191),
        (102, 108, 114, 46, 33, 112, 121, 66, 91),
        (104, 116, 83, 66, 113, 107, 57, 61, 93),
        (-12, 11, 4, -8)),
    '021x': (  # flattened diagonal wing; offset square back opening
        (190, 215, 233, 239, 243, 250, 263, 274, 268, 286, 318, 266, 213),
        (181, 220, 174, 154, 160, 176, 235, 246, 212),
        (102, 117, 119, 123, 108, 117, 123, 136, 96),
        (81, 63, 57, 57, 67, 99, 115, 118, 100),
        (12, -7, -4, 13)),
    '022': (  # right blade cross-cut; off-left long folding tail
        (207, 259, 318, 288, 247, 214, 196, 201, 183, 206, 222, 216, 180),
        (200, 258, 242, 208, 183, 151, 149, 195, 186),
        (95, 119, 121, 104, 69, 35, 43, 88, 87),
        (87, 116, 112, 93, 53, 43, 68, 112, 91),
        (7, -18, -15, 6)),
    '022e': (  # crown peplum; ribbed open pentagonal back
        (195, 225, 277, 226, 212, 249, 313, 258, 214, 229, 281, 226, 197),
        (197, 246, 230, 157, 132, 159, 229, 248, 196),
        (109, 119, 112, 119, 136, 114, 111, 119, 106),
        (104, 107, 117, 67, 54, 66, 117, 103, 93),
        (-5, -4, 11, 1)),
    '022x': (  # swan wing deep fold; divided rear capelet cut
        (180, 219, 263, 298, 254, 194, 142, 187, 238, 299, 267, 220, 179),
        (204, 246, 286, 267, 223, 268, 286, 237, 197),
        (78, 61, 72, 62, 48, 46, 71, 78, 84),
        (89, 60, 35, 74, 95, 74, 35, 65, 85),
        (18, 20, -10, -10)),
    '022y': (  # slant-lapped coat band; irregular rear swallow tails
        (202, 242, 263, 264, 263, 253, 253, 267, 290, 294, 267, 237, 196),
        (187, 213, 192, 217, 243, 249, 254, 244, 207),
        (62, 53, 65, 90, 107, 127, 133, 125, 100),
        (79, 64, 49, 36, 110, 56, 81, 108, 106),
        (-16, -9, 7, -4)),
    '023': (  # flamenco wrap crest; gathered two-stage apron edge
        (209, 247, 277, 314, 296, 256, 232, 211, 177, 179, 190, 210, 188),
        (200, 205, 254, 240, 175, 221, 222, 187, 201),
        (87, 73, 42, 40, 65, 91, 108, 112, 86),
        (93, 63, 66, 91, 113, 102, 81, 67, 87),
        (-15, 13, -8, 12)),
    '023q': (  # reverse evening crossover; cropped four-sided rear yoke
        (185, 236, 281, 258, 206, 184, 216, 255, 294, 315, 303, 258, 204),
        (191, 236, 240, 242, 233, 202, 209, 245, 206),
        (102, 125, 132, 113, 91, 102, 132, 142, 111),
        (105, 120, 131, 128, 138, 130, 108, 112, 103),
        (6, -6, 3, 4)),
    '023y': (  # high folded platter and short stair hem; reverse asymmetric teardrop
        (194, 227, 255, 272, 295, 298, 277, 254, 247, 223, 233, 219, 190),
        (204, 267, 255, 165, 139, 141, 188, 226, 195),
        (101, 127, 147, 148, 125, 108, 108, 82, 86),
        (93, 124, 117, 62, 69, 73, 82, 89, 85),
        (13, -11, -3, 1)),
    '024': (  # kimono crossover and ladder point; oblique rear key slot
        (200, 226, 287, 313, 279, 252, 202, 177, 199, 249, 273, 241, 193),
        (184, 223, 255, 252, 234, 157, 139, 183, 196),
        (81, 72, 57, 53, 77, 93, 91, 52, 81),
        (105, 111, 110, 84, 66, 39, 70, 95, 93),
        (-17, 16, 6, -13)),
    '024y': (  # portrait folded lapels with sprung shoulder; contra-angle back
        (190, 238, 257, 245, 272, 283, 260, 228, 252, 272, 265, 228, 191),
        (194, 260, 232, 218, 200, 220, 264, 266, 204),
        (104, 93, 96, 86, 62, 52, 70, 76, 89),
        (86, 68, 53, 55, 86, 102, 115, 109, 102),
        (10, -6, -8, 16)),
    '025y': (  # faceted apron collar; boxy zigged extension
        (193, 230, 281, 266, 235, 264, 238, 201, 243, 284, 278, 239, 189),
        (189, 217, 218, 250, 213, 245, 218, 204, 191),
        (96, 62, 82, 116, 104, 68, 42, 79, 103),
        (105, 126, 103, 87, 119, 107, 91, 116, 104),
        (-7, -13, -1, 9)),
    '027': (  # sailing rounded boat panel; long squared rear curtain
        (201, 242, 274, 253, 248, 244, 243, 244, 248, 253, 274, 242, 201),
        (201, 239, 190, 143, 138, 141, 189, 239, 200),
        (97, 109, 152, 141, 128, 128, 142, 150, 95),
        (84, 71, 34, 35, 40, 35, 34, 72, 90),
        (-17, -15, 10, -3)),
    '027y': (  # black iris raised cheeks; swag split two petal falls
        (179, 217, 248, 263, 294, 237, 185, 215, 278, 296, 264, 225, 190),
        (177, 197, 250, 228, 208, 267, 260, 216, 193),
        (91, 110, 57, 45, 102, 73, 38, 71, 85),
        (86, 101, 119, 109, 55, 77, 65, 99, 81),
        (14, 18, 4, 10)),
    '031': (  # violet angular turn; off-centre heart slot over two tails
        (192, 216, 254, 270, 284, 291, 272, 224, 215, 192, 228, 227, 203),
        (192, 216, 165, 139, 188, 256, 268, 244, 201),
        (88, 62, 51, 78, 95, 76, 60, 72, 97),
        (90, 100, 66, 51, 114, 113, 78, 64, 91),
        (-13, -12, 9, -4)),
    '031y': (  # tulip turn from left shoulder; diagonal seed-pod hem
        (182, 207, 236, 265, 234, 200, 185, 207, 266, 297, 326, 277, 213),
        (177, 200, 192, 174, 158, 187, 237, 272, 211),
        (103, 111, 102, 113, 111, 87, 72, 35, 65),
        (89, 113, 115, 103, 90, 76, 51, 33, 65),
        (13, 1, -8, 13)),
    '033y': (  # tailored riding points; rear drop tails beneath high bridge
        (201, 228, 281, 316, 294, 237, 187, 230, 285, 299, 275, 233, 201),
        (195, 243, 256, 255, 250, 255, 256, 243, 195),
        (88, 71, 39, 52, 91, 122, 125, 120, 91),
        (96, 117, 104, 33, 117, 69, 54, 114, 103),
        (-12, -12, -14, -17)),
    '034': (  # collar jacket with cutaway pointed right; flat-backed long waist
        (207, 262, 307, 259, 219, 194, 152, 218, 251, 254, 276, 260, 205),
        (201, 225, 225, 225, 225, 225, 225, 225, 201),
        (99, 83, 55, 49, 62, 104, 118, 114, 101),
        (88, 103, 108, 107, 124, 121, 114, 113, 99),
        (-9, -12, 7, -2)),
    '034y': (  # wide square sailor return; abbreviated box-tail band
        (186, 221, 264, 300, 290, 285, 288, 284, 283, 299, 270, 226, 184),
        (184, 181, 146, 145, 151, 174, 221, 205, 197),
        (109, 113, 125, 133, 151, 142, 131, 122, 103),
        (101, 118, 79, 73, 78, 102, 125, 125, 99),
        (12, 16, 6, -4)),
    '036y': (  # bow under rounded high fold; rectangular rear open-back
        (194, 246, 267, 261, 274, 284, 300, 267, 255, 247, 256, 245, 199),
        (203, 251, 249, 176, 154, 154, 157, 246, 200),
        (100, 86, 73, 85, 91, 74, 72, 66, 95),
        (103, 100, 112, 93, 81, 82, 82, 92, 101),
        (-10, 4, -9, 4)),
    '037': (  # circular ballet wrap; waterfall opening at rear
        (185, 223, 251, 263, 277, 273, 271, 269, 267, 261, 244, 217, 182),
        (181, 240, 170, 156, 145, 135, 157, 169, 189),
        (96, 103, 118, 137, 148, 134, 101, 75, 88),
        (107, 107, 96, 80, 70, 49, 47, 68, 99),
        (11, 4, -16, 8)),
    '037y': (  # left-leaning swallow collar; curved diagonal tail behind
        (203, 250, 308, 286, 243, 222, 213, 195, 201, 229, 251, 229, 184),
        (202, 248, 267, 253, 191, 179, 171, 192, 175),
        (79, 62, 42, 52, 80, 107, 144, 125, 99),
        (83, 55, 60, 89, 106, 109, 87, 73, 94),
        (-9, 16, 8, -5)),
    '039y': (  # gothic double lancet folded apron; tapered spire window behind
        (190, 234, 296, 254, 297, 213, 161, 216, 294, 258, 292, 228, 183),
        (183, 226, 257, 239, 213, 209, 239, 225, 186),
        (91, 108, 66, 37, 89, 42, 113, 100, 103),
        (92, 111, 79, 52, 38, 55, 85, 105, 96),
        (-14, -15, 7, 4)),
    '041': (  # high butterfly folds with raised bow; diagonal rear overlap
        (196, 246, 301, 276, 242, 221, 226, 238, 252, 279, 292, 243, 194),
        (206, 252, 276, 239, 204, 180, 154, 155, 171),
        (79, 71, 46, 39, 75, 46, 59, 92, 94),
        (75, 53, 40, 54, 76, 96, 84, 86, 92),
        (3, 14, -8, -10)),
    '044y': (  # wide angled origami flap; broad low arch back
        (181, 211, 219, 223, 245, 258, 251, 261, 288, 303, 293, 249, 202),
        (186, 219, 207, 180, 168, 166, 196, 216, 193),
        (98, 122, 134, 131, 134, 112, 75, 67, 89),
        (100, 114, 105, 94, 99, 92, 86, 103, 92),
        (15, 5, 12, -8)),
    '048y': (  # ivy cut-outs under two scallops; leaf-shaped rear offset tail
        (193, 230, 282, 288, 236, 235, 274, 234, 231, 288, 285, 235, 192),
        (193, 230, 252, 266, 190, 149, 201, 255, 198),
        (94, 65, 82, 89, 117, 103, 80, 69, 91),
        (102, 67, 48, 45, 99, 82, 106, 116, 99),
        (-12, 9, 12, -6)),
    '049': (  # black-red longline V with offset waist; oblique rear slot
        (185, 236, 296, 309, 265, 213, 142, 208, 262, 300, 301, 244, 193),
        (205, 233, 151, 173, 221, 262, 279, 240, 203),
        (96, 110, 119, 94, 45, 34, 72, 89, 95),
        (95, 113, 66, 102, 128, 103, 51, 39, 81),
        (-10, -14, 1, 8)),
    '049y': (  # tango bow fold from one shoulder; sharply staggered basque
        (209, 263, 314, 290, 266, 267, 229, 187, 178, 194, 223, 217, 182),
        (205, 250, 257, 243, 223, 191, 173, 196, 199),
        (84, 59, 54, 79, 112, 107, 114, 106, 89),
        (86, 101, 103, 79, 52, 38, 63, 91, 100),
        (4, 17, -7, 1)),
    '050': (  # roller wave from left crest; low cascading right cleft
        (184, 211, 229, 222, 214, 218, 248, 284, 298, 324, 298, 253, 208),
        (182, 220, 251, 223, 164, 150, 152, 191, 187),
        (89, 69, 56, 63, 91, 118, 131, 114, 99),
        (93, 121, 113, 86, 61, 49, 62, 90, 81),
        (15, -12, -13, 12)),
    '050y': (  # sailor square-neck jacket with short shelf; rear stiff angular return
        (196, 250, 286, 252, 200, 201, 202, 199, 201, 255, 278, 230, 196),
        (193, 222, 221, 214, 219, 255, 251, 224, 207),
        (105, 132, 120, 133, 137, 125, 91, 62, 95),
        (104, 129, 133, 143, 139, 139, 126, 111, 108),
        (-13, -16, -8, 6)),
    '052': (  # snow capelet scallops; downward-sloping reverse slot and apron
        (188, 224, 255, 284, 278, 263, 251, 260, 284, 290, 261, 231, 190),
        (201, 220, 248, 247, 213, 181, 149, 161, 191),
        (97, 115, 128, 135, 92, 72, 65, 96, 96),
        (89, 106, 113, 128, 103, 74, 39, 54, 88),
        (11, 13, 5, -7)),
    '052y': (  # ice-cut collar, diamond corners; high double-fold back bridge
        (207, 256, 302, 294, 282, 252, 219, 252, 279, 295, 305, 256, 207),
        (202, 230, 248, 280, 258, 281, 260, 231, 201),
        (91, 86, 56, 67, 106, 67, 58, 90, 101),
        (99, 128, 118, 110, 108, 91, 107, 118, 104),
        (-12, -10, -5, 7)),
    '054': (  # long draped cowl scooped centre; diagonal low back to hip
        (188, 216, 255, 280, 268, 239, 181, 200, 234, 268, 259, 228, 191),
        (184, 216, 196, 175, 152, 147, 140, 168, 187),
        (89, 93, 77, 54, 38, 36, 61, 81, 94),
        (94, 77, 85, 83, 72, 54, 35, 59, 90),
        (-13, -6, -3, 10)),
    '054y': (  # single high fan milliner fold; two-height staggered back petals
        (194, 226, 236, 216, 202, 233, 271, 284, 260, 305, 319, 268, 207),
        (194, 205, 238, 226, 185, 192, 247, 266, 210),
        (111, 124, 141, 126, 117, 111, 82, 93, 99),
        (105, 104, 68, 62, 113, 108, 89, 95, 100),
        (13, -5, 5, 8)),
    '090': (  # petal-front with short arc; crossed-inset high backed panel
        (208, 247, 273, 273, 298, 223, 201, 223, 298, 273, 278, 250, 209),
        (197, 257, 212, 242, 255, 246, 211, 215, 189),
        (94, 108, 107, 116, 124, 119, 109, 106, 93),
        (84, 76, 119, 116, 79, 87, 130, 116, 89),
        (-11, -1, 8, -5)),
    '090y': (  # high right lunar diagonal; side waist spoon behind
        (206, 251, 326, 300, 274, 270, 263, 241, 205, 167, 186, 209, 174),
        (198, 236, 255, 237, 192, 139, 134, 160, 177),
        (69, 53, 36, 41, 67, 87, 95, 103, 77),
        (89, 72, 60, 74, 92, 65, 49, 81, 82),
        (-17, 17, -4, 16)),
    '091': (  # tall centred heart fold; bowed rear bridge and tiered hem
        (198, 231, 262, 294, 302, 266, 205, 266, 302, 294, 262, 231, 198),
        (203, 231, 252, 271, 286, 271, 252, 231, 203),
        (98, 78, 49, 37, 47, 36, 48, 72, 93),
        (98, 117, 100, 46, 101, 65, 54, 80, 97),
        (-12, -12, 11, 11)),
    '091y': (  # shallow overlapping pleat collar; split square high rear hem
        (190, 223, 232, 229, 230, 237, 247, 257, 260, 251, 239, 225, 186),
        (201, 234, 262, 253, 213, 178, 163, 215, 200),
        (105, 117, 77, 79, 129, 131, 70, 98, 104),
        (101, 116, 59, 35, 114, 46, 96, 73, 98),
        (13, 8, -13, -11)),
    '092': (  # sailor deep chevron with hanging left tie; angled shoulder back
        (199, 248, 276, 287, 246, 199, 153, 193, 228, 262, 272, 237, 194),
        (192, 236, 248, 250, 240, 230, 210, 198, 199),
        (101, 91, 106, 101, 84, 59, 34, 45, 77),
        (101, 127, 108, 98, 72, 49, 45, 59, 76),
        (-13, -10, 10, -8)),
    '092y': (  # wrapped high right shoulder; open box back, long tiered front
        (196, 253, 303, 279, 286, 248, 237, 272, 267, 225, 222, 216, 184),
        (198, 235, 171, 171, 171, 171, 173, 208, 188),
        (90, 66, 65, 89, 113, 89, 70, 62, 89),
        (96, 107, 101, 96, 39, 43, 61, 91, 91),
        (6, 18, -7, 11)),
    '093': (  # pomegranate ring lacing beneath an oblique scoop; fluted basque
        (194, 232, 263, 288, 273, 257, 245, 223, 246, 263, 249, 226, 188),
        (196, 234, 193, 191, 212, 251, 259, 249, 204),
        (93, 109, 126, 106, 103, 116, 120, 106, 96),
        (85, 69, 98, 104, 91, 106, 114, 94, 97),
        (-11, 4, 6, -9)),
    '093y': (  # single sweeping diagonal fold; long rear fan from low scoop
        (179, 211, 235, 240, 211, 225, 258, 294, 321, 312, 274, 239, 198),
        (185, 191, 218, 194, 137, 137, 143, 163, 179),
        (93, 77, 66, 52, 40, 44, 71, 114, 92),
        (89, 100, 105, 94, 68, 35, 44, 76, 92),
        (16, 9, -12, 8)),
    '097': (  # raised right quill notch with angular return; reverse slashed peplum
        (206, 261, 322, 299, 295, 246, 204, 197, 217, 208, 224, 213, 173),
        (200, 241, 262, 219, 233, 261, 239, 192, 179),
        (85, 82, 97, 103, 82, 47, 110, 109, 94),
        (97, 77, 86, 108, 122, 91, 60, 44, 81),
        (-8, 12, 12, -13)),
    '097y': (  # twin inward-facing points; oval back cut with raised facet waist
        (197, 242, 263, 280, 289, 232, 189, 231, 281, 295, 267, 234, 181),
        (185, 233, 215, 195, 148, 180, 210, 220, 186),
        (103, 85, 113, 120, 113, 102, 103, 101, 100),
        (93, 102, 120, 110, 86, 110, 125, 107, 99),
        (-17, -13, -1, 9)),
    '098': (  # tea wrap reverse stair with three embroidered slips; darted back
        (174, 209, 234, 202, 220, 255, 251, 275, 293, 289, 252, 214, 177),
        (185, 201, 265, 257, 194, 186, 215, 234, 195),
        (87, 67, 112, 57, 117, 78, 119, 102, 91),
        (90, 72, 80, 80, 99, 99, 73, 118, 103),
        (12, -15, 9, 1)),
    '099': (  # low square-front fold with unequal double points; reverse arrow tail
        (198, 239, 276, 248, 188, 186, 183, 186, 189, 245, 272, 237, 197),
        (192, 230, 242, 215, 191, 201, 225, 231, 198),
        (98, 70, 119, 54, 48, 96, 123, 82, 95),
        (98, 84, 99, 68, 35, 54, 77, 104, 91),
        (-13, -13, -11, 8)),
    '099y': (  # skewed paper collar; high straight rear covering and left lower fan
        (213, 261, 315, 259, 230, 265, 239, 220, 198, 207, 212, 210, 186),
        (200, 224, 236, 237, 236, 237, 237, 219, 198),
        (102, 126, 121, 114, 103, 68, 45, 50, 76),
        (89, 119, 116, 122, 113, 93, 84, 81, 94),
        (-8, 12, 12, -5)),
    '100': (  # bias twist built on step-down right front; rising square-back key edge
        (188, 214, 220, 206, 197, 205, 232, 278, 301, 318, 286, 248, 201),
        (184, 228, 211, 157, 164, 188, 258, 266, 204),
        (104, 91, 65, 39, 33, 62, 100, 132, 101),
        (100, 104, 92, 64, 89, 95, 44, 51, 91),
        (-13, -2, -6, 7)),
    '107': (  # right-over-left orchid frame; evenly pinched crop with down-swept left point
        (204, 247, 302, 313, 293, 264, 241, 193, 200, 229, 258, 242, 209),
        (209, 239, 213, 171, 211, 226, 253, 222, 187),
        (103, 139, 140, 144, 143, 104, 81, 71, 90),
        (101, 125, 94, 93, 136, 136, 111, 129, 99),
        (-16, 15, -2, 8)),
    '107q': (  # broad split phoenix wings with waist fins; low extra-wide reverse scoop
        (188, 227, 283, 312, 288, 250, 186, 251, 283, 310, 288, 237, 194),
        (182, 201, 210, 143, 126, 135, 153, 186, 193),
        (86, 87, 49, 33, 91, 84, 41, 79, 93),
        (87, 82, 59, 49, 38, 56, 79, 93, 94),
        (16, 14, -6, 12)),
    '113': (  # false crossover high-left squared shoulder; paired apron points and diagonal rear notch
        (178, 208, 217, 226, 223, 205, 209, 260, 292, 316, 303, 248, 196),
        (195, 231, 255, 265, 238, 217, 178, 168, 180),
        (82, 77, 68, 35, 110, 41, 62, 89, 90),
        (99, 126, 113, 91, 59, 48, 66, 90, 95),
        (12, 0, -5, 11)),
    '114': (  # double folded arrow front and shallow angular hip fold; rear blade cut
        (196, 240, 280, 268, 299, 221, 152, 219, 278, 239, 255, 231, 187),
        (198, 238, 271, 250, 172, 129, 156, 211, 183),
        (97, 125, 130, 112, 60, 107, 122, 99, 95),
        (102, 92, 80, 53, 35, 53, 95, 114, 98),
        (-11, -6, 6, -8)),
    '114y': (  # off-centre square window with layered left point and short reverse tab
        (197, 249, 279, 298, 266, 235, 193, 177, 195, 249, 269, 235, 196),
        (192, 217, 189, 215, 225, 231, 207, 205, 188),
        (104, 103, 108, 125, 118, 79, 46, 42, 85),
        (100, 113, 120, 122, 94, 65, 77, 106, 96),
        (13, 10, -9, 9)),
    '145': (  # diagonal kite cowl; reverse V under knife-edged twin tails
        (201, 239, 278, 292, 249, 234, 202, 160, 174, 209, 257, 239, 189),
        (201, 242, 250, 199, 131, 180, 243, 251, 201),
        (104, 122, 119, 108, 76, 63, 60, 102, 103),
        (87, 68, 49, 37, 58, 41, 63, 98, 99),
        (-8, -10, -6, 4)),
    '163': (  # scarlet stepped collar over stepped skirt-front hem; stepped reverse facing
        (191, 233, 254, 257, 275, 300, 313, 287, 259, 255, 262, 231, 188),
        (190, 209, 240, 221, 199, 220, 241, 218, 195),
        (103, 133, 143, 122, 117, 129, 112, 96, 88),
        (100, 88, 72, 76, 92, 113, 116, 113, 107),
        (11, 13, 8, -7)),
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
    # Fit the low side of an asymmetric neckline over the real apex.
    # Keep the shoulder, centre notch and back on the original draft.
    cx,cy = figure._PROFILES[code][:2]
    cap = (cy+21)*.001 - 60*(u-cx*.001)**2
    allowance = cap-top
    # Taper off before the centre seam: abs(x) has no tangent there.
    cup = cm._step(z-.094,.050)*cm._step(u-.024,.028)
    top += cup*.5*(allowance+np.hypot(allowance,.008))
    curve = np.clip(u/.128,0,1)**1.4
    waist = .988 + .012*curve if hosiery.LOOK[code].top is None else .928 + .022*curve
    return top,bottom,waist


def _interpolate(mesh, a, b, h):
    """Add edge samples, interpolating influences in joint space."""
    p,n,uv,_,ib,w = mesh[:6]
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
    result = (interp(p),interp(n,True),interp(uv),None,
              np.vstack((ib,ids.astype('u1'))),np.vstack((w,extra)))
    if len(mesh) == 6:
        return result  # The accessory writer builds its own tangent frame.
    t,hand = mesh[6:]
    return (*result,interp(t,True),np.concatenate((hand,hand[a])))


def _refine(code, level, draft):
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
    for edge,height in zip(draft(code,p)[:2],draft(code,q)[:2]):
        chord = (edge[a[near]]+edge[b[near]])*.5
        divide |= (abs(height-q[:,1])<.035)&(abs(height-chord)>.0007)
    select = near[divide]
    # A single very long donor edge can span an entire curved leg opening.
    # Resolve the facing before lifting it; leave the untouched legs alone.
    detail = (mid[:,1]>.79)&(mid[:,1]<.957)&(abs(mid[:,0])<.135)
    if code=='041' and draft is edges:
        # Refine the bow interior only. Leave the boundary and the narrow
        # central dart to the curvature-based splits above.
        detail |= (mid[:,1]>1.105)&(mid[:,1]<1.202)&(abs(mid[:,0])<.052)&(mid[:,2]>.069)
    selected = np.flatnonzero(detail)
    length = np.linalg.norm(p[a[selected]]-p[b[selected]],axis=1)
    select = np.union1d(select,selected[length>.009])
    return _bisect(level, faces, select)


def contours(level, lod):
    """Refine the small relief zones in the two near views only."""
    for spacing in ((.0075,.0045),(.010,),(),(),())[lod]:
        p,faces = level[0],level[3]
        a = faces.ravel()
        b = faces[:,[1,2,0]].ravel()
        x,y,z = ((p[a]+p[b])*.5).T
        breast = (abs(abs(x)-.068)<.012)&(abs(y-1.222)<.011)&(z>.116)
        saddle = (abs(x)<.012)&(abs(y-.858)<.014)&(z>-.006)&(z<.058)
        area = np.flatnonzero(breast|saddle)
        span = np.linalg.norm(p[a[area]]-p[b[area]],axis=1)
        mesh,tri = _bisect(level,faces,area[span>spacing])
        level = (*mesh[:3],tri,*mesh[4:])
    return level


def _bisect(level, faces, select):
    p = level[0]
    a = faces.ravel()
    b = faces[:,[1,2,0]].ravel()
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


def _bind(code, mesh, skin, cloth, draft):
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
    top,bottom,waist = draft(code,panel)
    inset = np.minimum(abs(y-waist),np.minimum(abs(y-bottom),abs(y-top)))
    thickness = .0016*cm._step(y-.88,.080) + .0018*cm._step(.006-inset,.012)
    if code=='041' and draft is edges:
        # Sculpt the knot and both rolled lobes in the same local frame as
        # the embroidered ribbon. The mirrored chart seam shares this crest.
        scale = np.clip((top-bottom)/.125,.8,2.4)
        u = .125*np.arctan2(abs(x)*(11/14),z)/scale
        v = (y-bottom-.60*(top-bottom))/scale
        knot = cm._bell(u,.005)*cm._bell(v,.007)
        fold = cm._bell(u-.014,.008)*cm._bell(v-.002,.009)
        thickness += .0055*knot+.0042*fold
    # An adjacent UV chart can share just a corner, not a whole rim edge.
    thickness[np.isin(group[fabric],group[rim])] = .0034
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


def cut(code, level, *, draft=edges):
    # Arms fall beside the torso in bind pose. Exclude them by a continuous
    # lateral boundary, not by material name, triangle centre or VB capacity.
    def neckline(p):
        x,y,_ = p.T
        side = .128 + .32*np.maximum(1.23-y,0.) - abs(x)
        side[y<.98] = np.maximum(side[y<.98],.18-abs(x[y<.98]))
        return np.minimum(draft(code,p)[0]-y,side)
    def hem(p):
        return p[:,1]-draft(code,p)[1]
    def waistband(p):
        return p[:,1]-draft(code,p)[2]
    mesh,faces = _refine(code,level,draft)
    mesh,cloth,skin = _split(mesh,faces,neckline(mesh[0]),neckline)
    mesh,bodice,lower = _split(mesh,cloth,hem(mesh[0]),hem)
    mesh,waist,lower = _split(mesh,lower,waistband(mesh[0]),waistband)
    return _bind(code,mesh,np.vstack((skin,waist)),np.vstack((bodice,lower)),draft)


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


def refine_limbs(skin, dress, panels):
    """Spend spare index space on long, curved edges without splitting seams."""
    first = skin['lods'][-1]
    adjacent = dress['lods'][0]['idx_off'] - (first['idx_off']+2*first['idx_cnt']) < 8
    available = [sum(ld['idx_cnt']//3 for ld in shape['lods']) for shape in (skin,dress)]
    used = [sum(len(parts[k]) for parts in panels) for k in (1,2)]
    if adjacent:
        spare = sum(available)-sum(used)
    elif used[0]>available[0] or used[1]>available[1]:
        spare = available[1]-sum(used)
    else:
        spare = available[1]-used[1]
    # Each split on an interior edge adds two triangles. Leave room for
    # 8-byte alignment of the ten index buffers in the shared allocation.
    remaining = (spare-16)//2
    for j,threshold in enumerate((.019,.032)):
        if remaining <= 0:
            break
        mesh,body,cloth = panels[j]
        p,n = mesh[:2]
        a,b = cloth.ravel(),cloth[:,[1,2,0]].ravel()
        mid = .5*(p[a]+p[b])
        arm = (abs(mid[:,0])>.19)&(abs(mid[:,0])<.46)
        leg = (mid[:,1]>.14)&(mid[:,1]<.736)
        region = np.flatnonzero(leg|arm)
        ab = np.sort(np.column_stack((a[region],b[region])),axis=1)
        edges,inv,count = np.unique(ab,axis=0,return_inverse=True,return_counts=True)
        left,right = edges.T
        chord = p[right]-p[left]
        width = np.linalg.norm(chord,axis=1)
        bend = np.einsum('ij,ij->i',chord,n[right]-n[left])*.125
        # Preserve hard seams and intentional inward folds. The midpoint
        # comes from the two endpoint tangent planes, not a global scale.
        take = (count==2)&(width>threshold)&(bend>.00015)
        choices = np.flatnonzero(take)
        if len(choices)>remaining:
            priority = bend[choices]*width[choices]
            take.fill(False)
            take[choices[np.argpartition(priority,-remaining)[-remaining:]]] = True
        refined,faces = _bisect(mesh,cloth,region[take[inv]])
        lift = np.minimum(bend[take],.0014)
        refined[0][len(p):] += lift[:,None]*refined[1][len(p):]
        panels[j] = refined,body,faces
        remaining -= len(lift)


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
