"""Evening wardrobe. Coordinates are in each garment's 1024-unit UV atlas."""
import math

import numpy as np
from PIL import Image, ImageDraw

# Exact head variants only; leave inherited, disguise and unpainted channels alone.
COSMETICS = {
    'HD_049': ('963947', '641f31'), 'HD_093': ('923e4a', '472437'),
    'HD_093y': ('863348', '542135'), 'HD_090': ('934839', '295355'),
    'HD_092': ('bb647e', '4d416f'), 'HD_099': ('be696c', '9a4158'),
    'HD_099y': ('ae475c', '8a3349'), 'HD_097': ('a04b49', '601e36'),
    'HD_114': ('793448', '392532'), 'HD_054y': ('a55061', '57274b'),
    'HD_036y': ('9c3a50', '702037'), 'HD_027': ('ad5363', '482f61'),
}

# The full-height 114y outfit has a different UV map from the other three.
WAISTS = {'CD_036y': ('CMN_Character_Tatto_ZGuipure', (48, 24, 39)),
          'CD_114y': ('CMN_Character_Tatto_ZRaven', (34, 24, 34)),
          'CD_092y': ('CMN_Character_Tatto_ZIris', (38, 28, 62)),
          'CD_099y': ('CMN_Character_Tatto_ZSwan', (238, 218, 210))}


def waist_masks():
    for mid, (name, _) in WAISTS.items():
        image = Image.new('L', (1024, 1024))
        pen = ImageDraw.Draw(image)
        if mid != 'CD_114y':
            # The top is under the skirt. Tuck the ends under the skinned
            # stocking, rather than painting a horizontal band around the leg.
            for flip in (False, True):
                def strap(points, width):
                    pen.line([(594-u if flip else u,v) for u,v in points], 255, width)
                if mid == 'CD_092y':
                    strap([(180,303),(209,365),(202,415)], 8)
                    strap([(221,303),(189,365),(202,415)], 8)
                elif mid == 'CD_099y':
                    strap([(183,300),(202,365),(202,415)], 11)
                    strap([(169,300),(189,365),(202,415)], 4)
                else:
                    strap([(177,307),(192,352),(196,392)], 9)
                    strap([(213,307),(192,352)], 5)
                strap([(110,321),(102,367),(99,415)], 8)
                if mid != 'CD_036y':
                    for side in (-1,1):
                        strap([(202,382),(202+side*14,374),(202+side*12,385),(202,382)], 6)
                        strap([(202,382),(202+side*9,399)], 4)
        if mid == 'CD_036y':
            # A scalloped black-lace inset underneath the gold bodice.
            for side in (-1, 1):
                for x in range(0, 119):
                    x0 = 782 + side*x
                    end = 451 + 14*math.cos(x*.042) + 4*math.cos(x*.32)
                    for y in range(387, int(end)+1):
                        t = y - 387
                        edge = 16 + .17*t
                        if x < edge:
                            fill = min((t+x*.43)%14, (t-x*.43)%14) < 3.2
                        else:
                            flower = math.cos(x*.32)+math.cos(t*.38)
                            fill = abs(flower) < .82 or abs(x-edge)<4 or end-y<4
                        if fill:
                            pen.point((x0, y), 255)
        elif mid == 'CD_114y':
            # Two tapered feather fans meeting under the breastplate.
            for side in (-1, 1):
                def poly(points):
                    pen.polygon([(812+side*x,y) for x,y in points], 255)
                poly([(0,266),(15,291),(9,308),(0,324)])
                for k in range(5):
                    x, y = 102-11*k, 266+14*k
                    poly([(8,297+k*7),(x-16,y+4),(x,y-7),(x-6,y+8),
                          (x-18,y+13),(12,302+k*7)])
                poly([(0,326),(10,336),(0,354)])
        yield name, image.convert('RGBA')


DRESSES = {'CD_049y', 'CD_093', 'CD_092y', 'CD_099y', 'CD_090'}


class Tailor:
    def __init__(self, image):
        self.image = image
        self.scale = image.width / 1024
        self.pen = ImageDraw.Draw(image)

    def line(self, points, color, width):
        self.pen.line([(round(x*self.scale), round(y*self.scale)) for x,y in points],
                      color, max(1,round(width*self.scale)), joint='curve')

    def lacing(self, x, y, half, step, rows, satin, light):
        # Raised edges, recessed placket, alternating over-under satin stitches.
        ink = '#231727'
        for sign in (-1, 1):
            rail = [(x+sign*half,y-2),(x+sign*half,y+rows*step+3)]
            self.line(rail, ink, 5)
            self.line(rail, satin, 2)
        for j in range(rows):
            top = y+j*step
            for sign in (1,-1) if j%2 else (-1,1):
                cord = [(x+sign*half,top),(x-sign*half,top+step)]
                self.line(cord, ink, 4.5)
                self.line(cord, satin, 2.6)
                self.line([(x+sign*half*.85,top+1),(x+sign*half*.35,top+.32*step)], light, 1.3)

    def spray(self, x, y, size, ink, silk):
        # Paired willow leaves; fine outline keeps the tip legible at half size.
        for s in (-1, 1):
            for j in range(3):
                pts = [(x+s*size*a,y+size*(b+.27*j)) for a,b in
                       [(0,0),(.38,-.48),(.91,-.77),(.67,-.34),(0,0)]]
                self.line(pts, ink, 3)
                self.line(pts, silk, 1.6)
        self.line([(x,y-size),(x,y+size*.95)],silk,2.4)


def lace(rgb, rect, ink, lining, edge, period, region):
    """Cut velvet over an opaque satin lining. Keep original fold luminance."""
    x0,y0,x1,y1 = rect
    panel = rgb[2*y0:2*y1,2*x0:2*x1]
    y,x = np.ogrid[2*y0:2*y1,2*x0:2*x1]
    x,y = x*.5,y*.5
    use = region(x,y)
    d = edge(x,y)
    net = (np.abs((x+y*.78)%period-period/2)<1.05) | (np.abs((x-y*.78)%period-period/2)<1.05)
    scallop = np.sin(x*math.pi/period)*2.2
    border = np.abs(d-scallop)<2.1
    motif = np.abs(np.cos(x*math.pi/period)+np.cos(y*math.pi/period))>1.22
    velvet = (d>scallop) | net | border | motif
    value = panel[use].mean(1)
    shade = np.clip(value/np.median(value),.47,1.3)
    colors = np.where(velvet[use,None], ink, lining)
    colors[border[use]] = np.array(lining)*.72
    panel[use] = np.clip(colors*shade[:,None],0,255).astype('u1')


def dress(g, buf, mid):
    start = buf.index(b'BNTX')
    key = mid + '_BC'
    source = g.bntx_decode_img(buf, key, start)
    rgba = np.array(source)
    rgb = rgba[:,:,:3]
    r, green, b = rgb.transpose(2,0,1)

    def dye(mask, tone, reference):
        # Keep painted folds and baked shadowing, never change alpha or normals.
        cloth = rgb[mask].astype('f')
        value = cloth.mean(1) / reference
        rgb[mask] = np.clip(value[:,None]*tone, 0, 255).astype('u1')

    if mid == 'CD_049y':
        dye((r>100)&(green<r*.69)&(b<green*.86), (128,35,55), 122)
        lace(rgb,(144,344,273,399),(58,19,38),(173,95,100),
             lambda x,y:y-363-20*np.exp(-((x-208)/18)**2),9,
             lambda x,y:(abs(x-208)<59)&(y>348+6*np.cos(x*.09))&(y<400-.005*(x-208)**2))
        dye((green>r*1.18)&(green>b)&(green<96), (43,32,48), 44)
    elif mid == 'CD_093':
        # Retain sage shadows, set the skirt and velvet sleeves to damson.
        dye((green>r*1.035)&(green>b*1.06)&(green<187), (77,43,73), 101)
        dye((r>106)&(green<r*.795)&(green>b*1.04), (184,119,117), 143)
        lace(rgb,(171,154,235,207),(45,20,40),(168,88,110),
             lambda x,y:y-174+.28*(x-192),6,
             lambda x,y:((x-202)/31)**2+((y-181)/24)**2<1)
    elif mid == 'CD_090':
        dye((green>r*1.3)&(b>r*1.2)&(green<145), (38,30,57), 72)
        lace(rgb,(380,341,772,484),(41,22,38),(161,90,89),
             lambda x,y:y-399+.33*abs(x-576),9,
             lambda x,y:(y>346+.42*abs(x-576))&(y<475)&(abs(x-576)<190))
    else:
        night = mid == 'CD_092y'
        if night:
            dye((b>r*1.28)&(b>green*1.15)&(r<128), (48,38,89), 86)
        else:
            dye((r>green*1.20)&(r>b*1.14), (151,48,76), 168)
            dye((green>r*1.26)&(green>=b*.93)&(green<190), (64,31,53), 103)
        lace(rgb,(651,615,738,735), (30,20,56) if night else (83,20,43),
             (143,106,169) if night else (202,115,133),
             lambda x,y:y-678+.42*(x-675),8,
             lambda x,y:(y>630)&(x>657)&(x<704+22*np.tanh((y-660)/14))&(y<728))

    image = Image.fromarray(rgba)
    a = Tailor(image)
    if mid == 'CD_049y':
        a.lacing(208,394,14,10,6,'#d69b83','#ffe2ae')
        for sign in (-1,1):
            panel = [(208+sign*x,y) for x,y in ((57,370),(51,392),(33,414),(23,444),(23,456))]
            a.line(panel,'#341727',8)
            a.line(panel,'#dd9e74',2)
            for j in range(5):
                a.spray(208+sign*31,510+j*37,10,'#542133','#df9873')
        a.spray(208,375,13,'#542133','#ffd79c')
    elif mid == 'CD_090':
        for side in (-1,1):
            seam = [(576+side*x,y) for x,y in [(13,412),(25,443),(43,460),(66,465),(88,453),(104,432),(110,404)]]
            a.line(seam,'#1e1420',9)
            a.line(seam,'#cc8d5b',2.5)
            a.spray(576+side*64,431,12,'#381b26','#cc8d5b')
    elif mid == 'CD_093':
        a.lacing(41,87,11,10,5,'#cb8c88','#ffe7bb')
        # The existing X cords are separate polygons, not part of the placket.
        a.line([(328,189),(378,189)],'#e3b279',5)
        for x in (552,630,722):
            for j in range(3):
                a.spray(x,288+43*j,16,'#482239','#ffe1b0')
        for j in range(9):
            a.spray(25+29*j,436+8*math.cos(j*.68),12,'#3e2035','#d9978c')
    else:
        silk = '#bea0ee' if night else '#f6c796'
        ink = '#292042' if night else '#5c1e40'
        a.lacing(330,702,22,22,5,silk,'#fff3db')
        for x in (58,147,246,345,434):
            a.lacing(x,309,13,15,4,silk,'#ffedd5')
        for x in (198,598):
            for sign in (-1,1):
                a.line([(x+sign*u,y) for u,y in [(0,231),(42,183),(82,157),(128,105)]],ink,5)
                a.line([(x+sign*u,y) for u,y in [(0,231),(42,183),(82,157),(128,105)]],silk,2.7)
                for u,y in ((44,152),(85,117),(125,77)):
                    a.spray(x+sign*u,y,15,ink,silk)
            a.spray(x,144,40,ink,silk)
    image.putalpha(source.getchannel('A'))
    g.bntx_inject_img(buf, start, key, image)
