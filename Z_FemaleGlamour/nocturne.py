"""Coordinated stage costumes. Keys identify individual adult costume resources."""
import numpy as np

# Velvet, contrast stitch, warm mesh backing, stocking height, strap cut.
# Mesh is baked in the garment atlas. It never edits the shared skin material.
SETS = {
    '010':  ('2d255d','f5d494','dfc3b2',.664,'fan'),
    '048y': ('103c45','e6bb85','cfa898',.639,'cross'),
    '025y': ('43224d','e8c1df','d2bbb0',.678,'bow'),
    '049':  ('63152b','f6ad89','d3ac9b',.620,'bow'),
    '050':  ('103d34','dbb071','d8b7b6',.662,'fan'),
    '050y': ('644033','ffdf9d','d8b7b6',.642,'plunge'),
    '052y': ('21385a','f1d194','ccc1ab',.677,'cross'),
    '091':  ('822137','ffe4b9','d5bcb3',.624,'bow'),
    '091y': ('441f39','efacbd','d5bcb3',.657,'fan'),
    '113':  ('104242','f6ce91','d0b7ab',.644,'cross'),
    '145':  ('2d174b','c9a8ff','b9a08f',.666,'plunge'),
    '052':  ('1f1b43','e6988b','ccc1ab',.630,'plunge'),
    '093y': ('371529','e2a974','9a8179',.677,'fan'),
    '049y': ('51162b','f0aa75','d3ac9b',.694,'cross'),
    '039y': ('32143f','e1afd2','c9a18f',.644,'bow'),
    '098':  ('511328','edaa5b','c3a287',.662,'plunge'),
    '023':  ('4b1028','f2b679','c7ab98',.631,'cross'),
    '033y': ('641327','fbc488','c59f8b',.665,'fan'),
    '090':  ('291833','eda95b','9c7a6b',.705,'plunge'),
    '093':  ('321330','df909f','9a8179',.657,'cross'),
    '092y': ('291a49','c2a0f8','e2cac1',.712,'fan'),
    '099y': ('761a32','ffdbcf','e3c4b8',.712,'bow'),
    '036y': ('39102f','f7c07e','c7a28c',.756,'fan'),
    '097y': ('541427','eabd84','dbbfa6',.741,'plunge'),
    '114y': ('201522','c27292','94786a',.728,'cross'),
    '054y': ('4b133d','ff95b4','d0a895',.747,'bow'),
    '027y': ('251639','f3bb73','e8c6b6',.728,'cross'),
}
SETS['023q'] = SETS['023']


def _colors(code):
    ink,trim,mesh,height,cut = SETS[code]
    return *(np.frombuffer(bytes.fromhex(v),'u1').astype('f') for v in (ink,trim,mesh)),height,cut


def _stroke(value, half):
    return np.clip((half+.0015-np.abs(value))/.003,0,1)


def _blend(canvas, color, strength):
    canvas += (color-canvas)*strength[:,None]


def bodice(code,xyz,rgb):
    """Fit the cups and the laced back to the body, not to UV island edges."""
    ink,trim,mesh,_,cut = _colors(code)
    x,y,z = xyz.T
    a = abs(x)
    front = z>0
    source = rgb.astype('f')
    light = np.clip(.71+source.mean(1)*.003,.74,1.25)
    # Fine stretch tulle between boning channels. Velvet cups stay solid.
    net = np.minimum(abs(np.sin(138*x+105*y)),abs(np.sin(138*x-105*y)))
    backing = mesh*.78+ink*.17 if cut in ('plunge','bow') else mesh*.65+ink*.29
    color = np.broadcast_to(backing,source.shape).copy()
    _blend(color,ink,np.clip((.38-net)*2,0,.56))
    waist = np.clip((y-1.00)/.16,0,1)
    midriff = (y<1.164)&front
    if cut=='plunge':
        # Open illusion panel down to the waist with two swept velvet sides.
        curve = .014+.086*waist**1.4
        _blend(color,ink,midriff*(a>curve)*.93)
        _blend(color,trim,midriff*_stroke(a-curve,.0035))
    elif cut=='cross':
        diagonal = abs(y-1.083)*1.33
        _blend(color,ink,midriff*_stroke(a-diagonal,.015))
        _blend(color,trim,midriff*_stroke(a-diagonal,.0028))
    elif cut=='bow':
        rib = .078-.030*np.sin(waist*np.pi)
        _blend(color,ink,midriff*(a>rib)*.96)
        _blend(color,trim,midriff*_stroke(a-rib,.0035))
        bow = (.008+.45*a>abs(y-1.123))&(a<.044)&midriff
        color[bow] = ink
        color[bow&(a<.009)] = trim
    else:
        rib = .048+.035*waist
        _blend(color,ink,midriff*(a<rib)*.96)
        _blend(color,trim,midriff*_stroke(a-rib,.0028))
    # Set the ribbon pitch independently of the shoulder width.
    width = np.where(front,.025,.054+.019*waist)
    laced = ~front | (midriff & (cut=='fan'))
    cord = abs((y*(20 if cut in ('bow','cross') else 27)+.25)%1-.5)*2
    _blend(color,ink,(~front & (a<width))*.36)
    _blend(color,ink,_stroke(a-width,.007)*laced)
    _blend(color,trim,_stroke(a-width*cord,.0055)*laced)
    _blend(color,trim,_stroke(a-width,.0025)*laced)
    # Heart, petal, and diagonal balconette necklines share the lower seam.
    d = (a-.070)/.066
    low = 1.157+.044*np.minimum(d*d,1.55)
    if cut=='fan':
        high = 1.262-.052*d*d+.24*(a-.055)
    elif cut=='cross':
        high = 1.204+.69*a
    elif cut=='bow':
        high = 1.272-.061*d*d
    else:
        high = 1.177+.97*a
    cup = front & (a<.146) & (y>=low) & (y<=high)
    velvet = ink[None,:]*(1.04+.28*np.cos(d*2.8)+.10*np.cos(y*91))[:,None]
    color[cup] = velvet[cup]
    rim = high+.006*np.cos(208*x)
    petals = (np.cos(194*x)+np.cos(214*y))>1.04
    _blend(color,trim,.64*petals*cup*(high-y<.039))
    _blend(color,ink,front*_stroke(y-rim,.007))
    _blend(color,trim,front*np.maximum(_stroke(y-rim,.0026),_stroke(y-low,.003)))
    # Connect the upper points to the neck instead of drawing horizontal bands.
    strap = .11-(y-1.262)*(.79 if cut in ('plunge','fan') else .40)
    top = y>1.24
    _blend(color,ink,_stroke(a-strap,.009)*top)
    _blend(color,trim,_stroke(a-strap,.0024)*top)
    if cut=='cross':
        _blend(color,ink,_stroke(a-abs(y-1.276)*.89,.006)*top*front)
    stone = (a/.011+abs(y-1.17)/.019<1)&front
    color[stone] = trim
    color *= light[:,None]
    fade = np.clip((.175-a)/.031,0,1)*np.clip((y-.992)/.029,0,1)*np.clip((1.355-y)/.03,0,1)
    # Retain deep ink outlines and some of the original embroidery relief.
    fade *= .94*np.clip(source.max(1)/32,0,1)
    _blend(source,color,fade)
    return np.clip(source,0,255).astype('u1')


def stockings(code,atlas,rgb):
    """Join the existing woven lower leg to a scalloped top and suspender straps."""
    ink,trim,mesh,height,cut = _colors(code)
    active = atlas[:,:,1]>.50
    x,y,z = atlas[active].T
    a = abs(x)
    theta = np.arctan2(a-.09,z+.012)
    h = y-height-.014*np.cos(2*theta)-.010*np.cos(theta)
    wave = h+.006*np.cos(12*theta)
    flowers = np.cos(theta*14)+np.cos(248*h)
    bare = mesh*.91+ink*.09
    color = rgb[active].astype('f')
    # Gradual density change, then a separate embroidered welt.
    _blend(color,mesh,.25*np.clip((h+.17)/.10,0,1))
    _blend(color,bare,np.clip((wave+.007)/.008,0,1))
    band = (wave>-.054)&(wave<0)
    _blend(color,ink,band*.91)
    _blend(color,trim,band*(flowers>1.04)*.86)
    _blend(color,trim,.82*np.maximum(_stroke(wave+.007,.0025),_stroke(h+.046,.0025)))
    # Front and rear straps run from the stocking top to the high-cut hip seam.
    u = np.clip(h/(.92-height),0,1)
    center = np.where(z>-.01,.097,.112)
    if cut=='cross':
        line = abs(abs(a-center)-.040*abs(1-2.1*u))
    elif cut=='fan':
        line = abs(abs(a-center)-.047*u)
    elif cut=='plunge':
        line = abs(a-center+.034-.058*u)
    else:
        line = abs(a-center-.016*u)
    ribbon = (h>-.018)&(abs(z+.012)>.023)&(y<.931)
    _blend(color,ink,ribbon*_stroke(line,.0075))
    _blend(color,trim,ribbon*_stroke(line,.0017)*.70)
    knot = abs(a-center)
    bow = (knot<.024)&(abs(h-.004)<.004+.42*knot)&(z>.022)
    color[bow] = trim if cut=='bow' else ink
    # Matching satin and guipure facing closes the two hip seams.
    opening = y-.819-.62*a+.026*np.clip(-z/.1,0,1)
    edge = opening-.005*np.cos(214*x)
    lace = (np.cos(269*x)+np.cos(218*y)>1.05)&(opening<.044)
    _blend(color,ink,np.clip((edge+.01)/.01,0,1))
    _blend(color,trim,(edge>0)*np.maximum(_stroke(edge-.006,.003),lace*.88))
    rgb[active] = np.clip(color,0,255).astype('u1')
    # Extend at UV seams to keep bilateral filtering from drawing a dark stripe.
    for _ in range(3):
        covered = active.copy()
        for axis in (0,1):
            for shift in (-1,1):
                dst = [slice(None),slice(None)]
                src = dst.copy()
                dst[axis] = slice(1,None) if shift>0 else slice(None,-1)
                src[axis] = slice(None,-1) if shift>0 else slice(1,None)
                dst,src = tuple(dst),tuple(src)
                fill = active[src]&~covered[dst]
                rgb[dst][fill] = rgb[src][fill]
                covered[dst] |= fill
        active = covered
    return rgb
