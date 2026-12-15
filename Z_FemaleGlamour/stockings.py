"""Replace structural boot panels with a complete, skinned leg, not a paint mask."""
import numpy as np
from PIL import Image
from compression import zstd

import evening_embroidery

# Model variants that share a cut, accessory number, hem height and colourway.
# The foot comes from the already fitted CD_033, including the closed toe and arch.
STYLES = {
    '800': ('093', .657, 'Sprig', '443149', '977a98'),
    '801': ('041', .449, 'Argyle', '433744', '6b5260'),
    '802': ('027', .612, 'Rib', '412537', '714352'),
    '803': ('092 092y', .712, 'Snow', '34304b', '8e839d'),
    '804': ('099 099y', .712, 'Sprig', 'dadce7', '989eb8'),
    '805': ('114', .553, 'Bias', '372531', '795043'),
    '806': ('036', .595, 'Floret', '522839', 'a06573'),
    '807': ('054', .489, 'Rib', '45322f', '876854'),
    '808': ('107 107q', .482, 'Ribbon', 'efe3ce', 'c19182'),
    '809': ('034', .488, 'Diamond', '332a37', '766173'),
    '810': ('010', .955, 'Stars', 'e4dbee', 'ad86bb'),
    '811': ('048y', .955, 'Ribbon', '312037', '995374'),
    '812': ('090', .705, 'Stars', '302640', 'a98698'),
    '813': ('054y', .747, 'Bias', '3f2d2a', '9a7560'),
    '814': ('097 097y', .741, 'Snow', '433a55', 'a399b2'),
    '815': ('114y', .728, 'Argyle', '4f2631', '773947'),
    '816': ('036y', .756, 'Floret', '442234', '91526a'),
    '817': ('025y', .955, 'Snow', 'd3dcec', '8497b7'),
    '818': ('049', .955, 'Floret', '4e2b3f', 'bc7486'),
    '819': ('050', .955, 'Diamond', '30304a', '9885ae'),
    '820': ('050y', .955, 'Feather', 'ded9e5', '8d8bb3'),
    '821': ('052y', .955, 'Chevron', '253a3a', '8da383'),
    '822': ('091', .955, 'Sprig', 'ebdfcb', 'a58962'),
    '823': ('091y', .955, 'Lace', '312e3a', '9e7869'),
    '824': ('113', .955, 'Violet', 'e1cac3', 'b27972'),
    '825': ('145', .955, 'Seam', '2d2446', '9381ca'),
    '826': ('052', .955, 'Argyle', '493749', 'a17974'),
    '827': ('093y', .955, 'Petal', '302233', '995670'),
    '828': ('049y', .955, 'Bias', '341f32', '9e627d'),
    '829': ('039y', .955, 'Rib', '351f32', '884955'),
    '830': ('098', .955, 'Sprig', '4b1f29', '96584a'),
    '831': ('023 023q', .955, 'Lace', '291928', '884258'),
    '832': ('033y', .955, 'Diamond', '34213e', '905b76'),
}
BY_MODEL = {'CD_'+body: code for code,(models,*_) in STYLES.items() for body in models.split()}
FULL = {code for code, (_,top,*_) in STYLES.items() if top > .9}


def strip(buf, g, sh, bones, palette, mid):
    """Cut only skinned leg surfaces. Never cut a skirt, tail, or hand by height."""
    if BY_MODEL[mid] in FULL:
        # Whole-leg replacements also need the skirt and its merged shadow
        # separated from the old trousers. wardrobe.fit handles both together.
        return
    top = STYLES[BY_MODEL[mid]][1]
    leg = np.zeros(256, bool)
    for i,b in enumerate(palette):
        leg[i] = bones[b].endswith(('_Leg1','_Leg1Twist','_Leg2','_Knee','_Foot','_Toe'))
    for j,ld in enumerate(sh['lods']):
        if ld['prim'] != 3 or not ld['idx_cnt']:
            continue
        p,_,_,tri,ib,w = g.read_lod_geom(buf,sh,j)
        dominant = leg[ib[np.arange(len(p)),w.argmax(1)]]
        on_leg = dominant[tri].all(1)
        height = p[tri,1].max(1)
        # Keep a small overlap into the original skin at the top. Detached
        # armour and folded boot cuffs must disappear as complete islands.
        cut = on_leg & (height < top-.035)
        if '_Body' not in sh['name']:
            for island in g.find_islands(tri,len(p)):
                if not on_leg[island].all():
                    continue
                pts = p[np.unique(tri[island])]
                if pts[:,1].max() <= top and np.ptp(pts[:,0]) < .19:
                    cut[island] = True
        faces = np.frombuffer(buf, (np.uint8,np.uint16,np.uint32)[ld['idx_fmt']], ld['idx_cnt'], ld['idx_off']).reshape(-1,3)
        faces[cut] = 0
        # The retained net on 041 flares behind the calf; wider thighs also
        # break through on 093. Pull only the exposed cut edge inside the hem.
        if 'Shadow' in sh['name']:
            continue
        edge = np.unique(tri[on_leg & ~cut])
        edge = edge[(p[edge,1] < top+.008) & (np.abs(p[edge,0]) < .18)]
        if not len(edge):
            continue
        vb = sh['vb']
        pos = np.ndarray((len(p),3), '<f4', buffer=buf, strides=(vb['stride'],4),
                         offset=vb['file_off']+ld['first_v']*vb['stride']+vb['attrs']['_p0'][1])
        x,y,z = p[edge].T
        centre_z = np.interp(y,[.4,.45,.51,.6,.75],[-.036,-.029,-.004,-.006,-.012])
        tuck = np.clip((top+.008-y)/.032,0,1)*.26
        pos[edge,0] += (np.copysign(.091,x)-x)*tuck
        pos[edge,2] += (centre_z-z)*tuck


def clipped(g, donor, sh, palette, level, code, top, bottom):
    """Intersect source edges with the two hem planes, interpolating all weights."""
    p,n,u,tri,ib,w = g.read_lod_geom(donor,sh,level)
    y = p[tri,1]
    tri = tri[(y.min(1)<top) & (y.max(1)>bottom) & (tri[:,0]!=tri[:,1])]
    if code is None:  # full-length garment: hands can fall below the waist
        tri = tri[(abs(p[tri,0]) < .21).all(1)]
    # Carry weights in palette space while slicing: adjacent vertices need
    # not use the same ordering of joint slots.
    weights = np.zeros((len(p),max(palette)+1),np.float32)
    np.add.at(weights,(np.arange(len(p))[:,None],palette[ib]),w)
    a = np.column_stack((p,n,u,weights))
    for plane,sign in ((top,-1),(bottom,1)):
        inside = (a[:,1]-plane)*sign >= 0
        hits = inside[tri].sum(1)
        edges,extra,faces = {},[],[]
        for face in tri[(hits>0)&(hits<3)]:
            poly = []
            for prev,cur in zip(face[[2,0,1]],face):
                if inside[prev] != inside[cur]:
                    key = min(prev,cur),max(prev,cur)
                    if key not in edges:
                        start,end = a[prev],a[cur]
                        v = start + (end-start)*((plane-start[1])/(end[1]-start[1]))
                        v[1] = plane
                        edges[key] = len(a)+len(extra)
                        extra.append(v)
                    poly.append(edges[key])
                if inside[cur]:
                    poly.append(cur)
            for k in range(1,len(poly)-1):
                faces.append([poly[0],poly[k],poly[k+1]])
        tri = tri[hits==3]
        if extra:
            a = np.vstack((a,extra))
            tri = np.vstack((tri,faces))
    used,idx = np.unique(tri.ravel(),return_inverse=True)
    a = a[used]
    pos,norm,uv,weights = a[:,:3],a[:,3:6],a[:,6:8],a[:,8:]
    norm /= np.maximum(np.linalg.norm(norm,axis=1,keepdims=True),1e-6)
    joints = np.argsort(-weights,axis=1)[:,:4]
    w = np.take_along_axis(weights,joints,axis=1)
    w /= w.sum(1,keepdims=True)
    # Slight textile ease over the body; tuck the lower edge inside the boot.
    h = pos[:,1]
    # Allow for the donor and target thighs having different cross-sections.
    # Return the top edge inward to meet the underlying skin, rather than
    # tapering the visible wall through it and exposing triangles of skin.
    ease = np.clip((h-top+.135)/.10,0,1)
    extra = { '805':.011, '804':.001, '802':.001 }.get(code,.006)
    if code == '805':
        pos[:,0] += np.copysign(.007*ease,pos[:,0])
        pos[:,2] += .008*ease
    offset = .002 + extra*ease
    if code is None:
        offset = .001 - .006*ease
    if bottom>0:
        offset -= .012*np.clip((bottom+.095-h)/.095,0,1)
    pos[:,[0,2]] += norm[:,[0,2]]*offset[:,None]
    idx = idx.reshape(-1,3)
    border = np.flatnonzero(h==top)
    remap = np.full(len(pos),-1)
    remap[border] = len(pos)+np.arange(len(border))
    edges = np.concatenate([idx[:,[0,1]],idx[:,[1,2]],idx[:,[2,0]]])
    edges = edges[(remap[edges]>=0).all(1)]
    left,right = edges.T
    idx = np.vstack((idx,np.column_stack((right,left,remap[left])),
                     np.column_stack((right,remap[left],remap[right]))))
    inner = pos[border].copy()
    inner[:,[0,2]] -= norm[border][:,[0,2]]*.022
    inner[:,1] -= .005
    def extend(field):
        return np.vstack((field,field[border]))
    return np.vstack((pos,inner)),extend(norm),extend(uv),idx,extend(joints).astype('u1'),extend(w)


def fabric(code, mask):
    base, detail = (np.frombuffer(bytes.fromhex(value), dtype='u1') for value in STYLES[code][3:])
    rgb = np.where(mask[:,:,None]>127, base, detail)
    return Image.fromarray(evening_embroidery.paint(code, rgb, base, detail)).convert('RGBA')


def build(g, carrier, inv, covers):
    donor = zstd.decompress((g.OUT_ROMFS/'Character/CD/033/CD_033.bfres.zst').read_bytes())
    bones,pal,shapes = g.parse_bfres_all_lods(donor)
    sh = next(s for s in shapes if '_Body' in s['name'] and 'Shadow' not in s['name'])
    names,idx,_ = g.parse_bfres_all_lods(carrier)
    mapping = {names[idx[i]]:i for i in inv}
    palette = np.zeros(256,dtype='i')
    for i,b in enumerate(pal):
        palette[i] = mapping.get(bones[b],0)
    stock = zstd.decompress((g.BASE_ROMFS/'Graphics/Textures/character_default.bntx.zst').read_bytes())
    masks = {k:np.asarray(im.getchannel('R')) for k,im in g.hosiery.masks(g,stock)}
    from wardrobe import full_length
    full = full_length(g, mapping, covers, masks)
    for code,(bodies,top,pattern,*_) in STYLES.items():
        if code in FULL:
            lods, image = full(code)
            g.write_skinned_ac_shoe('AC_'+code, carrier, inv, lods, image)
            continue
        bottom = min(covers['CD_'+c] for c in bodies.split())
        if bottom:
            bottom -= .015
        # The last stock mesh is too angular around the knee. LOD3 also
        # fits the smallest carrier slot, so keep its round cross-section.
        lods = [clipped(g,donor,sh,palette,j,code,top,bottom) for j in range(4)]
        mask = masks[g.hosiery.NAMES[pattern]]
        g.write_skinned_ac_shoe('AC_'+code,carrier,inv,lods,fabric(code,mask))
