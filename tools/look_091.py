"""091: square-neck pintucked blouse and a three-course mist-blue cake skirt."""
import numpy as np

from atelier import shell
from look_037y import Buck, arm, armscye, line, lod, sleeve_seams, stitch, walk


def build(body, level):
    l=lod(level); buck=Buck(body)
    n,m,r,sc,rc=((16,8,12,61,8),(13,6,10,51,7),(10,5,8,41,6),
                 (7,3,6,35,4),(4,2,4,15,3))[l]
    a=walk(n,m,.75,2.47)
    top=armscye(a,.75,2.47,1.339,1.339,.112)
    # Horizontal front ledge of the square opening meets two near-vertical
    # turns at the notches. No separate collar floating above the shoulders.
    top=np.where(a<.75,1.286+.053*np.clip((a-.55)/.20,0,1),top)
    t=line(r)[:,None]
    result=[]
    for side in (-1,1):
        y=top+(1.044-top)*t
        grid=buck.cloth(side*a,y,.027+.003*t)
        result.append((shell(grid,.0019),'knit','899eae','fit'))
        for seam,theta in sleeve_seams(grid[0,m:m+n+1],side,m):
            st=(1-(1-line(max(3,r//2)))**(1.85 if l<4 else 1.0))[:,None,None]
            end=arm(side,.228,theta,.055)
            outward=arm(side,.228,theta,1)-arm(side,.228,theta,0)
            # Gather the short cap into a slightly flared scalloped edge.
            cap=(1-st)*seam+st*end+outward*.024*np.sin(np.pi*st)
            cap[...,1]+=.004*st[...,0]**3*np.cos(4*theta)
            result.append((shell(cap,.0018),'knit','899eae','fit'))
    # Three pressed pleats across the bib. Each is a narrow turned fabric
    # blade: the root is sewn in, the outer lip stands proud.
    u=np.linspace(-.69,.69,max(5,n+1))
    v=line(2 if l>=3 else 4)[:,None]
    for i in range(3):
        y=1.255-.022*i-.007*np.cos(2*u)-.008*v
        blade=stitch(buck.cloth(u,y,.029),[result[i][0] for i in (0,3)],.006*v)
        result.append((shell(blade,.0015),'silk','b9c9d4','fit'))

    # Three actual overlapping flounces, rather than bands on one cone.
    # Upper: fine cord; middle: a deep undulating scallop; bottom: sawtooth
    # picots in a contrasting ink. Both the fold and the trim survive LOD4.
    a=np.linspace(-np.pi-.006,np.pi+.006,sc); t=line(rc)[:,None]
    freq=(12,12,10,8,5)[l]
    tiers=((1.058,.890,.019,.065,'93a9b9','silk','d2dce1'),
           (.924,.762,.049,.104,'859caf','embroidery','adbcca'),
           (.798,.620,.089,.141,'788fa3','satin','536f88'))
    for i,(root,hem,rootroom,room,dye,fabric,edye) in enumerate(tiers):
        phase=(freq-i)*a+.57*i
        wave=(1+np.cos(phase))/2
        if i==0:
            scallop=.004*wave
        elif i==1:
            scallop=.021*(1-wave)**1.4
        else:
            scallop=.015*(2/np.pi)*np.arcsin(np.sin(phase))
        y=root+(hem-root)*t+scallop*t**2
        ease=rootroom+(room-rootroom)*t+.013*t*wave
        tier=buck.cloth(a,y,ease)
        grounds=[result[i][0] for i in (0,3)] if i==0 else [result[-2][0]]
        offset=stitch(tier[0],grounds)-tier[0]
        tier+=offset*(np.maximum(1-t/.74,0)**2)[...,None]
        result.append((shell(tier,.0019),'satin',dye,'skirt'))
        k=line(2 if l>=3 else 4)[:,None]
        drop=(.008+.002*wave if i==0 else
              .012+.011*(1-wave) if i==1 else .009+.012*(scallop/.015+1)/2)
        edge=buck.cloth(a,y[-1]-k*drop,ease[-1]+k*(.003+.005*wave))
        result.append((shell(edge,.0016),fabric,edye,'skirt'))
    return result
