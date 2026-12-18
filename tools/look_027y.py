"""027y: a vertical rib column beneath a short, round-front cashmere jacket."""
import numpy as np

from atelier import shell
from blender_pattern import _section, _torso


def build(body, level):
    cols, ribs, sleeve = ((65,18,25),(53,16,21),(41,13,17),(29,10,13),(17,7,9))[level]
    hip = _torso(_section(body['p'][body['f']], .95), .95)
    sx, sz = np.ptp(hip, axis=0) / [.316,.204]
    a = np.linspace(np.pi+.02, -np.pi-.02, cols)[None, :]
    t = np.linspace(0, 1, ribs)[:,None]
    c, s = np.cos(a), np.sin(a)
    # Mock square neck, slightly swept shoulder, pegged but stride-open
    # at the back: the two ends of the centre-back seam diverge at the hem.
    split = np.clip((t-.68)/.32, 0, 1)**1.5
    angle = a*(1-.056*split)
    top = 1.335-.051*np.maximum(0,c)**3-.052*abs(s)**6
    top += (1.210-top)*abs(s)**8
    crown = np.minimum(1.225,top-.014)
    y = np.concatenate((np.linspace(top,crown,2,endpoint=False),
                        np.linspace(crown,.615+.012*c,ribs-2)))[:,0,:]
    rx = np.interp(y,[.59,.73,.9,.95,1.,1.07,1.12,1.2,1.26,1.35],
                   [.181,.179,.179,.180,.157,.121,.107,.137,.155,.146])
    rz = np.interp(y,[.59,.80,.95,1.02,1.10,1.16,1.23,1.29,1.35],
                   [.114,.125,.135,.109,.094,.117,.157,.125,.096])
    bust = ((.024+.0055*level)*np.maximum(c,0)*np.exp(
        -((np.abs(np.sin(angle))-.68)/.28)**2-((y-1.215)/.075)**2)
        + (.006+.004*level)*np.maximum(-c,0)*np.exp(
        -((np.abs(np.sin(angle))-.5)/.3)**2-((y-.96)/.08)**2)
        + (.005+.005*level)*np.maximum(c,0)*np.exp(
        -((np.abs(np.sin(angle))-.72)/.18)**2-((y-.97)/.07)**2))
    relief = ((.0028 if level < 3 else .0007)*np.cos(12*angle)
              + .015*np.exp(-((y-1.218)/.069)**2) + bust)
    grid = np.stack(((rx+relief)*sx*np.sin(angle), y,
                     -.01+(rz+relief)*sz*np.cos(angle)),axis=-1)
    pieces = [(shell(grid,.0026),'knit','62534e','dress')]
    # A box-backed bolero cut as one horseshoe. Rounded front corners
    # lift away at the sternum; extra length sits across the back only.
    b = np.linspace(0,1,(47,35,29,21,11)[level])[None,:]
    u = np.linspace(0,1,(11,9,7,5,4)[level])[:,None]
    opening = .34 + .32*u**2 + .16*(1-u)**2
    ang = -opening-(2*np.pi-2*opening)*b
    side, front = np.sin(ang),np.cos(ang)
    jtop = 1.358-.044*abs(side)**2-.045*np.maximum(front,0)**2
    jtop += (1.205-jtop)*abs(side)**8
    yj = (1-u)*jtop + u*(
         1.087+.054*np.maximum(front,0)**2-.017*(1-front)/2)
    # Same collarbone ease as the rib so the layered fronts stay registered.
    jbust = (.015+.005*level)*np.maximum(front,0)*np.exp(
        -((np.abs(side)-.6)/.26)**2-((yj-1.218)/.07)**2)
    width=np.interp(yj,[1.05,1.13,1.20,1.27,1.36],[.157,.152,.159,.177,.151])+jbust
    dep=np.interp(yj,[1.05,1.12,1.22,1.28,1.36],[.123,.118,.179,.145,.107])+jbust
    jacket = np.stack((sx*width*side, yj, -.012+sz*dep*front),axis=-1)
    pieces.append((shell(jacket,.0036),'knit','c6b4a0','fit'))
    for hand in (-1,1):
        h=np.linspace(0,1,(10,9,7,5,4)[level])[:,None]
        th=np.linspace(-.018,2*np.pi+.018,sleeve)[None,:]
        cs,sn=np.cos(th),np.sin(th)
        axis=(.166-.052*cs)*(1-h)+.348*h
        radius=.061+.012*np.sin(np.pi*h)-.010*h
        g=np.stack(np.broadcast_arrays(hand*(axis+.681*radius*cs),
                   1.45-.93*axis+.732*radius*cs,-.019+radius*sn),axis=-1)
        pieces.append((shell(g,.003),'knit','c6b4a0','fit'))
    return pieces
