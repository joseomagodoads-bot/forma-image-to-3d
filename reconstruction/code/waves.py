"""Long, overlapping chestnut waves. Depth behind the shoulders, distribution
of locks over the back and the lengths hidden by the shirt are inferred."""
import numpy as np
from locks import lock
MATS={}

# Stations at the occiput, shoulders, elbows and waist. The locks part along
# the curved back of the skull, then alternately roll over one another.
stations=np.array([
# y    centre span   depth  edge   billow  breadth
 [57,   465,  32,    -24,    18,    0,    4],
 [86,   469,  74,    -58,    35,    2,   11],
 [126,  476,  98,    -84,    48,    4,   16],
 [175,  481, 115,    -96,    56,    6,   19],
 [228,  486, 122,    -93,    48,    9,   22],
 [278,  501, 130,   -100,    38,   11,   23],
 [337,  509, 149,   -120,    22,   10,   23],
 [391,  509, 174,   -138,    32,   15,   25],
 [450,  497, 181,   -145,    45,   14,   24],
 [509,  496, 182,   -146,    47,   15,   23],
 [559,  499, 174,   -141,    42,   17,   21],
 [607,  491, 169,   -139,    40,   17,   18],
 [653,  491, 160,   -141,    34,   17,   14],
 [699,  500, 144,   -148,    24,   15,    9],
 [742,  511, 127,   -149,    20,   12,    5]],float)

def _wave(u,k,layer):
    # Fan out from a displaced parting. Phase lag lets the broad crests
    # alternate with the recesses of the next curtain.
    rear=layer==1
    phase=.73*k+2.4*layer+1.23*np.sin(4.7*k)
    end=716-48*u*u+18*u+25*np.sin(2.6*k+layer)-19*(layer==0)
    yy=np.r_[stations[:11,0],np.linspace(559,end-38,4)[1:],end-15,end-4,end]
    y=yy+np.sin((yy-55)*.009)*9*np.sin(phase)
    c,w,d,edge,a,b=[np.interp(y,stations[:,0],s) for s in stations.T[1:]]
    phi=(y-170)*(.025+.002*np.sin(phase))+phase
    crest=.55*np.sin(phi)+.45*np.sin(.031*y-1.7*u+layer)
    x=c+u*w+a*(crest+.24*np.sin(1.64*phi))
    z=d+edge*(u*u)+a*(.71*np.cos(phi)+.32*np.cos(.034*y+3*u))
    z+=np.interp(y,[57,145,282,390,700],[0,-12,-21,-29,-19] if rear else [6,10,9,4,4])
    r=b*(1.03+.11*np.sin(.021*y+phase))*(.88 if rear else 1.15)
    dep=r*(.72 if rear else 1.00)
    # Swivel tips as they narrow. A few turn back toward the surface.
    sign=1 if np.cos(phase)>.1 else -1
    x[-4:]+=np.array([0,8,20,34])*sign*(.75+.2*np.cos(k))
    z[-4:]+=np.array([0,5,10,14])*np.sin(phase)
    y[-1]-=6+6*np.cos(4*k)
    rake=np.array([.98,.68,.32,.042])
    r[-4:]*=rake
    dep[-4:]*=rake
    return np.c_[x,y,z,r,dep]

def build(ctx):
    result=[]
    for layer,n in enumerate([13,15]):
        for i,u in enumerate(np.linspace(-.97,.97,n)):
            k=i+n*layer
            guides=_wave(u,k,layer)
            mat=('hair','hair','hair_mid','hair','hair','hair_dark')[i%6] if layer else 'hair_dark'
            p=lock('Cascade_%02d_%02d'%(layer,i),guides,mat,k,5,24,[1,0,0],.68*np.sin(2*k))
            result.append(p)
            if layer and (i%3!=2):
                # Follow one ridge from the actual rotating cross-section,
                # lifting away gradually at the curled tip.
                j=5+i%4
                ribs=p['vertices'][:-2].reshape(-1,24,3)[::5,j].copy()
                t=np.linspace(0,1,len(ribs))
                ribs[:,2]-=2.8*np.sin(6*t+i)
                ribs[-3:,0]+=np.array([1,5,12])*np.cos(i)
                radius=.3+(2.5+.9*np.sin(i))*np.sin(np.pi*t)**.85
                result.append(lock('Cascade_filament_%02d'%i,np.c_[ribs,radius,.77*radius],
                                   'hair_mid' if i%4 else 'hair',k*2,4,10,[1,0,0],.25))
    # Front of the mass in the two openings beside the torso. The shorter
    # swirls nest behind the ears and open out into the longer curled ends.
    for s in [-1,1]:
        for i in range(5):
            q=i/4
            y=np.array([94,132,182,234,286,339,390,455,505,553,596,636,663,682,689,683],float)
            y+=np.clip((y-510)/160,0,1)*(15*s+16*np.sin(3.6*i+s)-13*q)
            inner=[433,422,420,425,434,430,421,412,400,394,388,390,389,391,385,379] if s<0 else [524,539,565,566,569,573,591,604,609,605,601,592,586,589,599,612]
            outer=[399,383,371,372,368,349,328,315,311,310,319,314,300,305,315,326] if s<0 else [541,568,591,615,643,665,672,673,681,672,667,681,681,670,652,643]
            phi=.031*y+i*2.2+s
            x=np.array(inner)*(1-q)+np.array(outer)*q+np.sin(phi)*np.interp(y,[94,210,363,581,686],[1,4,8,13,7])
            z=np.interp(y,[94,148,219,279,338,396,452,524,634,700],
                        [-19,-26,-43,-51,-94,-109,-115,-110,-105,-111])
            z+=q*np.interp(y,[94,200,269,345,391,477,628],[5,42,29,10,16,38,42])
            z+=8*np.cos(phi)
            r=np.array([3,13,18,21,21,20,22,21,19,17,16,13,9,6,3,.55])*(1-.14*q)
            dep=r*(.88+.12*np.sin(phi))
            g=np.c_[x,y,z,r,dep]
            stem='Gorge_%s_%02d'%('L' if s<0 else 'R',i)
            result.append(lock(stem,g,'hair_dark' if i%2==0 else 'hair',i+4*s,5,22,[1,0,0],.65*s))
    # Ease the underside around the high shoulder of the lifted arm.
    for mesh in result:
        x,y,z=mesh['vertices'].T
        z-=8*np.exp(-((x-645)/53)**2-((y-370)/44)**2)
    return result
