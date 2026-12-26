"""Cinematic gradient descent lesson, rendered as a vertical MP4.

Run: python gradient_descent.py
Needs: numpy, Pillow, FFmpeg (on PATH).
The code highlighted in the video is actually executed under sys.settrace().
The renderer uses a convex quadratic toy loss, not a trained neural network.
"""
import math, os, sys, subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W,H=1080,1920
FPS=24
OUT=Path(__file__).with_name("gradient_descent.mp4")
PROGRAM="""import numpy as np
def loss(w):
    return 0.5*w[0]**2 + w[1]**2
w = np.array([3.4, -2.7])
lr = 0.25
for step in range(10):
    grad = np.array([w[0], 2*w[1]])
    w -= lr * grad
    error = loss(w)"""
# Capture actual execution state BEFORE each line runs.
events=[]
filename="<gradient_descent_demo>"
def trace(frame,event,arg):
    if frame.f_code.co_filename!=filename: return None
    if event=="line":
        loc=frame.f_globals
        events.append(dict(line=frame.f_lineno,
            w=loc.get("w",np.array([3.4,-2.7])).copy(),
            grad=loc.get("grad",np.zeros(2)).copy(),
            step=loc.get("step",-1)))
    return trace
ns={}
sys.settrace(trace)
try: exec(compile(PROGRAM,filename,"exec"),ns)
finally: sys.settrace(None)

def cost(w): return .5*w[0]**2+w[1]**2
path=[np.array([3.4,-2.7])]
for e in events:
    if e["line"]==9: path.append(e["w"].copy())
assert len(path)==11 and cost(path[-1])<cost(path[0])
# Every trace event gets its own visible line highlight.
duration={1:1.05,2:.85,3:.43,4:1.0,5:.9,6:.40,7:.55,8:.78,9:.45}
timeline=[]
t=0.0
for e in events:
    d=duration[e["line"]]
    if e["line"]==6 and e["step"]==9: d=.55
    timeline.append((t,t+d,e))
    t+=d
END=t+3.2

# Typography
FONT="/usr/share/fonts/truetype/dejavu/"
def font(size,bold=False,mono=False):
    f="DejaVuSansMono" if mono else "DejaVuSans"
    try: return ImageFont.truetype(FONT+f+("-Bold" if bold else "")+".ttf",size)
    except OSError: return ImageFont.load_default()
f22=font(22); f24=font(24); f26=font(26); f29=font(29); f32=font(32); f32b=font(32,True)
f42=font(42,True); f50=font(50,True); f68=font(68,True)
fcode=font(30,mono=True); fnum=font(23,mono=True)
white="#eef6ff"; muted="#8ca2bd"; cyan="#77d9ff"; gold="#ffca70"; green="#7cf3c3"
def rr(d,box,fill,outline=None,r=22,width=1): d.rounded_rectangle(box,r,fill,outline,width)
def txt(d,xy,s,f,fill=white,anchor=None): d.text(xy,s,font=f,fill=fill,anchor=anchor)
def lerp(a,b,t): return np.asarray(a)*(1-t)+np.asarray(b)*t

# Cinematic canvas: a softly lit, engineered 3D loss landscape.
Y,X=np.mgrid[0:H,0:W]
v=np.exp(-(((X-520)/850)**2+((Y-500)/760)**2))
bg=np.zeros((H,W,3),dtype=np.uint8)
for k,(a,b) in enumerate([(7,14),(13,30),(24,46)]): bg[:,:,k]=a+b*v
base=Image.fromarray(bg); d=ImageDraw.Draw(base)
txt(d,(53,40),"AI  /  MACHINE LEARNING",f26,cyan)
txt(d,(53,87),"Gradient descent",f68)
txt(d,(56,174),"How AI learns by reducing loss",f32,muted)
rr(d,(50,239,1030,1003),"#0a1424","#29445f",r=30,width=2)
txt(d,(80,266),"LOSS LANDSCAPE",f26,cyan)
txt(d,(1000,268),"J(w) = ½w₁² + w₂²",f26,white,anchor="ra")
# Surface projects with genuine height proportional to loss.
# View from above to reveal the bowl and its minimum.
def project(x,y,z):
    u=.83*x+.557*y
    v=.557*x-.83*y
    return np.array([540+83*u, 730+49*v-13*z])
def depth(x,y): return .557*x-.83*y
def P(w,raise_z=0): return tuple(project(w[0],w[1],cost(w)+raise_z))
# Flat plane with subtle grid.
for k in np.linspace(-3.8,3.8,15):
    d.line([tuple(project(k,-3.35,-.22)),tuple(project(k,3.35,-.22))],fill="#1b3144",width=1)
for k in np.linspace(-3.35,3.35,13):
    d.line([tuple(project(-3.8,k,-.22)),tuple(project(3.8,k,-.22))],fill="#1b3144",width=1)
xs=np.linspace(-3.8,3.8,56); ys=np.linspace(-3.35,3.35,54)
cells=[]
for i in range(len(xs)-1):
    for j in range(len(ys)-1):
        x,y=(xs[i]+xs[i+1])/2,(ys[j]+ys[j+1])/2
        cells.append((depth(x,y),i,j,x,y))
cells.sort()
# Draw the surface from distant faces to foreground faces.
for _,i,j,x,y in cells:
    z=cost([x,y]); norm=np.array([-x,-2*y,4.1]); norm/=np.linalg.norm(norm)
    sun=np.array([-.55,-.3,.78]); light=max(0,float(np.dot(norm,sun)))
    f=min(1,z/17.5)
    col=lerp([10,142,167],[185,81,38],f**.72)
    col=tuple(np.uint8(np.clip(col*(.76+.53*light)+np.array([6,12,18]),0,255)))
    pts=[tuple(project(a,b,cost([a,b]))) for a,b in [(xs[i],ys[j]),(xs[i+1],ys[j]),(xs[i+1],ys[j+1]),(xs[i],ys[j+1])]]
    d.polygon(pts,fill=col)
    if i%4==0:
        d.line([pts[0],pts[3]],fill=tuple(min(255,int(c*1.28+17)) for c in col),width=1)
    if j%4==0: d.line([pts[0],pts[1]],fill=tuple(min(255,int(c*1.28+17)) for c in col),width=1)
# Contour lines overlay at constant loss.
for level in [.5,1.5,3,5,8,11,15]:
    coords=[]
    for a in np.linspace(0,2*math.pi,240):
        x=math.sqrt(2*level)*math.cos(a); y=math.sqrt(level)*math.sin(a)
        if abs(x)<=3.8 and abs(y)<=3.35: coords.append(tuple(project(x,y,level+.045)))
        else:
            if len(coords)>1: d.line(coords,fill="#6c99a6",width=1)
            coords=[]
    if len(coords)>1: d.line(coords,fill="#6c99a6",width=1)
# Min marker & labeling.
cx,cy=P([0,0],.08)
d.ellipse((cx-12,cy-12,cx+12,cy+12),outline=green,width=3)
d.ellipse((cx-4,cy-4,cx+4,cy+4),fill=green)
d.line([(cx-14,cy+11),(cx-73,cy+58),(cx-162,cy+58)],fill=green,width=2)
txt(d,(cx-168,cy+58),"MINIMUM",f22,green,anchor="rm")
txt(d,(83,902),"w₁, w₂ = model parameters",f26,muted)
txt(d,(83,943),"Height = model loss (toy example)",f26,muted)
# Metric panel
rr(d,(50,1023,1030,1277),"#0c192a","#29445f",r=24,width=2)
txt(d,(78,1044),"TRAINING PROGRESS",f26,cyan)
txt(d,(78,1090),"ITERATION",f22,muted)
txt(d,(256,1090),"LOSS",f22,muted)
txt(d,(460,1090),"PARAMETERS  (w₁, w₂)",f22,muted)
# Chart coordinates are real sampled values.
chart=(92,1192,992,1240)
d.line([(chart[0],chart[3]),(chart[2],chart[3])],fill="#29445f",width=2)
d.line([(chart[0],chart[1]),(chart[2],chart[1])],fill="#29445f",width=1)
# Code panel.
rr(d,(50,1297,1030,1843),"#0b1422","#29445f",r=24,width=2)
txt(d,(78,1320),"PYTHON  /  LIVE EXECUTION",f26,cyan)
txt(d,(1003,1320),"● TRACE",f24,green,anchor="ra")
d.line([(78,1365),(1002,1365)],fill="#29445f",width=2)
code_y=1383; row=41
lines=PROGRAM.splitlines()
# The status strip is intentionally large enough to read on a phone.
rr(d,(72,1766,1008,1822),"#132b3d",r=14)
txt(d,(54,1872),"Gradient descent:  w ← w − η∇J(w)",f29,muted)
txt(d,(1025,1872),"AI",f29,cyan,anchor="ra")

labels={
1:"Load NumPy for vector math.",
2:"Define the function that measures error.",
3:"Calculate the loss at the new position.",
4:"Set the starting model parameters.",
5:"Set the learning rate (step size).",
6:"Repeat: make ten optimization steps.",
7:"Compute the gradient: steepest uphill.",
8:"Subtract the gradient: move downhill.",
9:"Evaluate the updated model parameters."
}
def arrow(draw,a,b,color,width=4):
    a=np.array(a); b=np.array(b); delta=b-a; n=np.linalg.norm(delta)
    if n<4:return
    v=delta/n; perp=np.array([-v[1],v[0]])
    draw.line([tuple(a),tuple(b-v*13)],fill=color,width=width)
    draw.polygon([tuple(b),tuple(b-v*19+perp*9),tuple(b-v*19-perp*9)],fill=color)

def frame_at(sec):
    idx=next((i for i,(_,end,_) in enumerate(timeline) if sec<end),len(timeline)-1)
    start,end,e=timeline[idx]; done=sec>=t
    line=e["line"]; w=e["w"].copy()
    if done: w=path[-1].copy()
    elif line==8:
        u=np.clip((sec-start)/(end-start),0,1); u=u*u*(3-2*u)
        w=w-.25*e["grad"]*u
    # Determine completed points from genuine traced state.
    completed=sum(1 for j in range(idx+1) if events[j]["line"]==9)
    if done: completed=10
    im=base.copy(); dr=ImageDraw.Draw(im)
    # The trail is drawn as a luminous overlay so its route is always legible.
    points=[P(p,.11) for p in path[:completed+1]]
    cur=P(w,.12)
    if not np.allclose(points[-1],cur):points.append(cur)
    if len(points)>1:
        dr.line(points,fill="#814e25",width=14,joint="curve")
        dr.line(points,fill=gold,width=5,joint="curve")
    for a,b in points[:-1]:
        dr.ellipse((a-4,b-4,a+4,b+4),fill="#ffe7b0")
    # Gradient direction demonstrated before the update; arrow is the actual next update.
    if not done and line==7:
        a=P(w,.3); b=P(w-.25*np.array([w[0],2*w[1]]),.3)
        arrow(dr,a,b,green,6)
    # Soft halo around the active point.
    x,y=cur
    glow=Image.new("RGBA",(88,88)); gd=ImageDraw.Draw(glow)
    gd.ellipse((17,17,71,71),fill=(255,153,52,115))
    glow=glow.filter(ImageFilter.GaussianBlur(13))
    im.paste(glow,(int(x)-44,int(y)-44),glow)
    dr=ImageDraw.Draw(im)
    dr.ellipse((x-15,y-15,x+15,y+15),fill="#d0842b",outline="#fff4cf",width=3)
    dr.ellipse((x-9,y-9,x+9,y+9),fill="#fff0bc")
    dr.ellipse((x-7,y-10,x-1,y-4),fill="white")
    # Current state label in upper-left; avoids crossing surface geometry.
    rr(dr,(77,316,370,363),"#111f32","#52677d",r=13)
    txt(dr,(93,326),"CONVERGED" if done else ("DOWNHILL UPDATE" if line==8 else "CURRENT POSITION"),f22,green if done else gold)
    actual=cost(w)
    txt(dr,(78,1118),f"{completed:02d} / 10",f42,white)
    txt(dr,(256,1118),f"{actual:0.4f}",f42,gold)
    txt(dr,(460,1120),f"({w[0]:+.3f}, {w[1]:+.3f})",f32b,white)
    # Actual loss history. Chart y scale starts at original loss.
    vals=[cost(p) for p in path[:completed+1]]
    plot=[(chart[0]+i*(chart[2]-chart[0])/10, chart[3]-(v/cost(path[0]))*(chart[3]-chart[1])) for i,v in enumerate(vals)]
    if len(plot)>1: dr.line(plot,fill=green,width=4,joint="curve")
    for x,y in plot: dr.ellipse((x-4,y-4,x+4,y+4),fill=green)
    # Highlight each executed line, including nested loss() calls.
    for i,s in enumerate(lines,1):
        y=code_y+(i-1)*row
        active=(i==line and not done)
        if active:
            rr(dr,(71,y-3,1008,y+37),"#203e4a",r=9)
            dr.rectangle((72,y+2,77,y+33),fill=green)
        txt(dr,(88,y+4),str(i).rjust(2),fnum,green if active else "#657a94")
        color=white if active else ("#8fcbfd" if s.strip().startswith(("def","for","import","return")) else "#afc4d8")
        txt(dr,(146,y),s,fcode,color)
    msg="Loss reduced by {:.2f}% — near the minimum.".format(100*(1-cost(w)/cost(path[0]))) if done else labels[line]
    txt(dr,(93,1779),msg,f26,green if done else white)
    return im

if __name__=="__main__":
    if "--preview" in sys.argv:
        for sec in [0,4,8,15,END-1]:
            frame_at(sec).save(OUT.with_name(f"preview_{sec:.1f}.png"))
        print("Duration",END)
    else:
        args=["ffmpeg","-y","-hide_banner","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","-","-c:v","libx264","-preset","fast","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(OUT)]
        with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
            for i in range(math.ceil(END*FPS)):
                proc.stdin.write(frame_at(i/FPS).tobytes())
            proc.stdin.close()
            if proc.wait():raise RuntimeError("FFmpeg failed")
        print(f"Saved {OUT} ({END:.1f}s)")
