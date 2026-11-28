"""Figure 1: overview of the EquiWarn framework."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family":["Times New Roman","Liberation Serif","DejaVu Serif"],"font.size":10})
W,H=8.2/2.54,10.2/2.54
fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,82); ax.set_ylim(0,102); ax.axis("off")
def box(x,y,w,h,txt,fc="#FFFFFF",ec="#333333",bold=False,fs=10):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=1.5",fc=fc,ec=ec,lw=0.8))
    ax.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=fs,fontweight="bold" if bold else "normal",linespacing=1.15)
def arrow(x1,y1,x2,y2):
    ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",lw=0.8,color="#333333",mutation_scale=8))
grey="#EEF2F6"; blue="#DCE8F5"; green="#E3F1E3"; amber="#FBEFD9"
box(4,88,74,11,"OULAD records before day 7t\n(students still enrolled at week t)",grey)
arrow(41,88,41,84.5)
box(4,72,74,12,"Leakage-free features: activity volume,\nregularity, trend, assessments, history",grey)
arrow(41,72,41,68.5)
box(4,58,74,10.5,"Base classifier per horizon t\n(trained on 2013 presentations)",blue)
arrow(41,58,41,54.5)
box(4,40,74,14.5,"Calibration on 2014 (half of students)\nMondrian quantiles per group and class\n(disability, gender, IMD, age)",blue,bold=False)
arrow(22,40,22,34.5); arrow(60,40,60,34.5)
box(2,13,39,21.5,"Prediction set\n{at risk}: decide\n{not at risk}: decide\nboth: uncertain,\nre-examine at t+2",green)
box(43,13,37,21.5,"Guaranteed alerts\nflag if score above\nthe LTT threshold;\nfalse-alert rate\nbounded by α",amber)
ax.text(41,5,"Demographic attributes are used only for\ncalibration and audit, never as model inputs",ha="center",va="center",fontsize=10,style="italic")
fig.savefig("figures/fig1_framework.png",dpi=400)
print("ok")
