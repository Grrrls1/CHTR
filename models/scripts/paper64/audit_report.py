from stats import *
p=PUB/'P1'
s=pd.read_csv(p/'summary.csv')
f,ax=plt.subplots(figsize=(8,3.7),layout='constrained')
ax.barh(['Train','Development','Test / job 877','Filtered','Legacy (overlap)'],s.n,color=[navy,teal,rust,'#698797','#8196aa'])
for i,x in enumerate(s.n):ax.text(x+500,i,f'{x:,}',va='center')
ax.set_xlim(0,65500);ax.invert_yaxis();ax.set_title('P1   /   Previously exposed BOOK pools   ·   no independent set',loc='left',weight='bold')
ax.set_xlabel('Images   /   pools overlap, do not sum')
figsave(f,p)
table(p,s,['pool','n','classes','overlap483','eligible'],['Pool','Images','Classes','Old 483','Eligible'])
p=PUB/'P5'
d=pd.read_csv(p/'summary.csv')
fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
d['cell']=d.group+' / '+d.band
d.pivot(index='cell',columns='phase',values='n')[['main','pilot']].plot.barh(stacked=True,color=[navy,teal],ax=ax)
ax.set_title('P5   /   Blinded audit allocation   ·   annotation pending',weight='bold',loc='left')
ax.set(xlabel='Assigned images (not human results)',ylabel='Stroke count / overlap');ax.legend(loc='lower right',bbox_to_anchor=(1.26,0))
figsave(fig,p)
table(p,d.pivot(index='cell',columns='phase',values='n').reset_index(),['cell','pilot','main'],['Stratum','Pilot','Main'])
