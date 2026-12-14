from common import *
from collections import defaultdict
import itertools
def main():
    folder=PUB/'P1'
    d=pd.read_csv(OUT/'P1/source_index.csv',dtype={'phash':str}).dropna(subset=['phash'])
    pairs=set()
    for k,df in d.groupby('phash'):
        if len(df)>1:
            pairs.update(tuple(sorted(p)) for p in itertools.combinations(df.sample_id,2))
    for ch,df in d.groupby('char'):
        if len(df)<2:continue
        for (s,p),(t,q) in itertools.combinations(zip(df.sample_id,[int(x,16) for x in df.phash]),2):
            if (p^q).bit_count()<=4:pairs.add(tuple(sorted((s,t))))
    print('pairs',len(pairs))
    d=d.set_index('sample_id')
    exp=g.Experiment(g.RUN,gpu=False)
    cat=exp.catalog('BOOK')
    imgs={}
    def get(s):
        if s not in imgs:imgs[s]=fg(cat.character_assets(s)[0])
        return imgs[s]
    rows=[]
    for s,t in sorted(pairs):
        a,b=d.loc[s],d.loc[t]
        rows.append(dict(id1=s,id2=t,pool1=a.pool,pool2=b.pool,phash_distance=(int(a.phash,16)^int(b.phash,16)).bit_count(),
            exact=bool(a.image==b.image or a.origin==b.origin),foreground_iou=c.iou(get(s),get(t))))
    savecsv(folder/'near_pairs.csv',rows)
    print(pd.DataFrame(rows).query('pool1 != pool2').describe().to_string())
    savecsv(folder/'classes.csv',d.groupby(['pool','char']).size().reset_index(name='images'))
    exp.close()
if __name__=='__main__':main()
