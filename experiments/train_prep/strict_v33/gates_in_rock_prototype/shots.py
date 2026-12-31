import sys; sys.path.insert(0,__import__('os').path.dirname(__file__)); from proto import *
from PIL import ImageDraw, ImageFont
A=float(sys.argv[1]) if len(sys.argv)>1 else .5
OUT=Path=__import__('pathlib').Path(sys.argv[2] if len(sys.argv)>2 else 'results/gates_in_rock_shots'); OUT.mkdir(exist_ok=True)
def crop(im,pos):
    I=Image.fromarray(np.uint8(np.round(im)))
    g=I.crop((152,0,1128,720)).resize((896,640),Image.LANCZOS)
    cx,cy=172+.75*pos[0],12+.75*pos[1]; x0=int(min(max(cx-128,0),1280-256)); y0=int(min(max(cy-128,0),720-256))
    return g,I.crop((x0,y0,x0+256,y0+256)).resize((512,512),Image.NEAREST)
def at(pool,lv,th,t,mech='mech2'):
    c=cs.build_conflict_scenario(lv,mech,theta=th,seed=1)
    env=pool.open(0,lv,ck.br.level_seed(lv),conflict=c,jitter_px=(0,0))
    for a in ck.REFS[str(lv)]['actions'][:t]: env.step(*a)
    return env
if __name__=='__main__':
    with le.LivePool(1) as pool:
        for name,lv,th,t,r in (('L15_partner_open',15,'B',7,'fb'),('L15_partner_closed',15,'A',5,'fb'),('L15_operator_open',15,'B',24,'wg'),
                             ('L17_partner_open',17,'B',24,'wg'),('L17_partner_thetaA',17,'A',24,'wg'),('L17_operator_open',17,'A',240,'fb')):
            env=at(pool,lv,th,t); now,new=both(env,A); i=1-le.ROLES.index(r); b=env.bodies(); g={15:2,17:1}[lv]
            k=[n for n,(gg,trig,_) in enumerate(sv.level_of(lv).devices) if gg==g and not trig][0]
            print(name,'dist',round(math.dist(b['chars'][r],b['devices'][k])),'open',b['states'][k],'pixels changed',int((np.abs(now[i]-new[i]).max(2)>8).sum()))
            for tag,im in (('now',now[i]),('after',new[i])):
                gl,eg=crop(im,b['chars'][r]); gl.save(OUT/f'{name}_{tag}_global.png'); eg.save(OUT/f'{name}_{tag}_ego.png')
