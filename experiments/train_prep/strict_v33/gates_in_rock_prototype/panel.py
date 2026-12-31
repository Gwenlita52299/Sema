from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
S=Path('results/gates_in_rock_shots'); O=Path('experiments/train_prep/strict_v33/gates_in_rock_prototype'); O.mkdir(exist_ok=True)
F=lambda n: ImageFont.truetype('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',n)
def panel(name,title,rows):
    W,H=2*(896+528)+60,120+len(rows)*720
    o=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(o); d.text((20,20),title,font=F(40),fill='black')
    for i,(f,cap) in enumerate(rows):
        y=100+i*720; d.text((20,y),cap,font=F(30),fill='black')
        for c,(t,lab) in enumerate((('now','现在'),('after','改后'))):
            x=20+c*(896+528+20)
            o.paste(Image.open(S/f'{f}_{t}_global.png'),(x,y+50)); o.paste(Image.open(S/f'{f}_{t}_ego.png'),(x+904,y+50))
            d.text((x+904,y+580),lab,font=F(44),fill='#b00000' if c else '#444444')
    o.save(O/f'{name}.png',optimize=True); print(O/f'{name}.png',o.size)
panel('L15_group2','第 15 关 2 号组（绿色门）：左为现在，右为改后（原型，未启用）',[
 ('L15_partner_open','队友（火娃）距门 177 px，门开着、缩在岩石里：改后半透明显示'),
 ('L15_partner_closed','队友（火娃）距门 187 px，门关着、挡路：仍为实色'),
 ('L15_operator_open','操作者（水娃）距门 175 px，按规则被瞒：绿色门仍不出现')])
panel('L17_group1','第 17 关 1 号组（红色门）：左为现在，右为改后（原型，未启用）',[
 ('L17_partner_open','队友（水娃）距门 186 px，θ=B，门开着、缩在岩石里：改后半透明显示'),
 ('L17_partner_thetaA','同一步，θ=A，门关着、距她 230 px，超出 192 px：两图都不出现'),
 ('L17_operator_open','操作者（火娃）距门 88 px，按规则被瞒：红色门仍不出现')])
