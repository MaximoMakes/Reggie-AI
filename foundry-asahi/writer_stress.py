"""Separately authored synthetic public examples. Frozen after training. Never feed to fit()."""
import json,sys
import core as c
def examples():
    items=[]
    def add(skill,a,b=None):
        if b is None:b=(a[0][::-1],a[1],a[2])
        pair=len(items)//2
        for lines,q,t in (a,b):items.append(dict(evidence=lines,question=q,target=t,pair=pair,skill=skill))
    add('precision',(['Bryn: +008.040 L.','Pat: +080.400 L.'],'What did Bryn record?','Bryn recorded +008.040 L.'))
    add('precision',(['Marie reported -0.003 mA.','Nora reported 0.003 mA.'],'Which value belongs to Marie?','Marie recorded -0.003 mA.'),
        (['Marie reported +0.003 mA.','Nora reported 0.003 mA.'],'Which value belongs to Marie?','Marie recorded +0.003 mA.'))
    add('precision',(['Carla sent in 0.000001 mol.','Jill sent in -33 mol.'],'Read Carla’s number, please.','Carla recorded 0.000001 mol.'))
    add('precision',(['Under Dax the sheet says 7314.00 Hz.','Under Dale the sheet says 73.14 Hz.'],'Dax, please.','Dax recorded 7314.00 Hz.'))
    data=['Marin: -19.4 Pa.','Marina: +19.4 Pa.']
    add('names',(data,'Which value is Marin’s?','Marin recorded -19.4 Pa.'),(data,'Which value is Marina’s?','Marina recorded +19.4 Pa.'))
    data=['The east sensor belongs to Ana. It showed 1.5 mm.','The west sensor belongs to Anais. It showed 1.6 mm.']
    add('names',(data,'Can I have the value for Anais?','Anais recorded 1.6 mm.'),(data,'Can I have the value for Ana?','Ana recorded 1.5 mm.'))
    data=['Liam Park: +23.9 kPa.','Liam Reed: +22.0 kPa.']
    add('names',(data,'Which reading was from Liam Park?','Liam Park recorded +23.9 kPa.'),(data,'Which reading was from Liam Reed?','Liam Reed recorded +22.0 kPa.'))
    data=['Tess: +0.4 g.','Tessa: -0.4 g.']
    add('names',(data,'Get the entry for Tess.','Tess recorded +0.4 g.'),(data,'Get the entry for Tyler.','Unknown.'))
    add('units',(['Ali reported 6.25 m/s.','Ken reported 8.5 m/s.'],'How fast was the sample measured by Ken?','Ken recorded 8.5 m/s.'))
    add('units',(['Sam: 93.5 °C.','Lu: 91.5 °C.'],'What temperature did Sam record?','Sam recorded 93.5 °C.'))
    add('units',(['Ivy listed +20.7 µA.','Dan listed +20.7 mA.'],'Give the reading for Ivy.','Ivy recorded +20.7 µA.'))
    add('units',(['Ali entered 1.063 kg/m³.','Ian entered 5.244 kg/m³.'],'What did Ian record?','Ian recorded 5.244 kg/m³.'))
    add('updates',(['Nara recorded 15.50 mm.','Nara corrected that reading to 12.50 mm.'],'What is the current reading for Nara?','Nara recorded 12.50 mm.'))
    data=['Kian confirmed 19.2 g.','The proposed change to 19.4 g was rejected.']
    add('updates',(data,'What stands for Kian?','Kian recorded 19.2 g.'),([data[0],'The proposed change to 19.4 g was accepted.'],'What stands for Kian?','Kian recorded 19.4 g.'))
    add('updates',(['Ava: 13.50 N.','Ava: 17.00 N.'],'Which single reading is supported for Ava?','Unknown.'))
    data=['Jude reported 84.0 kW.','Jude reported 84.0 kW.']
    add('updates',(data,'Which value did Jude report?','Jude recorded 84.0 kW.'),([data[0],'Jude reported 48.0 kW.'],'Which value did Jude report?','Unknown.'))
    return items
def unit_cases():
    # New paired prompts written before evaluating the compound segmentation.
    measures=['km/h','ft/s','W/m²','m/s²','N·m','kJ/mol','°F','rad/s','A/m','µg/L','m^2','kg/m^3']
    out=[]
    for i,unit in enumerate(measures):
        facts=[f'Janine recorded -7.{i:02d} {unit}.',f'Basil recorded +9.{11-i:02d} {unit}.']
        if i%2:facts.reverse()
        for name,value in [('Janine',f'-7.{i:02d}'),('Basil',f'+9.{11-i:02d}')]:
            out.append(dict(evidence=facts,question='What did '+name+' record?',target=f'{name} recorded {value} {unit}.',skill='unit transfer',pair=i))
    return out
def main():
    import writer,torch
    torch.set_num_threads(2);data=examples()
    folder=c.ROOT/'writers';report=c.read(folder/'results.json')
    suites={}
    for name,data in [('stress',examples()),('units',unit_cases())]:
        results={}
        for key,stats in report['results'].items():
            src=folder/(key+'.reggie')
            c.check(c.digest(src)==stats['sha256'],'Weights changed')
            m=writer.load_model(src)
            out=writer.generate(m,data)
            new=writer.generate(m,data,True)
            scores=writer.score(data,out);compound=writer.score(data,new)
            results[key]=dict(scores=scores,raw=out,new=new,compound=compound)
            print(name,key,scores['pairs'],compound['pairs'],compound['total'],flush=True)
        suites[name]=dict(cases=data,results=results)
    c.atomic(folder/'stress.json',suites)
if __name__=='__main__':main()
