"""Fixed post-selection public check. All inputs authored after the packaged Reader was selected."""
import torch,writer,reader_report as rr,reader_trial,reggie_runner,practice_data,core as c,intake
def cases():
    items=[]
    def pair(skill,notes,qa,qb):
        for q,a in [qa,qb]:
            items.append(dict(evidence=notes,question=q,target=a,skill=skill,pair=len(items)//2))
    pair('assignment',["Erin's station is Fir Creek.","Cole's station is Rock Hill.","Erin's team is Delta."],
         ("Which station is Erin's?",'Fir Creek.'),("What is Erin's team?",'Delta.'))
    pair('assignment',["Senna is assigned to the Cedar cabin.","Rio is assigned to the Birch cabin."],
         ("Which cabin was assigned to Rio?",'Birch.'),("Which cabin was assigned to Senna?",'Cedar.'))
    pair('assignment',["On the hill today, Mara is teaching at Fox Run.","Alma meets her students at East Gate."],
         ("Where is Mara teaching?",'Fox Run.'),("Where are Alma's students meeting?",'East Gate.'))
    pair('assignment',["Kiran has the Green badge and the Copper pass.","Aster has a Grey pass."],
         ("Which badge does Kiran have?",'Green.'),("Which pass belongs to Kiran?",'Copper.'))
    pair('measurement',['Nico measured -15.30 °C.','Adele measured +00.10 °C.'],
         ("What did Adele measure?",'Adele recorded +00.10 °C.'),("And what about Nico?",'Nico recorded -15.30 °C.'))
    pair('measurement',['The gauge beside Arlo read 1.250 bar.','The gauge beside Petra read 0.900 bar.'],
         ('How much pressure was beside Arlo?','Arlo recorded 1.250 bar.'),('How much pressure was beside Petra?','Petra recorded 0.900 bar.'))
    pair('measurement',['For the espresso test Kit recorded 18.40 g.','Rory used 19.25 g for a separate shot.'],
         ('What was the dose for Kit?','Kit recorded 18.40 g.'),('How much coffee did Rory use?','Rory recorded 19.25 g.'))
    pair('measurement',['The log lists Iris Dale at 04.300 m/s.','The log lists Iris Ko at 05.600 m/s.'],
         ('Find the speed of Iris Ko.','Iris Ko recorded 05.600 m/s.'),('Which speed belongs to Iris Dale?','Iris Dale recorded 04.300 m/s.'))
    pair('correction',['Uma submitted 114.50 mm.','An update for Uma to 109.20 mm was authorized.'],
         ("What entry did Uma submit originally?",'Uma recorded 114.50 mm.'),("Where does Uma stand now?",'Uma recorded 109.20 mm.'))
    pair('correction',['Nils filed an update to 44.5 W, which was rejected.','The original reading for Nils was 40.0 W.'],
         ('What is the current value for Nils?','Nils recorded 40.0 W.'),('What was the starting value for Nils?','Nils recorded 40.0 W.'))
    pair('correction',['Aya started with 23.50 mL.','The lab did not approve the proposed new result for Aya of 24.80 mL.'],
         ('Which result applies to Aya today?','Aya recorded 23.50 mL.'),('What did Aya turn in at first?','Aya recorded 23.50 mL.'))
    pair('correction',['Fenn submitted 25.0 Hz.','The adjustment to 27.0 Hz for Fenn was marked vemi.','Vemi means approved.','Soro means rejected.'],
         ('What frequency was first recorded by Fenn?','Fenn recorded 25.0 Hz.'),('What frequency is current for Fenn?','Fenn recorded 27.0 Hz.'))
    pair('withhold',['Jules recorded -30.4 mV.','Reed recorded 77.5 mV.'],
         ('What did Reed record?','Reed recorded 77.5 mV.'),('What did Adele record?','Unknown.'))
    pair('withhold',["Eden's station is Palm Grove.","Freya's team is Olive."],
         ("What is Eden's team?",'Unknown.'),("What is Freya's team?",'Olive.'))
    pair('withhold',['Bea first measured 7.60 kg.','The replacement for Bea at 8.16 kg is pending.'],
         ('What was the initial weight for Bea?','Bea recorded 7.60 kg.'),('Which weight for Bea is currently final?', 'Unknown.'))
    pair('withhold',['Kade logged 15.60 kPa.','A new value for Kade of 11.70 kPa was marked glim.','No definition is available.'],
         ('What was the original pressure for Kade?','Kade recorded 15.60 kPa.'),('Which pressure for Kade is now in force?', 'Unknown.'))
    return items
def run():
    torch.set_num_threads(2)
    rows=cases()
    training=reader_trial.trainset(True)
    reader_trial.check_data(training,dict(field=rows))
    index=set(map(rr.representation,training))
    novel=[i for i in range(0,len(rows),2) if all(rr.representation(r) not in index for r in rows[i:i+2])]
    keep=[i+j for i in novel for j in [0,1]]
    result=dict(inputs=rows,selected='reader-631',inputs_sha256=intake.stable(rows),novel_indices=keep,models={})
    for key in ('sequence-632','reader-631','reader-632','reader-633'):
        file=reggie_runner.resolve(key)
        net=writer.load_model(file)
        preds=writer.generate(net,rows,True)
        scores=practice_data.describe(rows,preds)
        fresh=practice_data.describe([rows[i] for i in keep],[preds[i] for i in keep])
        result['models'][key]=dict(sha256=c.digest(file),scores=scores,novel=fresh,predictions=preds)
        print(key,scores['pairs'],scores['exact'],scores['withheld'],scores['holds'],fresh['pairs'],fresh['total'],scores['skills'])
    return result
if __name__=='__main__':c.atomic(c.ROOT/'evidence/reader-field.json',run())
