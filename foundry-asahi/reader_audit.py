"""Small public hand-written stress test and per-seed comparison. Never used to train."""
import json
import core as c,writer,reggie,reader,practice_data,reader_data,practice,intake
def cases():
    result=[]
    def pair(skill,lines,q1,a1,q2,a2):
        for q,a in [(q1,a1),(q2,a2)]:
            result.append(dict(evidence=lines,question=q,target=a,skill=skill,pair=len(result)//2))
    pair('clock',['Otis first handed in -06.70 mV.','A revision from Otis of +14.990 mV was approved.','Lola supplied +8.31 mV.'],
         'What was the original sample from Otis?','Otis recorded -06.70 mV.','Which reading stands for Otis now?','Otis recorded +14.990 mV.')
    pair('clock',['They approved a change for Zara to 52.10 kN.','The form initially had 29.800 kN under Zara.'],
         'What did Zara report at the outset?','Zara recorded 29.800 kN.','Which value for Zara is current?','Zara recorded 52.10 kN.')
    pair('negation',['A replacement of 66.200 dB for Laurent was never confirmed.','Salma sent in 12.00 dB.','Laurent measured 48.50 dB.'],
         'Which figure stands for Laurent?','Laurent recorded 48.50 dB.','Which figure stands for Salma?','Salma recorded 12.00 dB.')
    pair('negation',['Aria Koch measured 78.90 cm.','Aria Koch requested 83.00 cm. Nobody approved it.','Percy York reported 8.90 cm.'],
         'What is the current reading from Aria Koch?','Aria Koch recorded 78.90 cm.','What was the first reading from Aria Koch?','Aria Koch recorded 78.90 cm.')
    pair('spans',["Corin's instrument is Clarinet.","Elva's instrument is Mandolin.","Corin's ensemble is Night Sky."],
         'Which instrument belongs to Corin?','Clarinet.','Which ensemble belongs to Corin?','Night Sky.')
    pair('spans',['Key pickup for Nila is at River Bend.','Key pickup for Hassan is at Elm Square.'],
         'Where is the key pickup for Hassan?','Elm Square.','Where is the key pickup for Nila?','River Bend.')
    pair('spans',['Cheese for Usha: Brie.','Fruit for Usha: Plum.','Cheese for Idris: Gouda.'],
         'What cheese was set aside for Usha?','Brie.','What fruit was set aside for Usha?','Plum.')
    pair('spans',['Oren is heading to the library.','Gabi is heading to the pool.'],
         'Where is Gabi heading?','pool.','Where is Oren heading?','library.')
    pair('unknown',['Luna reports 4.900 kg.','Two forms for Noel disagree.','One puts Noel at 3.20 kg.','Another puts Noel at 6.80 kg.'],
         'What single value is supported for Noel?','Unknown.','What did Tori report?','Unknown.')
    pair('unknown',["Ulrik's berth is Spruce.","Wren's berth is Maple."],
         "What is Ulrik's berth?",'Spruce.',"What is Ulrik's hometown?",'Unknown.')
    pair('unknown',['Cora asked to change the figure to 14.30 N and the status is pending.','Cora submitted 14.20 N.'],
         'What is the final figure for Cora?','Unknown.','What did Cora submit first?','Cora recorded 14.20 N.')
    pair('definition',['Pavo means approved.','Nemi means refused.','Matias sent 56.100 mL.','Matias requested 57.120 mL. Status Pavo.','Lydia sent 10.000 mL.','Lydia requested 70.000 mL. Status Nemi.'],
         'Give the latest figure for Matias.','Matias recorded 57.120 mL.','Give the latest figure for Lydia.','Lydia recorded 10.000 mL.')
    pair('definition',['The stamp Dovin stands for rejected.','Stamp Keet means accepted.','Jules supplied 3.80 MPa.','They marked the 9.35 MPa correction for Jules Dovin.','Marta supplied 3.70 MPa.','They marked the 8.45 MPa correction for Marta Keet.'],
         'What is the current value for Marta?','Marta recorded 8.45 MPa.','What is the current value for Jules?','Jules recorded 3.80 MPa.')
    pair('definition',['Olin: 5.40 kg.','Replacement for Olin: 7.20 kg. Result Zepa.','Zepa means accepted.'],
         'Which reading for Olin did we start with?','Olin recorded 5.40 kg.','Which reading for Olin is current?','Olin recorded 7.20 kg.')
    pair('new language',['An adjustment from Wilma to 25.0 ms got the green light.','The first reading under Wilma was 18.0 ms.'],
         'Which number now applies to Wilma?','Wilma recorded 25.0 ms.','What did Wilma initially submit?','Wilma recorded 18.0 ms.')
    pair('new language',['Basil entered 3.00 V.','The lab turned down the proposal for Basil to use 4.00 V.'],
         'What did Basil originally record?','Basil recorded 3.00 V.','What value is valid for Basil today?','Basil recorded 3.00 V.')
    return result
def run(home):
    import torch,reader_trial
    torch.set_num_threads(3)
    suites=reader_trial.sets()
    suites['manual']=cases()
    report=c.read(home/'report.json')
    training=reader_trial.trainset(report.get('varied',False))
    assert intake.stable(training)==report['inputs']
    reader_trial.check_data(training,suites)
    results={};raw={}
    for name in ['sequence-631','sequence-632','sequence-633']+list(report['arms']):
        old=name.startswith('sequence')
        path=(c.ROOT/'writers' if old else home)/(name+'.reggie')
        m=writer.load_model(path) if old else reader.load(reggie.Reader(path))
        results[name]={};raw[name]={}
        for k,rows in suites.items():
            outputs=writer.generate(m,rows,True) if old else reader.generate(m,rows)
            results[name][k]=practice_data.describe(rows,outputs)
            raw[name][k]=[(a['reply'],a['stop']) for a in outputs]
        print(name,[(k,r['pairs'],r['total']) for k,r in results[name].items()],flush=True)
    c.atomic(home/'audit.json',dict(results=results,arch=report,manual=intake.stable(cases())))
    c.atomic(home/'raw.json',dict(inputs=suites,outputs=raw))
if __name__=='__main__':
    import sys
    run(c.Path(sys.argv[1]))

