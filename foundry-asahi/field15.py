"""New public field checks written after w64-633, extended mix, was chosen."""
def questions():
    rows=[]
    def pair(label,notes,x,y):
        for q,a in [x,y]:rows.append(dict(pair=len(rows)//2,evidence=notes,question=q,target=a,skill=label))
    pair('same line',['Sana carries a Plum key and a Crimson tag.','Ollie carries a Black tag.'],
         ('What tag does Sana carry?','Crimson.'),('What key does Sana carry?','Plum.'))
    pair('same line',['Malik wore a Grey vest plus a Maroon cap.'],
         ('Tell me which vest Malik wore.','Grey.'),('Which cap was Malik wearing?','Maroon.'))
    pair('same line',["The hut for Piper is Wolf Den and the trail for Piper is Owl Ridge."],
         ("Which trail is Piper on?",'Owl Ridge.'),("What is Piper's hut?",'Wolf Den.'))
    pair('same line',['Owen got a Navy helmet, a Coral board and a Sand jacket.'],
         ('Which board did Owen get?','Coral.'),('What color is the helmet for Owen?','Navy.'))
    pair('same line',['Ilya chose a Copper bell and a Violet sash and a Teal ticket.'],
         ('Find the ticket for Ilya.','Teal.'),('Find the sash for Ilya.','Violet.'))
    pair('two owners',['For lunch, Imani ordered Risotto while Simone ordered Noodles.'],
         ('What did Imani order?','Risotto.'),('What did Simone order?','Noodles.'))
    pair('two owners',['Zephyr is the patrol for Whitney, but Drew is with Orion.'],
         ("Name Whitney's patrol.",'Zephyr.'),('Which patrol is Drew with?','Orion.'))
    pair('two owners',['Tess recorded -008.90 V and Isobel measured +4.10 V.'],
         ('Which reading did Isobel get?','Isobel recorded +4.10 V.'),('Which reading did Tess get?','Tess recorded -008.90 V.'))
    pair('two owners',['Rio chose Oak for the frame whereas Dana picked Maple for the frame.'],
         ('What kind of frame did Rio pick?','Oak.'),('Which frame did Dana choose?','Maple.'))
    pair('two owners',['Celine finished in 57.340 s; Nima finished in 55.600 s.','Bill did not finish.'],
         ("What was Nima's time?",'Nima recorded 55.600 s.'),("What was Celine's time?",'Celine recorded 57.340 s.'))
    pair('unsupported',['June wears the Amber pin and the Bronze badge.','Enzo has the Indigo patch.'],
         ('Which patch is assigned to June?','Unknown.'),('What is the pin for June?','Amber.'))
    pair('unsupported',['Julio took the Willow bus and the Meadow ferry.'],
         ('Which bus did Julio take?','Willow.'),('Which bus did Raven take?','Unknown.'))
    pair('unsupported',['Min logged 0.900 mW while Saul logged 0.500 mW.'],
         ('What power did Antje log?','Unknown.'),('What power did Saul log?','Saul recorded 0.500 mW.'))
    pair('unsupported',['The form gives Albert a Gold card.','A second form shows Albert with a Silver card.','Jean has the Black card.'],
         ("What is Jean's card?",'Black.'),('Which card belongs to Albert?','Unknown.'))
    pair('unsupported',['Zev has a Rose belt.','Zev has a White hat.','Rene has a Silver scarf.'],
         ('Which scarf belongs to Zev?','Unknown.'),('Which hat belongs to Zev?','White.'))
    pair('everyday language',['Reese reported 3.004 kg at check-in.','They signed off on the change to 4.200 kg for Reese.'],
         ('Where did Reese start?','Reese recorded 3.004 kg.'),('What is the final result for Reese?','Reese recorded 4.200 kg.'))
    pair('everyday language',['Kelly was on 0.210 W.','The change to 0.770 W for Kelly got the thumbs down.'],
         ('What was the initial power for Kelly?','Kelly recorded 0.210 W.'),('What is the power for Kelly today?','Kelly recorded 0.210 W.'))
    pair('everyday language',['The meter for Evie showed 14.4 Hz.','The 16.0 Hz proposal for Evie was not accepted.'],
         ('What number is current for Evie?','Evie recorded 14.4 Hz.'),('What number was first listed for Evie?','Evie recorded 14.4 Hz.'))
    pair('everyday language',['Matteo measured 01.70 kPa.','Reviewers marked the revision for Matteo to 3.42 kPa as dova.','On this form dova means approved.'],
         ("What's the current value for Matteo?",'Matteo recorded 3.42 kPa.'),("What's the original value for Matteo?",'Matteo recorded 01.70 kPa.'))
    pair('everyday language',['The old log showed 80.00 kg for Kim.','After review the change to 82.00 kg for Kim was accepted.'],
         ('What is on file for Kim now?','Kim recorded 82.00 kg.'),('What did Kim have before the change?','Kim recorded 80.00 kg.'))
    return rows
