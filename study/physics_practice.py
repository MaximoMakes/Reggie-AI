from __future__ import annotations
"""Short offline physics drills graded with exact values and physical dimensions."""
from dataclasses import dataclass,replace
import re
from typed_formula import parse_qty, TRANSLATE, fmt, Qty
from temperature_interval import U as TEMPERATURE_UNIT, N as TEMPERATURE_NUMBER, K0, fnum, units

@dataclass(frozen=True)
class Problem:
    question:str
    key:Qty
    explanation:str
    hint:str|None=None
    explicit_unit:str|None=None
    temperature:bool=False

BANK={
 "waves":(
    Problem("A wave travels at 340 m/s and has a wavelength of 17 cm. What is its frequency?",parse_qty("2000 Hz"),
        "Convert 17 cm to 0.17 m. Then f = v/L = 340/0.17 = 2000 Hz (2 kHz)."),
    Problem("A wave travels at 320 m/s and has a frequency of 256 Hz. What is its wavelength?",parse_qty("5/4 m"),
        "Use L = v/f = 320/256 m = 5/4 m, or 1.25 m."),
 ),
 "circuits":(
    Problem("A 12 V source is connected across an 8 Ω resistor for 100 s. How much energy is dissipated?",parse_qty("1800 J"),
        "I = V/R = 1.5 A; P = VI = 18 W; E = Pt = 1800 J."),
    Problem("A 6 Ω resistor has a constant 12 V across it for 12 s. How much energy is dissipated?",parse_qty("288 J"),
        "I = 12/6 = 2 A; P = 12 × 2 = 24 W; E = 24 × 12 = 288 J."),
 ),
 "kinematics":(
    Problem("A cart starts from rest and accelerates at 2 m/s² for 3 s. Find its final velocity, taking the direction of acceleration as positive.",parse_qty("6 m/s"),
        "v = u + at = 0 + (2)(3) = 6 m/s."),
    Problem("A cart starts at 4 m/s and accelerates at 2 m/s² for 2 s. Find its displacement.",parse_qty("12 m"),
        "First find v = 4 + (2)(2) = 8 m/s. Then Δx = (4 + 8)/2 × 2 = 12 m."),
 ),
}
BANK["mixed circuits"]=(
    Problem("A 12 V ideal source powers a 2 Ω resistor in series with a parallel pair of 6 Ω and 3 Ω resistors. What current flows through the 6 Ω resistor?",parse_qty("1 A"),
        "The parallel pair is 2 Ω, so the total is 4 Ω. The battery supplies 3 A and the pair has 6 V across it. The 6 Ω branch carries 6/6 = 1 A.",
        "Reduce the parallel pair first. Use the total current to find the voltage across that pair, then use Ohm’s law for the 6 Ω branch."),
    Problem("An ideal 18 V source powers a 2 Ω resistor in series with a parallel pair of 4 Ω and 8 Ω resistors. The 4 Ω branch opens. What is the exact battery current now?",parse_qty("9/5 A"),
        "The open branch carries no current. The remaining 8 Ω branch is in series with 2 Ω, so I = 18/(2 + 8) = 9/5 A.",
        "Remove the disconnected branch from the current path. Find the resistance of what is still connected."),
    Problem("A 10 V ideal source drives two parallel paths. One path is two 5 Ω resistors in series, and the other is a single 10 Ω resistor. What is the total power?",parse_qty("20 W"),
        "Each path is 10 Ω and each receives 10 V. Each carries 1 A, so total current is 2 A and P = VI = 20 W.",
        "Reduce each path separately. In parallel both paths see the full supply voltage; add their currents before calculating power."),
)
BANK["collisions"]=(
    Problem("A 2 kg cart moves right at 5 m/s. It sticks to a 3 kg cart initially at rest. What is their common velocity? Take right as positive.",
        parse_qty("2 m/s"),"Before: p = (2)(5) + (3)(0) = 10 kg·m/s. After: both carts move together, so v = 10/5 = +2 m/s.",
        "Only the moving cart contributes to the initial momentum. After they stick, divide that momentum by both masses together."),
    Problem("A 1 kg cart moving right at 2 m/s sticks to a 3 kg cart moving left at 2 m/s. What is their common velocity? Take right as positive.",
        parse_qty("-1 m/s"),"The leftward velocity is negative. Net p = (1)(2) + (3)(−2) = −4 kg·m/s. Divide by 4 kg: −1 m/s (left).",
        "Use the stated positive direction to assign signs before adding momenta, then divide by the combined mass."),
    Problem("A 2 kg cart moving at 6 m/s joins a stationary 4 kg cart. Assume negligible external impulse. How much kinetic energy is lost?",
        parse_qty("24 J"),"Momentum gives v = (2)(6)/(2 + 4) = 2 m/s. Before: K = 36 J. After: K = 12 J. The loss is 24 J.",
        "Find the shared speed from momentum. Compare the initial moving cart’s kinetic energy with the kinetic energy of both carts at that new speed."),
)
BANK["rotation"]=(
    Problem("A flywheel has inertia 3 kg·m². It starts at +6 rad/s under a constant net torque of −6 N·m for 4 s. What is its final signed angular velocity?",
        parse_qty("-2 rad/s"),"Angular acceleration = −6/3 = −2 rad/s². Final angular velocity = 6 + (−2)(4) = −2 rad/s.",
        "Find signed angular acceleration from net torque divided by inertia, then add its change over four seconds to the starting angular velocity.","rad/s"),
    Problem("A disc begins at +4 rad/s and accelerates at −2 rad/s² for 3 s. It reverses. What total angle does it turn, counting both directions positively?",
        parse_qty("5 rad"),"It stops at 2 s. The first part turns +4 rad; the last 1 s turns −1 rad. Add their magnitudes: 5 rad, not the signed displacement of 3 rad.",
        "Split the interval at the instant the angular velocity is zero. Add the two angle magnitudes rather than their signed sum.","rad"),
    Problem("A wheel of inertia 2 kg·m² changes angular velocity from +4 rad/s to −2 rad/s. What signed net work was done?",
        parse_qty("-12 J"),"Net work = ΔK = ½(2)(−2)² − ½(2)(4)² = 4 − 16 = −12 J.",
        "Compare the final and initial rotational kinetic energies. Square both velocities, then subtract initial energy from final energy."),
)

BANK["standing waves"]=(
    Problem("An ideal 1.6 m string fixed at both ends has wave speed 64 m/s. What is the frequency of the second overtone?",
        parse_qty("60 Hz"), "The second overtone is harmonic 3. The fundamental is 64/(2 × 1.6) = 20 Hz, so f₃ = 60 Hz.",
        "Convert overtone number to harmonic number before multiplying the fundamental frequency."),
    Problem("A 0.9 m string fixed at both ends vibrates at 250 Hz with six total nodes, including both ends. What is the wave speed?",
        parse_qty("90 m/s"), "Six total nodes gives n = 5. Wavelength = 2(0.9)/5 = 0.36 m, so v = 250 × 0.36 = 90 m/s.",
        "There is one more total node than there are half-wavelengths along the string."),
    Problem("A 1.2 m string fixed at both ends with linear density 0.025 kg/m has successive resonances at 72 Hz and 96 Hz. Find its exact tension.",
        parse_qty("82.944 N"), "The spacing is f₁ = 24 Hz. Wave speed = 2(1.2)(24) = 57.6 m/s, so tension = μv² = 0.025 × 57.6² = 82.944 N.",
        "Use successive resonances to find the fundamental, then find wave speed before applying the string-speed relation."),
)

BANK["tabletop motion"]=(
    Problem("A lab ball rolls horizontally off a 0.45 m-high table at 3 m/s. Use g = 10 m/s². How far from the edge does it land?",parse_qty("0.9 m"),
        "Use the vertical drop first: t = √(2 × 0.45/10) = 0.30 s. Horizontally, x = vt = 3 × 0.30 = 0.90 m.",
        "The vertical fall determines the time. Multiply that time by the horizontal speed."),
    Problem("A marble rolls horizontally off a 1.25 m-high table and lands 0.8 m from the edge. Use g = 10 m/s². What was its launch speed?",parse_qty("1.6 m/s"),
        "Flight time is √(2 × 1.25/10) = 0.50 s. Divide the horizontal distance by time: 0.8/0.5 = 1.6 m/s.",
        "Find the time of fall from the vertical drop, then rearrange x = vt."),
    Problem("A lab ball leaves horizontally at 6 m/s and drops 3.2 m before landing. Use g = 10 m/s². What is its total impact speed?",parse_qty("10 m/s"),
        "Its downward component is √(2 × 10 × 3.2) = 8 m/s. Its horizontal component is still 6 m/s. The total speed is √(6² + 8²) = 10 m/s.",
        "Find the vertical component and combine the perpendicular components using the Pythagorean theorem."),
)

BANK["fluid pressure"]=(
    Problem("In a stationary water tank, density is 1000 kg/m³ and g is 10 m/s². An open surface is at 100 kPa absolute. What is the absolute pressure 1.8 m below the surface?",
        parse_qty("118 kPa"),"The gauge rise is 1000 × 10 × 1.8 = 18,000 Pa or 18 kPa. Add the 100 kPa absolute surface pressure: 118 kPa.",
        "First find the increase from depth. Then decide what to add for an absolute reading."),
    Problem("The outside of a horizontal patch in a water tank is exposed to the same pressure as the surface. The patch is 2 m below the surface and its area is 50 cm². Density is 1000 kg/m³ and g is 10 m/s². What is the magnitude of the net force?",
        parse_qty("100 N"),"The surface pressure cancels across the patch. The remaining pressure difference is 20,000 Pa. Since 50 cm² = 0.005 m², the net force magnitude is 100 N.",
        "Use the pressure difference across the two faces, and convert square centimetres to square metres."),
    Problem("A stationary tank of oil has density 800 kg/m³, with g = 10 m/s². The surface is at 105 kPa absolute, and a sensor below it reads 121 kPa absolute. How deep is the sensor?",
        parse_qty("2 m"),"Subtract the surface reading: the gauge rise is 16,000 Pa. Divide by 800 × 10 to find a depth of 2 m.",
        "The reading includes the pressure at the surface. Subtract it before dividing by density times gravity."),
)

BANK["calorimetry"]=(
    Problem("In an insulated vessel with negligible heat capacity, mix 150 g of liquid water at 80 °C with 350 g of liquid water at 20 °C. Both portions have the same specific heat and remain liquid. What is their final absolute temperature?",
        parse_qty("311.15 K"),"The same specific heat cancels. The mass-weighted mean is (150×80 + 350×20)/500 = 38 °C, or 311.15 K.",
        "Both portions are the same substance. Use the energy balance and cancel their common specific heat instead of taking a simple average.",temperature=True),
    Problem("An isolated 0.25 kg solid with specific heat 400 J/(kg·K) cools from 72 °C to 40 °C while warming an adjacent sample. No heater adds energy, and neither the surroundings nor container absorbs heat. There is no phase change. How much heat does the colder sample gain?",
        parse_qty("3200 J"),"The solid loses (0.25)(400)(72−40) = 3200 J. The colder sample gains that same energy in this isolated system.",
        "Calculate the heat change of the solid, then use conservation of energy to choose the sign for the colder sample."),
    Problem("In an isolated setup with no container absorption or phase change, a copper sample at 95 °C contacts 0.100 kg water at 20 °C. Both end at 35 °C. Use c_copper=400 J/(kg·K) and c_water=4200 J/(kg·K). What is the copper sample’s mass?",
        parse_qty("0.2625 kg"),"Water gains (0.100)(4200)(35−20) = 6300 J. Set copper's heat loss, m(400)(95−35), equal to 6300 J. Thus m = 6300/24000 = 0.2625 kg (262.5 g).",
        "First find the heat gained by the water. Then rearrange the solid’s heat-loss expression for its mass."),
)

BANK["ideal pulleys"]=(
    Problem("In an ideal Atwood machine, masses of 2 kg and 3 kg hang from a massless string over a fixed pulley. Use g = 10 m/s². What is the acceleration magnitude?",
        parse_qty("2 m/s^2"), "Use mₕg − T = mₕa and T − mₗg = mₗa. Add them: a = (3 − 2) × 10/(3 + 2) = 2 m/s².",
        "Write one force equation for each mass, then add them to eliminate the string tension."),
    Problem("In an ideal Atwood machine, a 6 kg mass and a 2 kg mass hang from a massless string over a fixed pulley. Use g = 10 m/s². What is the string tension?",
        parse_qty("30 N"), "Acceleration is (6 − 2) × 10/(6 + 2) = 5 m/s². The lighter mass accelerates up, so T = 2(10 + 5) = 30 N. The heavy-side check agrees: 6(10 − 5) = 30 N.",
        "Use both masses to find acceleration first. Then apply Newton’s second law to the lighter mass with up positive."),
    Problem("In an ideal Atwood machine, two 1.50 kg masses hang motionless from a massless string. Use g = 10 m/s². What is the string tension?",
        parse_qty("15 N"), "Each mass has zero acceleration, so tension balances the weight of just one mass: T = 1.50 × 10 = 15 N.",
        "The masses balance. Analyze the forces on one mass, not both together."),
)
BANK["work and energy"]=(
    Problem("A 2 kg cart starts at 3 m/s and receives 40 J of net work. What is the final speed?",
        parse_qty("7 m/s"), "The initial energy is (2)(3²)/2 = 9 J. Add the 40 J of net work to get 49 J. Solving K = mv²/2 gives v = √(2 × 49/2) = 7 m/s.",
        "Find the kinetic energy before the work. Add the signed net work, then solve the energy equation for speed."),
    Problem("A 500 g puck slows from 8 m/s to 4 m/s. What signed net work was done on it?",
        parse_qty("-12 J"), "Convert 500 g to 0.5 kg. Kinitial = (0.5)(8²)/2 = 16 J and Kfinal = (0.5)(4²)/2 = 4 J. Wnet = Kfinal − Kinitial = −12 J.",
        "Put the mass in kilograms. Subtract initial kinetic energy from final kinetic energy, keeping the sign."),
    Problem("A 2 kg cart ends at 5 m/s after +16 J of net work. What was its starting speed?",
        parse_qty("3 m/s"), "The final energy is 25 J. Subtract the net work to get 9 J initially, then solve K = mv²/2: starting speed = 3 m/s.",
        "Work backward: first find final kinetic energy, then undo the added work."),
)
BANK["two-leg trips"]=(
    Problem("A cyclist goes 12 km at 24 km/h and returns the same distance at 8 km/h with no stop. What is the average speed?",
        parse_qty("12 km/h"), "The outbound trip takes 0.5 h; the return takes 1.5 h. Average speed is 24 km/2 h = 12 km/h.",
        "Compute each leg's time as distance ÷ speed, then divide total distance by total time."),
    Problem("A student walks 6 m east and 8 m north. What is the magnitude of the displacement?",
        parse_qty("10 m"), "The legs are perpendicular. Displacement magnitude = √(6² + 8²) = 10 m, whereas walking distance is 14 m.",
        "Sketch the two legs at a right angle. Displacement is the straight line from start to finish."),
    Problem("A runner moves 40 m east in 5 s, then 16 m west in 3 s. What is the signed average velocity, taking east as positive?",
        parse_qty("3 m/s"), "Displacement is +40 − 16 = +24 m, over 5 + 3 = 8 s. Average velocity is +3 m/s (east). Average speed would be 56/8 = 7 m/s.",
        "Add the displacements with their signs. Divide by the whole time, not just the first leg."),
)
BANK["motion problem solving"]=(
    Problem("A cart moves first at +36 km/h and later at −2 m/s. Its signed displacement is +24 m. With constant acceleration on one axis, what is its signed acceleration?",
        parse_qty("-2 m/s^2"),"First convert +36 km/h to +10 m/s. Mean velocity is (10 − 2)/2 = 4 m/s, so the elapsed time is 24/4 = 6 s. Then a = (−2 − 10)/6 = −2 m/s².",
        "Find the mean of the signed starting and final velocities. Use the signed displacement to find the time before finding acceleration."),
    Problem("A trolley starts at +4 m/s. Its signed displacement after 3 s is −3 m. Assuming constant acceleration, what is its signed final velocity?",
        parse_qty("-6 m/s"),"Its signed average velocity is −3/3 = −1 m/s. For constant acceleration that is (4 + v)/2. Thus 4 + v = −2, giving v = −6 m/s.",
        "Find the signed mean velocity from displacement and time, then relate it to the endpoint velocities."),
    Problem("A skater begins at +9 m/s with a constant acceleration of −3 m/s² for 5 s. How far does the skater travel in total?",
        parse_qty("39/2 m"),"The skater turns at 3 s. The first leg is (9 + 0) × 3/2 = 13.5 m. The final velocity is −6 m/s, so the second leg is (0 − 6) × 2/2 = −6 m. Total distance is 13.5 + 6 = 19.5 m.",
        "Check whether the velocity changes sign. If it does, split the trip at zero velocity and add the lengths of the two legs."),
    Problem("A cart starts from rest, reaches +18 m/s, and has a signed displacement of +27 m. The acceleration is constant. What is its elapsed time?",
        parse_qty("3 s"),"Mean velocity is (0 + 18)/2 = 9 m/s. Then t = 27/9 = 3 s. Dividing the displacement by the final velocity instead would give the wrong time.",
        "The final speed is not the average speed. Use both endpoint velocities with the signed displacement."),
)
MOTION_PROBLEMS=re.compile(r"^(?:please )?(?:quiz|test) me on (?:motion problem solving|inverse kinematics problems|signed motion problems)(?:,? one (?:question|problem) at a time)?[.?!]?$",re.I)
ENERGY_QUIZ=re.compile(r"^(?:please )?(?:quiz|test) me on (?:multistep |multi-step |worked )?(?:work and (?:kinetic )?energy|(?:the )?work[-– ]energy theorem|net work)(?:,? one (?:question|problem) at a time)?[.?!]?$",re.I)
TRIPS_QUIZ=re.compile(r"^(?:please )?(?:quiz|test) me on (?:two[- ]leg (?:trips|motion)|average speed and (?:average )?velocity)(?:,? one (?:question|problem) at a time)?[.?!]?$",re.I)
PULLEYS=re.compile(r"^(?:please )?(?:quiz|test) me on (?:ideal pulleys?|atwood(?:'s|’s)? machines?)(?:,? one (?:question|problem) at a time)?[.?!]?$",re.I)

CALORIMETRY=re.compile(r"^(?:please )?(?:quiz|test) me on (?:multistep |multi-step |worked )?(?:calorimetry|heat balance)(?:,? one question at a time)?[.?!]?$",re.I)
SUPERSCRIPT_DIGITS={"¹":"1","²":"2","³":"3","⁴":"4"}
SUPERSCRIPT_POWER=re.compile(r"(?<=[A-Za-zΩ])([⁻⁺]?)([¹²³⁴])")
def unit_spelling(q):
    return SUPERSCRIPT_POWER.sub(lambda m: "^"+{"⁻":"-","⁺":"+","":""}[m[1]]+SUPERSCRIPT_DIGITS[m[2]],q).replace("×","·")

TEMP_ANSWER=re.compile(rf"^(?:(?:my answer is|answer *[:=]|it is)\s*)?({TEMPERATURE_NUMBER})\s*({TEMPERATURE_UNIT})[.?!]?$",re.I)
HINTS={
 "waves":("Put the wavelength in metres, then rearrange v = fλ for frequency.",
          "Rearrange v = fλ for wavelength, then write that length in a compatible unit."),
 "kinematics":("Use v = u + at. The starting velocity is zero.",
               "Use v = u + at first. With constant acceleration the mean velocity is the average of the starting and final velocities."),
 "circuits":("Get current from I = V/R, then power from P = VI. Energy also needs the given duration.",
             "Use Ohm’s law first, then calculate power and multiply by the time."),
}
COLLISIONS=re.compile(r"^(?:please )?(?:quiz|test) me on (?:multistep |multi-step |worked |inelastic )?collisions(?:,? one question at a time)?[.?!]?$",re.I)
ROTATION=re.compile(r"^(?:please )?(?:quiz|test) me on (?:multistep |multi-step |worked )?(?:rotation|rotational motion|rotation and torque|torque)(?:,? one question at a time)?[.?!]?$",re.I)
STANDING=re.compile(r"^(?:please )?(?:quiz|test) me on (?:multistep |multi-step |worked )?(?:standing waves|fixed string harmonics|string harmonics)(?:,? one question at a time)?[.?!]?$",re.I)
TABLETOP=re.compile(r"^(?:please )?(?:quiz|test) me on (?:multistep |multi-step |worked )?(?:tabletop motion|tabletop ball motion|horizontal tabletop motion)(?:,? one question at a time)?[.?!]?$",re.I)
FLUID=re.compile(r"^(?:please )?(?:quiz|test) me on (?:multistep |multi-step |worked )?(?:fluid pressure|hydrostatic pressure)(?:,? one question at a time)?[.?!]?$",re.I)
MIXED=re.compile(r"^(?:please )?quiz me on (?:(?:multistep|multi-step|worked) )?(?:mixed|series-parallel) circuits(?:,? one question at a time)?[.?!]?$",re.I)
START=re.compile(r"^(?:please )?quiz me on (?:multistep|multi-step|worked) (circuits|kinematics|motion|waves)(?:,? one question at a time)?[.?!]?$",re.I)
ANSWER=re.compile(r"^(?:(?:my answer is|answer *[:=]|it is) +)?([+−-]?\d{1,8}(?:\.\d{1,8}| */ *\d{1,8})?(?:\s*(?:[A-Za-zΩ][A-Za-zΩ0-9 */·^²³+-]{0,26}))?)[.?!]?$",re.I)

@dataclass(frozen=True)
class Session:
    topic:str
    index:int=0
    right:int=0
    answered:int=0
    skipped:int=0
    paused:bool=False
    stopped:bool=False
    last_explanation:str|None=None

def response(text):
    return {"mode":"offline_physics_quiz","source":"deterministic","text":text}

def score(s):
    return f"Score: {s.right} of {s.answered} answered ({len(BANK[s.topic])} total questions; {s.skipped} skipped)."

def current(s):
    return BANK[s.topic][s.index] if not s.stopped and s.index<len(BANK[s.topic]) else None

def ask(s):
    item=current(s)
    if item is None: return score(s)
    instruction="Give an absolute temperature in °C, °F, or K." if item.temperature else "Give a number with its unit."
    return f"Question {s.index+1}: {item.question}\n{instruction}"

def propose(s,query):
    if not isinstance(query,str) or len(query)>145 or '\n' in query: return None
    q=query.strip()
    if MOTION_PROBLEMS.fullmatch(q):
        s=Session("motion problem solving")
        return s,response(ask(s))
    if ENERGY_QUIZ.fullmatch(q):
        s=Session("work and energy")
        return s,response(ask(s))
    if TRIPS_QUIZ.fullmatch(q):
        s=Session("two-leg trips")
        return s,response(ask(s))
    if PULLEYS.fullmatch(q):
        s=Session("ideal pulleys")
        return s,response(ask(s))
    if CALORIMETRY.fullmatch(q):
        s=Session("calorimetry")
        return s,response(ask(s))
    if COLLISIONS.fullmatch(q):
        s=Session("collisions")
        return s,response(ask(s))
    if ROTATION.fullmatch(q):
        s=Session("rotation")
        return s,response(ask(s))
    if STANDING.fullmatch(q):
        s=Session("standing waves")
        return s,response(ask(s))
    if TABLETOP.fullmatch(q):
        s=Session("tabletop motion")
        return s,response(ask(s))
    if FLUID.fullmatch(q):
        s=Session("fluid pressure")
        return s,response(ask(s))
    if MIXED.fullmatch(q):
        s=Session("mixed circuits")
        return s,response(ask(s))
    if start:=START.fullmatch(q):
        topic=start[1].lower().replace("motion","kinematics")
        s=Session(topic)
        return s,response(ask(s))
    if not isinstance(s,Session): return None
    cmd=q.casefold().replace("’","'").rstrip(".?! ")
    if cmd in ("score","my score","what's my score","what was my score","what is my score","how did i do"):
        return s,response(score(s))
    if cmd in ("stop","stop the quiz","end the quiz"):
        s=replace(s,stopped=True)
        return s,response("Physics quiz stopped. "+score(s))
    if cmd in ("why","explain why","explain the last answer"):
        return s,response(s.last_explanation or "Answer the question first, or say “skip” to see the steps without grading it.")
    if current(s) is None:
        # Only explicit quiz answers are claimed after completion. Naked numbers
        # and independent calculation/sourcing requests still go to their owner.
        if re.match(r"^(?:my answer is\s+|answer\s*[:=])",q,re.I) and ANSWER.fullmatch(unit_spelling(q)):
            return s,response("This quiz has no active question; nothing was graded. "+score(s))
        return None
    if cmd in ("pause","pause the quiz","hold on"):
        return replace(s,paused=True),response("Quiz paused. I’ll keep this question until you resume.")
    if cmd in ("resume","resume the quiz","continue the quiz","go back to the quiz","where were we"):
        s=replace(s,paused=False)
        return s,response(ask(s))
    if cmd in ("next","repeat","repeat the question","next question"):
        return s,response("The quiz is paused. Say “resume” first." if s.paused else ask(s))
    if cmd in ("hint", "give me a hint", "just a hint", "hint please", "can i have a hint"):
        if s.paused:
            return s,response("The quiz is paused. Say “resume” first; nothing was graded.")
        prob=current(s)
        h=prob.hint or HINTS.get(s.topic,("",)*len(BANK[s.topic]))[s.index]
        return s,response("Hint: "+h+" Nothing was graded.")
    prob=current(s)
    temperature=TEMP_ANSWER.fullmatch(q) if prob.temperature else None
    parsed=temperature or ANSWER.fullmatch(unit_spelling(q))
    if s.paused:
        return (s,response("The quiz is paused; nothing was graded. Say “resume” when ready.")) if parsed or cmd.startswith("skip") else None
    if cmd in ("skip","skip this question","reveal","reveal the answer"):
        n=replace(s,index=s.index+1,skipped=s.skipped+1,last_explanation=prob.explanation)
        return n,response("Skipped, not graded. "+prob.explanation+"\n\n"+ask(n))
    if not parsed: return None
    try:
        if prob.temperature:
            if not temperature:
                return s,response("Use an absolute temperature in °C, °F, or K. Nothing was graded.")
            n=fnum(temperature[1]); scale=units(temperature[2])
            k=n if scale=="K" else (n+K0 if scale=="°C" else (n-32)*5/9+K0)
            if k<0:
                return s,response("That temperature is below absolute zero. Nothing was graded.")
            value=Qty(k,prob.key.dim)
        else:
            value=parse_qty(parsed[1].strip().translate(TRANSLATE))
    except (ValueError,ArithmeticError) as exc:
        if "fraction has a zero denominator" in str(exc):
            return s,response("A fraction can’t have a zero denominator. Nothing was graded.")
        return s,response("I couldn’t read that unit. Give a number and a recognizable unit; nothing was graded.")
    if prob.explicit_unit:
        suffix=re.search(r"[A-Za-z][A-Za-z0-9 */·^²³+-]*$",parsed[1].strip())
        if suffix is None or suffix[0].replace(" ","")!=prob.explicit_unit:
            return s,response(f"Use {prob.explicit_unit} for this angular quantity. Nothing was graded.")
    if value.dim!=prob.key.dim:
        return s,response("That unit does not match the quantity asked for. Try a compatible unit; nothing was graded.")
    correct=value.n==prob.key.n
    n=replace(s,index=s.index+1,answered=s.answered+1,right=s.right+int(correct),last_explanation=prob.explanation)
    text=("Correct. " if correct else f"Not quite. The result is {fmt(prob.key)}. ")+prob.explanation
    return n,response(text+"\n\n"+ask(n))
