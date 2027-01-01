"""Offline Study exercises. Use quoted arguments or run without arguments for the prompt."""
import shlex
import sys

import brainfuck_core as vm
from brainfuck_requests import compile_literal
import derivative_quiz
import exact_equations
import linear_step_trial
import multistep_physics
import physics_practice
import quadratic_step_trial

HELP = """Reggie Study
  solve "sqrt(x+1)=3"
  linear "2*x+2=10" "2*x=8" "x=4"
  quadratic "x^2=9" "x=3"
  motion "initial velocity=0 m/s; final velocity=12 m/s; displacement=36 m. Find elapsed time."
  derivatives   or   energy     Start a graded quiz
  compile "Hi"                 Make a bytecode example
  run "++++++++[>++++++++<-]>+."    Run Brainfuck in a bounded VM
  help   or   quit"""


def exercise(args):
    cmd, *fields = args
    if cmd == "help":
        return HELP
    if sum(map(len, fields)) > 4096:
        raise ValueError("Use a shorter exercise.")
    text = " ".join(fields)
    if cmd == "solve":
        return exact_equations.solve(f"solve {text}. show work") or (
            "Try an equation with a square root or an absolute value, such as sqrt(x+1)=3.")
    if cmd in ("linear", "quadratic"):
        module = linear_step_trial if cmd == "linear" else quadratic_step_trial
        return module.command(f"check my {cmd} work:\n" + "\n".join(fields))[1]
    if cmd == "motion":
        return multistep_physics.motion_worksheet("Motion worksheet: " + text)[1]
    if cmd == "compile":
        return compile_literal(text.encode("utf-8"))
    if cmd == "run" and len(fields) in (1, 2):
        data = fields[1].encode("utf-8") if len(fields) == 2 else b""
        return vm.display(vm.run_program(fields[0], data))
    if cmd in ("derivatives", "energy"):
        module, topic = ((derivative_quiz, "derivatives") if cmd == "derivatives"
                         else (physics_practice, "work and energy"))
        state, reply = module.propose(None, "quiz me on " + topic)
        while True:
            print(reply["text"])
            answer = input("Answer or quit > ").strip()
            if answer.casefold() in ("quit", "exit"):
                return "Quiz closed."
            result = module.propose(state, answer)
            if not result:
                print("Try another answer, or type quit.")
                continue
            state, reply = result
            if state is None or getattr(state, "stopped", False):
                return reply["text"]
    raise ValueError("Unknown exercise or missing argument. Type help for examples.")


def run(args):
    prompt = not args
    if prompt:
        print(HELP)
    while True:
        try:
            if prompt:
                args = shlex.split(input("Study > "))
            if not args:
                continue
            if args[0] in ("exit", "quit"):
                return 0
            print(exercise(args))
            if not prompt:
                return 0
        except (ValueError, ArithmeticError, SyntaxError, RecursionError) as exc:
            print(f"Study could not check this input. {exc}", file=sys.stderr)
            if not prompt:
                return 2
        except (EOFError, KeyboardInterrupt):
            return 0
