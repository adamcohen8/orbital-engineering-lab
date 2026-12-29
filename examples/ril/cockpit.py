"""Paced docking. Poll controls independently of the selected presentation rate."""

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext

import pygame as pg

from sim.ril.pacing import SPEEDS, Clock
from sim.ril.worker import Worker

from .companion import Companion
from .controls import Interlock, controls
from .display import SIZE, Display
from .launcher import PROFILES, menu
from .pilot import Attempt, replay
from .playback import Recording


def _pad():
    return pg.joystick.Joystick(0) if pg.joystick.get_count() else None


def _sample(pad, remote):
    focused = pg.key.get_focused()
    pressed = pg.key.get_pressed()
    held = {pg.key.name(i) for i in (*range(97, 123), pg.K_SPACE)
            if pressed[i]} if focused else (remote or set())
    axes = [pad.get_axis(i) for i in range(min(6, pad.get_numaxes()))] if pad and focused else []
    buttons = {i for i in range(pad.get_numbuttons()) if pad.get_button(i)} if pad and focused else set()
    return controls(held, axes, buttons), "space" in held or 2 in buttons, not focused and remote is None


def _attempt(game, display, args, companion, instructor=None):
    # Serialize owner I/O. Never use the executor for an embedded simulation.
    with ExitStack() as stack:
        executor = None
        if isinstance(game.host, Worker):
            executor = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="oel-cockpit"))
        return _loop(game, display, args, companion, instructor, executor)


def _loop(game, display, args, companion, instructor, executor):
    if instructor:
        from .docking_sdk import project

    previous = replay(args.replay, game) if args.replay else None
    playback = bool(args.playback)
    mode = "PLAYBACK" if playback else "REPLAY" if previous else (args.script or "manual").upper()
    gate = Interlock()
    if playback:
        clock = Clock(game.dt, policy="playback", display_hz=args.fps, speed=args.speed,
                      duration_s=game.source[-1]["observation"]["current"]["time_s"])
    else:
        clock = Clock.negotiate(game.view.capabilities, display_hz=args.fps, speed=args.speed,
                                max_steps=1 if executor else 4, duration_s=game.cfg.scenario.simulator.duration_s)
    pad = _pad()
    paused = failed = saved = False
    start = None
    timeout = time.monotonic_ns() + 30_000_000_000
    session = game.view.capabilities["session"] if companion else None
    last_input = None
    arrival = None

    pending = None
    notice = None

    def present(budget):
        status = "COMPLETE" if game.host.done else "PAUSED" if paused else "LAG" if budget.backlog else "LIVE"
        view = game.presentation.draw(1. if paused or game.host.done else clock.fraction)
        display.draw(game, status, mode, view=view, health=game.timing.health(view, clock.speed))
        game.timing.drawn(game.frames[-1], view, time.monotonic_ns())

    def finish():
        if not playback:
            if previous and previous != game.report():
                raise RuntimeError("Replay diverged")
            game.save(args.output, timing=True)

    def pause(value):
        if not playback:
            game.host.pause(value)
        clock.pause(value)
        game.presentation.cut()
        gate.locked = True

    while True:
        # A slow flip never turns into a larger simulation time step.
        time.sleep(.0007)
        if pending is not None:
            # Leave control events queued until the accepted interval settles.
            # Never read mutable attempt state or queue another step meanwhile.
            future, budget, single, start_event = pending
            pg.event.pump()
            if not future.done():
                if notice is not None and time.monotonic() >= notice:
                    display.waiting()
                    notice = None
                continue
            try:
                future.result()
                if instructor:
                    instructor.publish(project(game, start_event))
                if single and not game.host.done:
                    game.host.pause()
            except (ValueError, OSError, EOFError, RuntimeError) as exc:
                failed = True
                print("Attempt stopped", exc, flush=True)
                display.failure()
                if args.quit_on_complete:
                    raise
            pending = None
            if not failed and (budget.draw or game.host.done or notice is None):
                present(budget)
                if game.host.done:
                    finish()
                    saved = True
                    if args.quit_on_complete:
                        return False
        single = False
        for event in pg.event.get():
            if event.type in (pg.JOYDEVICEADDED, pg.JOYDEVICEREMOVED):
                pad = _pad()
                gate.locked = True
            if event.type == pg.WINDOWFOCUSLOST and not (playback or failed or game.host.done):
                game.pilot.release()
                gate.locked = True
            if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                return False
            if event.type != pg.KEYDOWN or getattr(event, "repeat", False):
                continue
            if event.key == pg.K_r:
                return True
            if playback and start is not None and event.key in (pg.K_LEFT, pg.K_RIGHT, pg.K_HOME):
                step = args.profile * (-1 if event.key == pg.K_LEFT else 1)
                tick = 0 if event.key == pg.K_HOME else max(0, min(len(game.source) - 1, game.index + step))
                clock.seek(tick)
                game.seek(tick)
                saved = single = False
                # A seek displays a new baseline immediately, including at the final frame.
                display.draw(game, "PAUSED" if paused else "PLAYBACK", mode)
                continue
            if failed or game.host.done or start is None:
                continue
            if event.key == pg.K_p:
                paused = not paused
                pause(paused)
                single = False
            if event.key == pg.K_n and paused:
                single = True
            if event.key in (pg.K_LEFTBRACKET, pg.K_RIGHTBRACKET) and not companion:
                idx = SPEEDS.index(clock.speed) + (1 if event.key == pg.K_RIGHTBRACKET else -1)
                clock.set_speed(SPEEDS[min(len(SPEEDS) - 1, max(0, idx))])
        if failed or saved:
            time.sleep(.015)
            continue
        if companion and companion.process.poll() is not None:
            if companion.process.returncode:
                raise RuntimeError("Blender companion failed")
            return False
        remote = companion.read(session) if companion else None
        now = time.monotonic_ns()
        if start is None:
            if companion and remote is None:
                if now > timeout:
                    raise TimeoutError("Blender did not receive the live baseline")
                time.sleep(.01)
                continue
            start = now + 1_000_000_000
            clock.advance(start)
            display.draw(game, "READY", mode)
        values, emergency, unfocused = _sample(pad, remote)
        values = gate.sample(values, inhibit=paused or emergency or unfocused or playback)
        if values != last_input:
            last_input, arrival = values, now
        if emergency and not paused:
            pause(True)
            paused = True
        if now < start and not single:
            arrival = None
            continue
        budget = clock.single() if single else clock.advance(now)
        game.timing.budget(budget)
        if single and not playback:
            game.host.pause(False)
        try:
            for _ in range(budget.steps):
                if game.host.done:
                    break
                if playback:
                    game.step()
                    continue
                if previous:
                    values = (previous["frames"][len(game.frames)]["input"] or {}).get("controls", {})
                elif args.script:
                    values = game.script(args.script)
                start_event = len(game.events)
                stamp = None if previous or args.script else arrival
                if executor:
                    future = executor.submit(game.step, dict(values), arrival_ns=stamp)
                    pending = future, budget, single, start_event
                    notice = time.monotonic() + .1
                    arrival = None
                    break
                game.step(values, arrival_ns=stamp)
                if instructor:
                    instructor.publish(project(game, start_event))
                arrival = None
        except (ValueError, OSError, EOFError, RuntimeError) as exc:
            # Never retry a step with an uncertain outcome.
            failed = True
            print("Attempt stopped", exc, flush=True)
            display.failure()
            if args.quit_on_complete:
                raise
            continue
        if pending is not None:
            continue
        if single and not playback and not game.host.done:
            game.host.pause()
        if not budget.draw and not game.host.done:
            continue
        present(budget)
        if game.host.done:
            finish()
            saved = True
            if args.quit_on_complete:
                return False


def play(args):
    pg.display.init()
    pg.font.init()
    pg.joystick.init()
    try:
        pg.display.set_caption("OEL  /  Manual docking")
        if args.menu and not menu(pg, args):
            return
        display = Display(pg.display.set_mode(SIZE))
        with ExitStack() as stack:
            companion = None
            while True:
                cfg = PROFILES[args.profile]
                if args.playback:
                    attempt = nullcontext(Recording(args.playback, cfg, args.profile, args.interpolate))
                else:
                    attempt = Attempt(args.worker or bool(args.blender), cfg, interpolate=args.interpolate)
                with attempt as game, ExitStack() as views:
                    instructor = None
                    if getattr(args, "instructor", False):
                        import webbrowser

                        from .docking_sdk import Instructor, project

                        instructor = views.enter_context(Instructor(project(game, 0)))
                        if not webbrowser.open(instructor.url) or not instructor.ready.wait(timeout=20):
                            raise RuntimeError("Instructor display did not receive the baseline")
                    if args.blender:
                        if companion:
                            companion.rejoin(game.host.invitation)
                        else:
                            companion = Companion(stack, args.blender, game.host.invitation,
                                                  interpolate=args.interpolate)
                    try:
                        if not _attempt(game, display, args, companion, instructor):
                            break
                    finally:
                        if companion:
                            companion.detach()
    finally:
        pg.quit()
