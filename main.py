import socket
import time
import random
import re
import math
import signal
import threading
import contextlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, Tuple, Dict, List

import cv2
import numpy as np

# ==================== CONFIG ==================== #
DRONES = [
    ("192.168.1.101", 9000),  # [d1] 9AF5DC
    ("192.168.1.102", 9001),  # [d2] 10A132
    ("192.168.1.111", 9002),  # [d3] 1BC934
    ("192.168.1.105", 9003),  # [d4] 109FC4
    ("192.168.1.106", 9004),  # [d5] 10AF18
]

TELLO_PORT   = 8889
STATE_PORT   = 8890      # Tello state stream (shared by all drones)
CMD_TIMEOUT  = 8.0
RETRY        = 2         # network retry attempts per command
MIN_SEP_CM   = 50        # software separation bubble (horizontal)
STEP_DELAY   = 0.35      # stagger between node commands on shared Wi-Fi
KEEPALIVE_S  = 6.0       # must be < 15s idle-autoland
NO_FLY       = False     # True to dry-run (no takeoff/land/motion), LEDs only

# ---- Toggles ----
ENABLE_CCTV  = False     # ← set False to disable camera/streams/UI
RUN_WAVE     = True      # ← set False to skip the wave routine

# ---- CCTV / Video settings ----
VIDEO_BASE_PORT = 11111      # first video port - others will be base+index
PANEL_W         = 320        # per-camera panel width
PANEL_H         = 180        # per-camera panel height
UI_TITLE        = "Tello CCTV"
FONT            = cv2.FONT_HERSHEY_SIMPLEX
# ================================================= #

# =================== State Listener =================== #
class TelloStateListener:
    """Shared UDP 8890 listener. Many drones can push to the same port; key each drone by source IP."""
    def __init__(self, listen_port: int = STATE_PORT):
        self.listen_port = listen_port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 256 * 1024)
        self.sock.bind(('', self.listen_port))
        self.sock.settimeout(0.2)
        self.latest: Dict[str, Dict[str, str]] = {}
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._run, name="TelloState", daemon=True)
        self._thr.start()

    def _parse(self, s: str) -> Dict[str, str]:
        out: Dict[str, str] = {}
        parts = [p for p in s.strip().split(';') if p]
        for p in parts:
            if ':' in p:
                k, v = p.split(':', 1)
                out[k.strip()] = v.strip()
        return out

    def _run(self):
        while not self._stop.is_set():
            try:
                data, addr = self.sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                payload = data.decode('utf-8', errors='ignore')
                self.latest[addr[0]] = self._parse(payload)
            except Exception:
                pass

    def get_int(self, ip: str, key: str) -> Optional[int]:
        d = self.latest.get(ip)
        if not d:
            return None
        v = d.get(key)
        if v is None:
            return None
        try:
            return int(float(v))
        except Exception:
            return None

    def stop(self):
        self._stop.set()
        with contextlib.suppress(Exception):
            self.sock.close()
        with contextlib.suppress(Exception):
            self._thr.join(timeout=1.0)

# =================== Node =================== #
class TelloNode:
    def __init__(self, ip: str, local_port: int, name: Optional[str] = None, state: Optional[TelloStateListener] = None):
        self.ip = ip
        self.port = TELLO_PORT
        self.local_port = local_port
        self.name = name or ip
        self.state = state

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 256 * 1024)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(('', self.local_port))
        self.sock.settimeout(CMD_TIMEOUT)
        self.sock.connect((self.ip, self.port))

        # Concurrency control
        self._lock = threading.Lock()           # guards send/recv on the UDP socket
        self._busy = threading.Event()          # indicates motion-critical phases

    # ---- Busy helpers ----
    @contextlib.contextmanager
    def busy_section(self):
        self._busy.set()
        try:
            yield
        finally:
            self._busy.clear()

    def is_busy(self) -> bool:
        return self._busy.is_set()

    def close(self):
        with contextlib.suppress(Exception):
            self.sock.close()

    def _drain(self):
        prev = self.sock.gettimeout()
        try:
            self.sock.settimeout(0.001)
            while True:
                try:
                    self.sock.recv(2048)
                except socket.timeout:
                    break
        finally:
            self.sock.settimeout(prev)

    def _send_once(self, msg: str, wait_ok: bool = True) -> Optional[str]:
        with self._lock:
            print(f"[SEND:{self.name}] {msg}")
            self._drain()
            self.sock.send(msg.encode('utf-8'))
            if not wait_ok:
                return None
            try:
                data = self.sock.recv(2048)
                resp = data.decode('utf-8', errors='ignore').strip()
                print(f"[RECV:{self.name}] {resp}")
                return resp
            except socket.timeout:
                print(f"[RECV:{self.name}] (timeout)")
                return None

    def send(self, cmd: str, wait_ok: bool = True, retry: int = RETRY) -> Optional[str]:
        last = None
        for i in range(retry + 1):
            if i > 0:
                time.sleep(0.15 + 0.1 * i)
                print(f"[RETRY:{self.name}] {cmd} (#{i})")
            last = self._send_once(cmd, wait_ok=wait_ok)
            if not wait_ok:
                return None
            if last is not None:
                break
        return last

    def led(self, r: int, g: int, b: int) -> Optional[str]:
        return self.send(f"EXT led {r} {g} {b}")

    def move(self, direction: str, dist_cm: int) -> Optional[str]:
        with self.busy_section():
            self.led(0, 255, 0)
            return self.send(f"{direction} {dist_cm}")

    def rc(self, a: int, b: int, c: int, d: int) -> Optional[str]:
        # Still fire-and-forget, but under the same socket lock
        with self._lock:
            print(f"[SEND:{self.name}] rc {a} {b} {c} {d}")
            self._drain()
            self.sock.send(f"rc {a} {b} {c} {d}".encode('utf-8'))
            return None

    def height_cm(self) -> Optional[int]:
        # Prefer state 'tof' then 'h'
        if self.state:
            tof = self.state.get_int(self.ip, 'tof')
            if tof is not None and 0 <= tof < 8192:
                return int(tof)
            h = self.state.get_int(self.ip, 'h')
            if h is not None and 0 <= h < 500:
                return int(h)
        # Fallback to SDK query
        resp = self.send("EXT tof?")
        if not resp:
            return None
        m = re.search(r"\b(\d{1,5})\b", resp)
        if not m:
            return None
        mm = int(m.group(1))
        if mm >= 8192:
            return None
        return mm // 10

    def warmup_handshake(self, attempts: int = 3) -> bool:
        prev = self.sock.gettimeout()
        self.sock.settimeout(2.5)
        try:
            for i in range(attempts):
                r = self.send("command")
                if r:
                    return True
                time.sleep(0.3 + 0.2 * i)
            return False
        finally:
            self.sock.settimeout(prev)

    def reconnect(self, new_local_port: Optional[int] = None):
        with contextlib.suppress(Exception):
            self.sock.close()
        self.local_port = new_local_port or (self.local_port + 100 + random.randint(0, 50))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 256 * 1024)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(('', self.local_port))
        self.sock.settimeout(CMD_TIMEOUT)
        self.sock.connect((self.ip, self.port))

# =================== Swarm =================== #
class TelloSwarm:
    def __init__(self, nodes: List[TelloNode]):
        self.nodes = nodes
        self.pool = ThreadPoolExecutor(max_workers=max(1, len(nodes)))
        self._ka_stop = threading.Event()
        self._ka_thr: Optional[threading.Thread] = None

    def _do_all(self, fn, *args, wait_ok=True):
        futures = {}
        for n in self.nodes:
            time.sleep(random.uniform(0.0, STEP_DELAY))
            futures[self.pool.submit(fn, n, *args)] = n
        results = {}
        for fut in as_completed(futures):
            node = futures[fut]
            try:
                results[node.name] = fut.result()
            except Exception as e:
                print(f"[ERR:{node.name}] {e}")
                results[node.name] = None
        return results

    def send_all(self, cmd: str, wait_ok: bool = True):
        return self._do_all(lambda n: n.send(cmd, wait_ok=wait_ok))

    def led_all(self, r: int, g: int, b: int):
        return self._do_all(lambda n: n.led(r, g, b))

    def move_all(self, direction: str, dist_cm: int):
        self.led_all(0, 255, 0)
        return self._do_all(lambda n: n.move(direction, dist_cm))

    def rc_all(self, a: int, b: int, c: int, d: int):
        return self._do_all(lambda n: n.rc(a, b, c, d))

    def start_keepalive(self, period_s: float = KEEPALIVE_S):
        if self._ka_thr and self._ka_thr.is_alive():
            return
        self._ka_stop.clear()
        def _loop():
            last = 0.0
            while not self._ka_stop.is_set():
                now = time.time()
                if now - last >= period_s:
                    for n in self.nodes:
                        try:
                            # Skip KA while node is in a critical motion/sequence
                            if not n.is_busy():
                                n.rc(0, 0, 0, 0)
                        except Exception:
                            pass
                        time.sleep(0.05)
                    last = now
                time.sleep(0.1)
        self._ka_thr = threading.Thread(target=_loop, name="KA", daemon=True)
        self._ka_thr.start()

    def stop_keepalive(self):
        self._ka_stop.set()
        if self._ka_thr:
            with contextlib.suppress(Exception):
                self._ka_thr.join(timeout=1.0)

    def close(self):
        self.stop_keepalive()
        for n in self.nodes:
            n.close()
        self.pool.shutdown(wait=False, cancel_futures=True)

# =================== Utils =================== #
def parse_battery_percent(s: Optional[str]) -> Optional[int]:
    if not s:
        return None
    s = str(s).strip().lower().replace('%', '')
    m = re.search(r"\b(\d{1,3})\b", s)
    if not m:
        return None
    val = int(m.group(1))
    return val if 0 <= val <= 100 else None

def preflight_brakes(swarm: TelloSwarm):
    print("[SAFE] Preflight brakes")
    swarm.send_all("command"); time.sleep(0.5)
    swarm.send_all("rc 0 0 0 0"); time.sleep(0.5)
    swarm.send_all("stop"); time.sleep(0.5)
    swarm.send_all("land"); time.sleep(0.5)
    swarm.send_all("command"); time.sleep(0.5)
    swarm.send_all("rc 0 0 0 0")

def short_red_flash(swarm: TelloSwarm, seconds: float = 4.0, on_s=0.25, off_s=0.25):
    t_end = time.time() + seconds
    while time.time() < t_end:
        swarm.led_all(255, 0, 0); time.sleep(on_s)
        swarm.led_all(0, 0, 0);   time.sleep(off_s)

# =================== Planner =================== #
class PlanState:
    def __init__(self, names: List[str]):
        self.pos: Dict[str, Tuple[float,float,float]] = {n: (0.0, 0.0, 0.0) for n in names}
    def set_pos(self, name: str, x: float, y: float, z: float):
        self.pos[name] = (x, y, z)
    def get_pos(self, name: str) -> Tuple[float,float,float]:
        return self.pos[name]
    def apply_move(self, name: str, direction: str, dist_cm: int):
        x, y, z = self.pos[name]
        d = max(0, dist_cm)
        if direction == "forward":   y += d
        elif direction == "back":     y -= d
        elif direction == "left":     x -= d
        elif direction == "right":    x += d
        elif direction == "up":       z += d
        elif direction == "down":     z -= d
        self.pos[name] = (x, y, z)
    def distance_xy(self, n1: str, n2: str) -> float:
        x1, y1, _ = self.pos[n1]
        x2, y2, _ = self.pos[n2]
        return math.hypot(x1 - x2, y1 - y2)

def check_min_sep(ps: PlanState, n1: str, n2: str, min_sep_cm: float):
    sep = ps.distance_xy(n1, n2)
    if sep < min_sep_cm:
        raise RuntimeError(f"[COLLISION] Planned separation {sep:.1f}cm < {min_sep_cm}cm between {n1} and {n2}")

# =================== Wave =================== #
def _bump(node: TelloNode, name: str, ps: PlanState, amplitude_cm: int, dwell_s: float, delay_before: float, dry_run: bool):
    time.sleep(max(0.0, delay_before))
    if not dry_run:
        # Re-check airborne with a retry if needed
        h = node.height_cm()
        if h is None:
            node.rc(0, 0, 0, 0); time.sleep(0.1)
            h = node.height_cm()
        if not (h and h >= 10):
            print(f"[SKIP:{name}] not airborne (height={h}); skipping bump")
            return
        with node.busy_section():
            node.move("up", amplitude_cm)
            time.sleep(dwell_s)
            node.move("down", amplitude_cm)
    ps.apply_move(name, "up", amplitude_cm)
    ps.apply_move(name, "down", amplitude_cm)

def wave_routine(
    swarm: TelloSwarm,
    ps: PlanState,
    *,
    dry_run: bool = False,
    amplitude_cm: int = 75,
    dwell_s: float = 0.25,
    spacing_s: float = 0.45,
    cycles: int = 6,
    settle_s: float = 0.6,
    reverse_each_cycle: bool = True,
):
    names = [n.name for n in swarm.nodes]

    swarm.led_all(255, 255, 0); time.sleep(0.4)

    if not dry_run:
        swarm.send_all("command"); time.sleep(0.15)
        swarm.rc_all(0, 0, 0, 0); time.sleep(0.05)
        # Normalize speeds for consistent timing
        swarm.send_all("speed 50"); time.sleep(0.05)

    res = swarm.send_all("battery?")
    for k, v in res.items():
        pct = parse_battery_percent(v)
        if pct is not None and pct < 25:
            print(f"[WARN] Battery on {k} below 25% ({pct}%) — aborting wave.")
            return

    swarm.led_all(0, 128, 255); time.sleep(0.35)

    for cyc in range(cycles):
        left_to_right = (cyc % 2 == 0) or (not reverse_each_cycle)
        order = (swarm.nodes if left_to_right else list(reversed(swarm.nodes)))
        swarm.led_all(0, 255, 0 if left_to_right else 0)
        if not left_to_right:
            swarm.led_all(0, 0, 255)
        futs = []
        for idx, node in enumerate(order):
            delay = idx * spacing_s
            fut = swarm.pool.submit(_bump, node, node.name, ps, amplitude_cm, dwell_s, delay, dry_run)
            futs.append(fut)
        for f in as_completed(futs):
            _ = f.result()
        time.sleep(settle_s)

    swarm.led_all(255, 255, 255); time.sleep(0.6)
    swarm.led_all(0, 0, 0)

# =================== CCTV =================== #
class CCTV:
    """Multi-camera viewer that sets unique video ports per drone and renders a tiled grid."""
    def __init__(self, nodes: List['TelloNode'], state: TelloStateListener, base_port: int = VIDEO_BASE_PORT):
        self.nodes = nodes
        self.state = state
        self.base_port = base_port
        self.vid_ports: Dict[str, int] = {n.name: base_port + i for i, n in enumerate(nodes)}
        self.caps: Dict[str, cv2.VideoCapture] = {}
        self.frames: Dict[str, np.ndarray] = {}
        self.frame_ts: Dict[str, float] = {}
        self.read_threads: List[threading.Thread] = []
        self._stop = threading.Event()

    def _open_capture(self, name: str, port: int):
        url = f"udp://0.0.0.0:{port}"
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.caps[name] = cap
        if not cap.isOpened():
            print(f"[CCTV:{name}] Could not open {url}")

    def _reader(self, name: str, port: int):
        self._open_capture(name, port)
        cap = self.caps.get(name)
        if not cap:
            return
        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            try:
                frame = cv2.resize(frame, (PANEL_W, PANEL_H))
            except Exception:
                pass
            try:
                ip = next(n.ip for n in self.nodes if n.name == name)
                bat = self.state.get_int(ip, 'bat')
                h   = self.state.get_int(ip, 'h')
                tof = self.state.get_int(ip, 'tof')
                h_disp = tof if tof is not None else h
                hud = f"{name}  bat:{bat if bat is not None else '?'}%  h:{h_disp if h_disp is not None else '?'}cm"
            except Exception:
                hud = name
            cv2.putText(frame, hud, (8, 24), FONT, 0.7, (255,255,255), 2, cv2.LINE_AA)
            # "stale" indicator
            self.frames[name] = frame
            self.frame_ts[name] = time.time()
        with contextlib.suppress(Exception):
            cap.release()

    def start(self):
        for n in self.nodes:
            n.send("command"); time.sleep(0.05)  # ensure SDK mode
            vport = self.vid_ports[n.name]
            n.send(f"port {STATE_PORT} {vport}"); time.sleep(0.05)
            n.send("streamon"); time.sleep(0.05)
        self._stop.clear()
        for n in self.nodes:
            t = threading.Thread(target=self._reader, args=(n.name, self.vid_ports[n.name]), daemon=True)
            t.start()
            self.read_threads.append(t)

    def run_ui(self):
        n = max(1, len(self.nodes))
        rows = int(np.floor(np.sqrt(n)))
        cols = int(np.ceil(n / rows))
        while not self._stop.is_set():
            grid = np.zeros((rows * PANEL_H, cols * PANEL_W, 3), dtype=np.uint8)
            for idx, node in enumerate(self.nodes):
                r = idx // cols
                c = idx % cols
                frame = self.frames.get(node.name)
                if frame is None:
                    frame = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
                    cv2.putText(frame, node.name + " (no video)", (20, PANEL_H//2), FONT, 0.8, (255,255,255), 2, cv2.LINE_AA)
                else:
                    ts = self.frame_ts.get(node.name, 0)
                    if time.time() - ts > 0.3:
                        cv2.circle(frame, (PANEL_W-14, 14), 6, (0,0,255), -1)  # stale indicator
                grid[r*PANEL_H:(r+1)*PANEL_H, c*PANEL_W:(c+1)*PANEL_W] = frame
            cv2.imshow(UI_TITLE, grid)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                break
            if key == ord('e'):
                print("[CCTV] EMERGENCY pressed — broadcasting 'emergency'")
                for n in self.nodes:
                    with contextlib.suppress(Exception):
                        n.send("emergency")
                break
        self.stop()

    def stop(self):
        self._stop.set()
        for n in self.nodes:
            with contextlib.suppress(Exception):
                n.send("streamoff")
        for t in self.read_threads:
            with contextlib.suppress(Exception):
                t.join(timeout=0.5)
        with contextlib.suppress(Exception):
            cv2.destroyAllWindows()

# =================== Interrupt Guard =================== #
class InterruptGuard:
    def __init__(self, swarm: TelloSwarm):
        self.swarm = swarm
        self._tripped = False
        self._installed = False
    def _handler(self, signum, frame):
        if self._tripped:
            print("[INT] Already handling interrupt; ignoring extra signal.")
            return
        self._tripped = True
        print("\n[INT] KeyboardInterrupt — attempting graceful stop/land")
        try:
            self.swarm.rc_all(0, 0, 0, 0); time.sleep(0.1)
            self.swarm.send_all("stop"); time.sleep(0.15)
            ok = False
            for attempt in range(2):
                land_res = self.swarm.send_all("land")
                ok = any((r and r.lower() == "ok") for r in land_res.values())
                if ok:
                    print("[INT] Land acknowledged by at least one drone.")
                    break
                print(f"[INT] Land attempt {attempt+1} did not confirm; retrying…")
                time.sleep(0.4)
            if not ok:
                print("[INT] LAND didn't confirm — motors idle; red flash.")
                self.swarm.led_all(255, 0, 0)
            short_red_flash(self.swarm, seconds=10.0)
        finally:
            with contextlib.suppress(Exception):
                self.swarm.close()
            print("[INT] Cleanup done. Exiting.")
            raise SystemExit(1)
    def install(self):
        if self._installed:
            return
        signal.signal(signal.SIGINT, self._handler)
        self._installed = True

# =================== Main =================== #
if __name__ == "__main__":
    state_listener = TelloStateListener(listen_port=STATE_PORT)

    ips = [ip for (ip, _lp) in DRONES]
    if len(set(ips)) != len(ips):
        print("[ERR] Duplicate IPs in DRONES. Put each Tello into STATION mode so each has a unique LAN IP.")
        state_listener.stop()
        raise SystemExit(1)

    nodes = [TelloNode(ip, lp, name=f"d{i+1}", state=state_listener) for i, (ip, lp) in enumerate(DRONES)]

    ready_nodes = []
    for n in nodes:
        ok = n.warmup_handshake()
        print(f"[WARMUP:{n.name}] {'ok' if ok else 'no-reply'}")
        if not ok:
            n.reconnect()
            if n.warmup_handshake():
                print(f"[WARMUP:{n.name}] ok after reconnect")
                ready_nodes.append(n)
            else:
                print(f"[WARMUP:{n.name}] giving up for this run")
        else:
            ready_nodes.append(n)
        time.sleep(0.3)

    nodes = ready_nodes
    if not nodes:
        print("No drones responded to warmup; exiting.")
        state_listener.stop()
        raise SystemExit(1)

    swarm = TelloSwarm(nodes)
    guard = InterruptGuard(swarm)
    guard.install()

    try:
        # Battery gate
        low = []
        for n in nodes:
            v = n.send("battery?")
            pct = parse_battery_percent(v)
            if pct is None:
                print(f"[CHECK:{n.name}] battery? no-reply")
            else:
                print(f"[CHECK:{n.name}] battery={pct}%")
                if pct < 25:
                    low.append((n.name, pct))
            time.sleep(0.2)
        if low:
            for k, pct in low:
                print(f"[WARN] Battery on {k} below 25% ({pct}%) — aborting.")
            raise SystemExit(1)

        # Start show LEDs
        swarm.led_all(255, 0, 0); time.sleep(0.5)
        swarm.led_all(0, 0, 255); time.sleep(0.5)
        swarm.led_all(0, 255, 0); time.sleep(0.5)

        # Takeoff with KA
        if not NO_FLY:
            swarm.start_keepalive(period_s=KEEPALIVE_S)
            for n in nodes:
                with n.busy_section():
                    n.send("command"); time.sleep(0.15)
                    r = n.send("takeoff")
                    if not (r and "ok" in r.lower()):
                        time.sleep(0.6)
                        n.send("command"); time.sleep(0.15)
                        n.send("takeoff")
                time.sleep(1.0)

        ps = PlanState([n.name for n in nodes])

        cctv = None
        wave_thread = None

        if ENABLE_CCTV:
            cctv = CCTV(nodes, state_listener, base_port=VIDEO_BASE_PORT)
            cctv.start()
            if RUN_WAVE:
                wave_thread = threading.Thread(
                    target=wave_routine,
                    args=(swarm, ps),
                    kwargs=dict(dry_run=NO_FLY, amplitude_cm=40, dwell_s=0.25, spacing_s=0.45, cycles=4, reverse_each_cycle=True),
                    daemon=True,
                )
                wave_thread.start()
            cctv.run_ui()
            if wave_thread and wave_thread.is_alive():
                with contextlib.suppress(Exception):
                    wave_thread.join(timeout=1.0)
        else:
            if RUN_WAVE:
                wave_routine(swarm, ps, dry_run=NO_FLY, amplitude_cm=40, dwell_s=0.25, spacing_s=0.45, cycles=4, reverse_each_cycle=True)
            else:
                print("CCTV disabled and RUN_WAVE=False — holding hover.")
                time.sleep(2.0)

        # Normal landing path (mirrors interrupt guard style)
        if not NO_FLY:
            swarm.send_all("stop"); time.sleep(0.2)
            swarm.rc_all(0, 0, 0, 0); time.sleep(0.2)
            for n in nodes:
                with n.busy_section():
                    n.send("land"); time.sleep(0.8)
            swarm.stop_keepalive()

    except RuntimeError as e:
        print(str(e))
        swarm.led_all(255, 0, 0)
        try:
            swarm.rc_all(0, 0, 0, 0); time.sleep(0.1)
            swarm.send_all("stop"); time.sleep(0.15)
            for n in nodes:
                with n.busy_section():
                    n.send("land"); time.sleep(0.7)
        finally:
            short_red_flash(swarm, seconds=4.0)

    except KeyboardInterrupt:
        pass

    finally:
        with contextlib.suppress(Exception):
            swarm.close()
        with contextlib.suppress(Exception):
            state_listener.stop()
        print("Sockets closed.")

    print("Done.")
