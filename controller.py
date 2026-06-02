import math
import time

import numpy as np
from pymavlink import mavutil


CONTROL_HZ = 50
G = 9.81

ATTITUDE_MASK = (
    mavutil.mavlink.ATTITUDE_TARGET_TYPEMASK_BODY_ROLL_RATE_IGNORE
    | mavutil.mavlink.ATTITUDE_TARGET_TYPEMASK_BODY_PITCH_RATE_IGNORE
)
RATE_MASK = mavutil.mavlink.ATTITUDE_TARGET_TYPEMASK_ATTITUDE_IGNORE


def rpytoquat(roll, pitch, yaw):
    cr = math.cos(roll * 0.5); sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5); sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5);   sy = math.sin(yaw * 0.5)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def wrappi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def fmt(v):
    if v is None:
        return "None"
    try:
        return f"{float(v):+.2f}"
    except (TypeError, ValueError):
        return str(v)


class Controller:
    def __init__(self, simconn, data, systembootms):
        self.simconn = simconn
        self.data = data
        self.systembootms = systembootms

        # PID gains
        self.kpposxy = 0.8
        self.kdposxy = 2.5
        self.kpposz = 2.0
        self.kdposz = 2.0
        self.kiposz = 0.3
        self.kpbank = 4.0
        self.kpyaw = 1.5

        # Limits
        self.maxtilt = math.radians(40.0)
        self.maxhorizaccel = 4.0
        self.maxascentrate = 5.0
        self.maxdescentrate = 4.0
        self.maxyawrate = math.radians(45.0)
        self.maxpqrate = math.radians(60.0)
        self.poserrclip = 10.0
        self.velclip = 8.0
        self.alterrclip = 5.0
        self.integaltclip = 5.0

        # Thrust calibration (F_max/m, measured from liftoff)
        self.maxthrustaccel = 35.0
        self.thrustmin = 0.05
        self.thrustmax = 0.90

        # Liftoff
        self.liftoffduration = 1.5
        self.liftoffthruststart = 0.15
        self.liftoffthrustend = 0.35

        # Trajectory
        self.cruisespeed = 20.0
        self.gatetargetzoffsetfrac = 0.5  # aim at opening center
        self.pursuitlookaheadm = 3.0
        self.lockyawtoengage = True
        self.yawtowardgatemindist = 8.0

        # Engagement / race state
        self.motoridlethreshold = 0.04
        self.raceengaged = False
        self.engaget = None
        self.engagepos = None
        self.engageyaw = 0.0
        self.lastgatesseq = 0
        self.fallbackgateidx = 0
        self.prevgatealong = None
        self.prevgateidx = -1
        self.integalt = 0.0
        self.lastcontrolt = None

        # Logging
        self.lastcmd = "idle"
        self.phase = "INIT"
        self.lastpreracelogt = 0.0
        self.lastflylogt = 0.0
        self.dbgbtarget = (0.0, 0.0)
        self.dbgbactual = (0.0, 0.0)
        self.dbgaccelc = (0.0, 0.0)
        self.dbgc = 0.0
        self.dbgpqrc = (0.0, 0.0, 0.0)

    # ---- public ------------------------------------------------------
    def update(self):
        seq = int(self.data.get('gates_seq', 0))
        if seq != self.lastgatesseq:
            if self.raceengaged:
                print(
                    f"[Controller] gates_seq {self.lastgatesseq} -> {seq}: "
                    f"new race detected, dropping engagement",
                    flush=True,
                )
            self.lastgatesseq = seq
            self.resetracestate()

        if not self.raceengaged:
            if seq == 0:
                self.logprerace(active=False)
            elif self.raceisactive():
                self.engage()
            else:
                self.sendthrottledown()
                self.logprerace(active=True)
            time.sleep(1.0 / CONTROL_HZ)
            return

        self.fly()
        self.logtick()
        time.sleep(1.0 / CONTROL_HZ)

    def arm(self):
        self.simconn.mav.command_long_send(
            self.simconn.target_system,
            self.simconn.target_component,
            mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
            0,
            1, 0, 0, 0, 0, 0, 0,
        )

    def send_sim_reset_command(self):
        self.simconn.mav.command_long_send(
            self.simconn.target_system,
            self.simconn.target_component,
            31000,
            0,
            0, 0, 0, 0, 0, 0, 0,
        )

    def t(self):
        return (time.time() - self.engaget) if self.engaget else 0.0

    # ---- main fly loop ----------------------------------------------
    def fly(self):
        if self.t() < self.liftoffduration:
            frac = self.t() / self.liftoffduration
            thrust = (
                self.liftoffthruststart
                + (self.liftoffthrustend - self.liftoffthruststart) * frac
            )
            self.send_rates(0.0, 0.0, 0.0, thrust)
            self.phase = f"LIFTOFF {frac*100:3.0f}%"
            self.lastcontrolt = time.time()
            return

        gates = self.data.get('gates') or []
        pos_msg = self.data.get('local_position') or {}
        att_msg = self.data.get('attitude') or {}
        if not gates or 'x' not in pos_msg or 'roll' not in att_msg:
            self.phase = "WAIT"
            self.send_rates(0.0, 0.0, 0.0, self.hover_thrust_fraction())
            return

        race = self.data.get('race_status') or {}
        sim_idx = race.get('active_gate_index')
        sim_idx_int = int(sim_idx) if sim_idx is not None else -1
        idx = max(sim_idx_int, self.fallbackgateidx)
        if sim_idx_int > self.fallbackgateidx:
            self.fallbackgateidx = sim_idx_int
            self.prevgatealong = None
        if idx != self.prevgateidx:
            self.prevgatealong = None
            self.prevgateidx = idx
        if idx >= len(gates):
            self.phase = "DONE"
            self.send_rates(0.0, 0.0, 0.0, self.hover_thrust_fraction())
            return

        pos = np.array(
            [pos_msg.get('x', 0.0),
             pos_msg.get('y', 0.0),
             pos_msg.get('z', 0.0)], dtype=float,
        )
        vel = np.array(
            [pos_msg.get('vx', 0.0),
             pos_msg.get('vy', 0.0),
             pos_msg.get('vz', 0.0)], dtype=float,
        )
        roll = float(att_msg.get('roll', 0.0))
        pitch = -float(att_msg.get('pitch', 0.0))  # sim sign flip
        yaw = float(att_msg.get('yaw', 0.0))
        R = self.rotationbodytoworld(roll, pitch, yaw)

        now = time.time()
        if self.lastcontrolt is None:
            dt = 1.0 / CONTROL_HZ
        else:
            dt = max(min(now - self.lastcontrolt, 0.1), 1e-3)
        self.lastcontrolt = now

        pos_t, vel_t, accel_t, yaw_t = self.trajectorytarget(gates, idx, pos)

        accel_xy_c = self.lateralpositioncontrol(
            pos_t[:2], vel_t[:2], accel_t[:2], pos[:2], vel[:2],
        )
        c = self.altitudecontrol(
            pos_t[2], vel_t[2], accel_t[2], pos[2], vel[2], R, dt,
        )
        r_c = self.yawcontrol(yaw_t, yaw)
        p_c, q_c = self.rollpitchcontrol(accel_xy_c, c, R)

        thrust_fraction = float(np.clip(
            c / self.maxthrustaccel, self.thrustmin, self.thrustmax,
        ))
        self.send_rates(
            roll_rate_dps=math.degrees(p_c),
            pitch_rate_dps=math.degrees(q_c),
            yaw_rate_dps=math.degrees(r_c),
            thrust=thrust_fraction,
        )
        self.phase = f"CRUISE g={idx}"
        self.dbgaccelc = (float(accel_xy_c[0]), float(accel_xy_c[1]))
        self.dbgc = float(c)
        self.dbgpqrc = (float(p_c), float(q_c), float(r_c))

        if idx < len(gates) and self.fallbackgateidx == idx:
            crossed, perp, clean = self.checkgateplanecrossing(
                pos, gates, idx,
            )
            if crossed:
                tag = "CLEAN" if clean else "MISS "
                self.fallbackgateidx += 1
                self.integalt = 0.0
                self.prevgatealong = None
                print(
                    f"[Controller] gate {idx} {tag} perp={perp:4.2f}m"
                    f" -> advance to {self.fallbackgateidx}",
                    flush=True,
                )

    # ---- trajectory: pure-pursuit waypoint ---------------------------
    def trajectorytarget(self, gates, idx, pos):
        """Aim at a virtual waypoint `lookahead` m past the current gate
        along the exit direction. Keeps vel_t pointing toward the gate
        when far, and along the exit when near, so we don't brake at
        the gate plane or fight the position-error term."""
        gate_pos = np.asarray(gates[idx]['position'], dtype=float)
        gate_h = float(gates[idx].get('height', 2.7))
        pos_t = gate_pos.copy()
        pos_t[2] -= self.gatetargetzoffsetfrac * gate_h

        if idx + 1 < len(gates):
            nxt = np.asarray(gates[idx + 1]['position'], dtype=float).copy()
            nxt[2] -= self.gatetargetzoffsetfrac * float(
                gates[idx + 1].get('height', 2.7)
            )
            exit_vec = nxt - pos_t
        elif idx > 0:
            prv = np.asarray(gates[idx - 1]['position'], dtype=float).copy()
            prv[2] -= self.gatetargetzoffsetfrac * float(
                gates[idx - 1].get('height', 2.7)
            )
            exit_vec = pos_t - prv
        else:
            exit_vec = pos_t - pos

        e_norm = float(np.linalg.norm(exit_vec))
        exit_dir = exit_vec / e_norm if e_norm > 1e-3 else np.zeros(3)

        waypoint = pos_t + self.pursuitlookaheadm * exit_dir
        to_wp = waypoint - pos
        w_dist = float(np.linalg.norm(to_wp))
        vel_t = (to_wp / w_dist) * self.cruisespeed if w_dist > 1e-3 else np.zeros(3)
        accel_t = np.zeros(3)

        if self.lockyawtoengage:
            yaw_t = self.engageyaw
        else:
            dx = float(pos_t[0] - pos[0])
            dy = float(pos_t[1] - pos[1])
            if math.hypot(dx, dy) > self.yawtowardgatemindist:
                yaw_t = math.atan2(dy, dx)
            else:
                yaw_t = self.engageyaw
        return pos_t, vel_t, accel_t, yaw_t

    def checkgateplanecrossing(self, pos, gates, idx):
        gate_pos = np.asarray(gates[idx]['position'], dtype=float)
        if idx + 1 < len(gates):
            fwd = np.asarray(gates[idx + 1]['position'], dtype=float) - gate_pos
        elif idx > 0:
            fwd = gate_pos - np.asarray(gates[idx - 1]['position'], dtype=float)
        else:
            return False, 0.0, False

        fwd_norm = float(np.linalg.norm(fwd))
        if fwd_norm < 1e-3:
            return False, 0.0, False
        fwd_unit = fwd / fwd_norm

        along = float(np.dot(pos - gate_pos, fwd_unit))
        prev = self.prevgatealong
        self.prevgatealong = along

        height = float(gates[idx].get('height', 2.7))
        width = float(gates[idx].get('width', 2.0))
        opening_center = gate_pos.copy()
        opening_center[2] -= 0.5 * height
        rel = pos - opening_center
        perp_vec = rel - np.dot(rel, fwd_unit) * fwd_unit
        perp_dist = float(np.linalg.norm(perp_vec))

        if prev is None:
            return False, perp_dist, False
        if not (prev < 0.0 <= along):
            return False, perp_dist, False

        half_extent = 0.5 * max(width, height, 1.0)
        return True, perp_dist, perp_dist <= half_extent

    # ---- cascade controllers ----------------------------------------
    def lateralpositioncontrol(
        self, pos_t_xy, vel_t_xy, accel_t_xy, pos_xy, vel_xy,
    ):
        err = np.clip(pos_t_xy - pos_xy, -self.poserrclip, self.poserrclip)
        err_dot = np.clip(vel_t_xy - vel_xy, -self.velclip, self.velclip)
        accel_c = self.kpposxy * err + self.kdposxy * err_dot + accel_t_xy
        return np.clip(accel_c, -self.maxhorizaccel, self.maxhorizaccel)

    def altitudecontrol(self, z_t, z_dot_t, z_ddot_t, z, z_dot, R, dt):
        z_err = float(np.clip(z_t - z, -self.alterrclip, self.alterrclip))
        z_dot_c = float(np.clip(
            self.kpposz * z_err + z_dot_t,
            -self.maxascentrate, self.maxdescentrate,
        ))
        z_dot_err = z_dot_c - z_dot

        integ_prev = self.integalt
        self.integalt = float(np.clip(
            self.integalt + z_err * dt,
            -self.integaltclip, self.integaltclip,
        ))

        u1_bar = (
            self.kdposz * z_dot_err
            + z_ddot_t
            + self.kiposz * self.integalt
        )

        R22 = float(R[2, 2])
        if abs(R22) < 0.3:
            R22 = math.copysign(0.3, R22) if R22 != 0.0 else 0.3

        # Clip u1_bar to the range physically achievable by thrust. If
        # c goes negative, the bank controller's b_target = -accel/c
        # flips sign and the cascade inverts.
        c_min = self.maxthrustaccel * self.thrustmin
        c_max = self.maxthrustaccel * self.thrustmax
        if R22 > 0:
            u1_min, u1_max = G - c_max * R22, G - c_min * R22
        else:
            u1_min, u1_max = G - c_min * R22, G - c_max * R22

        if u1_bar < u1_min or u1_bar > u1_max:
            self.integalt = integ_prev  # anti-windup
            u1_bar = float(np.clip(u1_bar, u1_min, u1_max))

        c = (G - u1_bar) / R22
        return float(np.clip(c, c_min, c_max))

    def yawcontrol(self, yaw_t, yaw):
        r_c = self.kpyaw * wrappi(yaw_t - yaw)
        return float(np.clip(r_c, -self.maxyawrate, self.maxyawrate))

    def rollpitchcontrol(self, accel_xy_c, c, R):
        if c <= 1e-3:
            return 0.0, 0.0

        b_x_target = float(np.clip(
            -accel_xy_c[0] / c, -self.maxtilt, self.maxtilt,
        ))
        b_y_target = float(np.clip(
            -accel_xy_c[1] / c, -self.maxtilt, self.maxtilt,
        ))
        b_x, b_y = float(R[0, 2]), float(R[1, 2])
        b_x_c_dot = self.kpbank * (b_x_target - b_x)
        b_y_c_dot = self.kpbank * (b_y_target - b_y)

        R22 = float(R[2, 2])
        if abs(R22) < 0.3:
            R22 = math.copysign(0.3, R22) if R22 != 0.0 else 0.3

        p_c = (R[1, 0] * b_x_c_dot - R[0, 0] * b_y_c_dot) / R22
        q_c = (R[1, 1] * b_x_c_dot - R[0, 1] * b_y_c_dot) / R22
        p_c = float(np.clip(p_c, -self.maxpqrate, self.maxpqrate))
        q_c = float(np.clip(q_c, -self.maxpqrate, self.maxpqrate))

        self.dbgbtarget = (b_x_target, b_y_target)
        self.dbgbactual = (b_x, b_y)
        return p_c, q_c

    @staticmethod
    def rotationbodytoworld(roll, pitch, yaw):
        """ZYX intrinsic, body->world. Feed sign-corrected pitch."""
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        return np.array([
            [cy * cp,  cy * sp * sr - sy * cr,  cy * sp * cr + sy * sr],
            [sy * cp,  sy * sp * sr + cy * cr,  sy * sp * cr - cy * sr],
            [-sp,      cp * sr,                 cp * cr               ],
        ])

    def hover_thrust_fraction(self):
        return float(np.clip(
            G / self.maxthrustaccel, self.thrustmin, self.thrustmax,
        ))

    # ---- manual flight helpers --------------------------------------
    def hover(self, thrust=None):
        self.send_attitude(roll_deg=0.0, pitch_deg=0.0, thrust=thrust)

    def ascend(self, boost=0.05):
        self.send_attitude(
            roll_deg=0.0, pitch_deg=0.0,
            thrust=self.hover_thrust_fraction() + boost,
        )

    def descend(self, drop=0.05):
        self.send_attitude(
            roll_deg=0.0, pitch_deg=0.0,
            thrust=self.hover_thrust_fraction() - drop,
        )

    def tilt_forward(self, deg=5.0, thrust=None):
        self.send_attitude(roll_deg=0.0, pitch_deg=-deg, thrust=thrust)

    def tilt_backward(self, deg=5.0, thrust=None):
        self.send_attitude(roll_deg=0.0, pitch_deg=+deg, thrust=thrust)

    def tilt_right(self, deg=5.0, thrust=None):
        self.send_attitude(roll_deg=+deg, pitch_deg=0.0, thrust=thrust)

    def tilt_left(self, deg=5.0, thrust=None):
        self.send_attitude(roll_deg=-deg, pitch_deg=0.0, thrust=thrust)

    def yaw_rate(self, deg_per_sec, thrust=None):
        self.send_rates(
            roll_rate_dps=0.0, pitch_rate_dps=0.0,
            yaw_rate_dps=deg_per_sec, thrust=thrust,
        )

    # ---- low-level send ---------------------------------------------
    def send_attitude(self, roll_deg=0.0, pitch_deg=0.0, yaw_deg=None,
                      thrust=None):
        if thrust is None:
            thrust = self.hover_thrust_fraction()
        if yaw_deg is None:
            att = self.data.get('attitude') or {}
            yaw = float(att.get('yaw', self.engageyaw))
        else:
            yaw = math.radians(yaw_deg)
        self.mavattitude(
            math.radians(roll_deg), math.radians(pitch_deg), yaw, float(thrust),
        )
        self.lastcmd = (
            f"att r={roll_deg:+.1f} p={pitch_deg:+.1f} "
            f"y={math.degrees(yaw):+.1f} thr={thrust:.2f}"
        )

    def send_rates(self, roll_rate_dps=0.0, pitch_rate_dps=0.0,
                   yaw_rate_dps=0.0, thrust=None):
        if thrust is None:
            thrust = self.hover_thrust_fraction()
        self.mavrates(
            math.radians(roll_rate_dps),
            math.radians(pitch_rate_dps),
            math.radians(-yaw_rate_dps),  # sim sign flip
            float(thrust),
        )
        self.lastcmd = (
            f"rate rr={roll_rate_dps:+.0f} pr={pitch_rate_dps:+.0f} "
            f"yr={yaw_rate_dps:+.0f} thr={thrust:.2f}"
        )

    # ---- race state -------------------------------------------------
    def resetracestate(self):
        self.raceengaged = False
        self.engaget = None
        self.engagepos = None
        self.fallbackgateidx = 0
        self.prevgatealong = None
        self.prevgateidx = -1
        self.phase = "INIT"
        self.integalt = 0.0
        self.lastcontrolt = None

    def raceisactive(self):
        """Sim has handed us flight control. Heartbeat alone is not
        enough; the sim idles motors at ~0.05 once it releases."""
        race = self.data.get('race_status') or {}
        hb = self.data.get('heartbeat') or {}
        motors = self.data.get('motor_output') or {}
        if not hb.get('armed'):
            return False
        rs = race.get('race_start_boot_time_ms')
        sb = race.get('sim_boot_time_ms')
        rf = race.get('race_finish_time_ns')
        if rs is None or rs <= 0:
            return False
        if sb is None or sb < rs:
            return False
        if rf is not None and rf > 0:
            return False
        if not motors:
            return False
        motor_vals = [
            float(motors.get(k, 0.0)) for k in ('fl', 'fr', 'bl', 'br')
        ]
        return max(motor_vals) >= self.motoridlethreshold

    def engage(self):
        pos_msg = self.data.get('local_position') or {}
        att_msg = self.data.get('attitude') or {}
        self.engagepos = np.array(
            [
                float(pos_msg.get('x', 0.0)),
                float(pos_msg.get('y', 0.0)),
                float(pos_msg.get('z', 0.0)),
            ],
            dtype=float,
        )
        self.engageyaw = float(att_msg.get('yaw', 0.0))
        self.engaget = time.time()
        self.raceengaged = True
        self.integalt = 0.0
        self.lastcontrolt = None
        self.dumpengage()

    def dumpengage(self):
        gates = self.data.get('gates') or []
        att = self.data.get('attitude') or {}
        print("=" * 72, flush=True)
        print(
            f"[ENGAGE] pos=({self.engagepos[0]:+.2f},"
            f"{self.engagepos[1]:+.2f},{self.engagepos[2]:+.2f})  "
            f"yaw={math.degrees(self.engageyaw):+.1f} deg  "
            f"roll={math.degrees(att.get('roll', 0.0)):+.1f}  "
            f"pitch={math.degrees(att.get('pitch', 0.0)):+.1f}  "
            f"({len(gates)} gates known)",
            flush=True,
        )
        for g in gates[:6]:
            gp = g['position']
            d = gp - self.engagepos
            r = float(np.linalg.norm(d))
            w = float(g.get('width', 0.0))
            h = float(g.get('height', 0.0))
            print(
                f"[ENGAGE] gate {g['gate_id']:>2d}  pos=({gp[0]:+6.2f},"
                f"{gp[1]:+6.2f},{gp[2]:+6.2f})  delta=({d[0]:+5.2f},"
                f"{d[1]:+5.2f},{d[2]:+5.2f})  range={r:5.2f}m  "
                f"WxH={w:.1f}x{h:.1f}m",
                flush=True,
            )
        if len(gates) > 6:
            print(f"[ENGAGE] ... {len(gates) - 6} more gates not shown", flush=True)
        print("=" * 72, flush=True)

    # ---- mavlink I/O ------------------------------------------------
    def mavattitude(self, roll, pitch, yaw, thrust, yaw_rate=0.0):
        q = rpytoquat(roll, pitch, yaw)
        # Pick shortest-path rotation
        odom = self.data.get('odometry') or {}
        if 'qw' in odom:
            q_curr = (
                float(odom['qw']), float(odom['qx']),
                float(odom['qy']), float(odom['qz']),
            )
            dot = (q[0] * q_curr[0] + q[1] * q_curr[1]
                   + q[2] * q_curr[2] + q[3] * q_curr[3])
            if dot < 0.0:
                q = [-x for x in q]
        now_ms = int(time.time() * 1000)
        self.simconn.mav.set_attitude_target_send(
            now_ms - self.systembootms,
            self.simconn.target_system,
            self.simconn.target_component,
            ATTITUDE_MASK,
            q,
            0.0, 0.0, float(yaw_rate),
            float(thrust),
        )

    def mavrates(self, roll_rate, pitch_rate, yaw_rate, thrust):
        now_ms = int(time.time() * 1000)
        self.simconn.mav.set_attitude_target_send(
            now_ms - self.systembootms,
            self.simconn.target_system,
            self.simconn.target_component,
            RATE_MASK,
            [1.0, 0.0, 0.0, 0.0],
            float(roll_rate),
            float(pitch_rate),
            float(yaw_rate),
            float(thrust),
        )

    def sendthrottledown(self):
        att = self.data.get('attitude') or {}
        yaw = float(att.get('yaw', 0.0))
        self.mavattitude(0.0, 0.0, yaw, 0.0)

    # ---- logging ----------------------------------------------------
    def fmtmotors(self):
        motors = self.data.get('motor_output')
        if not motors:
            return "motors=[]"
        vals = [float(motors.get(k, 0.0)) for k in ('fl', 'fr', 'bl', 'br')]
        return "motors=(" + ",".join(f"{v:+.2f}" for v in vals) + ")"

    def logprerace(self, active):
        now = time.time()
        if now - self.lastpreracelogt < 1.0:
            return
        self.lastpreracelogt = now
        race = self.data.get('race_status') or {}
        hb = self.data.get('heartbeat') or {}
        pos = self.data.get('local_position') or {}
        tag = "[throttle-down]" if active else "[waiting-for-track]"
        print(
            f"{tag} armed={hb.get('armed')} sys_status={hb.get('system_status')} "
            f"sb={race.get('sim_boot_time_ms')} rs={race.get('race_start_boot_time_ms')} "
            f"rf={race.get('race_finish_time_ns')} "
            f"pos=({fmt(pos.get('x'))},{fmt(pos.get('y'))},{fmt(pos.get('z'))}) "
            f"{self.fmtmotors()}",
            flush=True,
        )

    def logtick(self):
        now = time.time()
        if now - self.lastflylogt < 0.2:
            return
        self.lastflylogt = now

        pos_msg = self.data.get('local_position') or {}
        px = float(pos_msg.get('x', 0.0))
        py = float(pos_msg.get('y', 0.0))
        pz = float(pos_msg.get('z', 0.0))
        vx = float(pos_msg.get('vx', 0.0))
        vy = float(pos_msg.get('vy', 0.0))
        vz = float(pos_msg.get('vz', 0.0))
        sv = math.sqrt(vx * vx + vy * vy + vz * vz)

        att = self.data.get('attitude') or {}
        roll = math.degrees(float(att.get('roll', 0.0)))
        pitch = math.degrees(-float(att.get('pitch', 0.0)))
        yaw = math.degrees(float(att.get('yaw', 0.0)))
        yawspd = math.degrees(float(att.get('yawspeed', 0.0)))

        gates = self.data.get('gates') or []
        race = self.data.get('race_status') or {}
        sim_idx = race.get('active_gate_index')
        idx = (
            int(sim_idx)
            if (sim_idx is not None and sim_idx >= 0)
            else self.fallbackgateidx
        )
        gate_str = ""
        if gates and 0 <= idx < len(gates):
            tgt = gates[idx]['position']
            gate_h = float(gates[idx].get('height', 2.7))
            tgt_z = float(tgt[2]) - self.gatetargetzoffsetfrac * gate_h
            dx = float(tgt[0]) - px
            dy = float(tgt[1]) - py
            dz = tgt_z - pz
            gate_str = (
                f" gate{idx}=({dx:+6.2f},{dy:+6.2f},{dz:+6.2f}) "
                f"d={math.sqrt(dx*dx+dy*dy+dz*dz):5.2f}m"
            )

        bxt, byt = self.dbgbtarget
        bxa, bya = self.dbgbactual
        axc, ayc = self.dbgaccelc
        pc, qc, rc = self.dbgpqrc
        cascade = (
            f"accel_c=({axc:+5.2f},{ayc:+5.2f}) c={self.dbgc:5.2f} "
            f"b=({bxt:+.2f}/{bxa:+.2f},{byt:+.2f}/{bya:+.2f}) "
            f"pqr_c=({math.degrees(pc):+5.0f},"
            f"{math.degrees(qc):+5.0f},"
            f"{math.degrees(rc):+5.0f})deg/s "
            f"integ_z={self.integalt:+5.2f}"
        )

        print(
            f"[{self.phase}] t={self.t():5.2f}s "
            f"pos=({px:+6.2f},{py:+6.2f},{pz:+6.2f}) "
            f"v=({vx:+5.2f},{vy:+5.2f},{vz:+5.2f}) |v|={sv:4.2f}"
            f"{gate_str} "
            f"att=(r{roll:+5.1f},p{pitch:+5.1f},y{yaw:+6.1f}) "
            f"yawspd={yawspd:+5.0f}deg/s "
            f"{self.fmtmotors()}  {cascade}  cmd={self.lastcmd}",
            flush=True,
        )
