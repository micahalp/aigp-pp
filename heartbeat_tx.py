"""
Periodic MAVLink HEARTBEAT sender.

The AI-GP technical spec requires a minimum 2 Hz heartbeat between client and
simulator. The example previously sent no heartbeat at all, which can cause the
simulator to treat the client as disconnected.
"""

import time
import threading

from pymavlink import mavutil


HEARTBEAT_HZ = 2  # spec minimum


class HeartbeatTX:
    """Background thread that emits a MAVLink HEARTBEAT at HEARTBEAT_HZ."""

    def __init__(self, mavlink_connection, data):
        self.mavlink_conn = mavlink_connection
        self.data = data
        self.thread = None
        self.is_running = False

    @classmethod
    def create_heartbeat_tx(cls, mavlink_connection, data):
        hb = cls(mavlink_connection, data)
        hb.thread = threading.Thread(target=hb._heartbeat_loop, daemon=False)
        hb.is_running = True
        hb.thread.start()
        return hb

    def get_thread_for_join(self):
        self.is_running = False
        return self.thread

    def _heartbeat_loop(self):
        while self.is_running:
            try:
                self.mavlink_conn.mav.heartbeat_send(
                    mavutil.mavlink.MAV_TYPE_GCS,
                    mavutil.mavlink.MAV_AUTOPILOT_INVALID,
                    0, 0, 0,
                )
            except Exception as e:
                print(f"[HeartbeatTX] send failed: {e}", flush=True)
            time.sleep(1.0 / HEARTBEAT_HZ)
