import numpy as np
import json

# ---------------------------------------------------------------------------
# Observation layout
# [0]  lateral_to_left
# [1]  lateral_to_right
# [2]  heading_diff
# [3]  speed
# [4]  steering
# [5]  last_action steering
# [6]  last_action throttle
# [7]  yaw_rate
# [8]  lateral pos in lane
#
# Navigation:
# [9]  ckpt1 forward projection
# [10] ckpt1 side projection
# [11] ckpt1 radius
# [12] ckpt1 clockwise
# [13] ckpt1 angle
# [14] ckpt2 forward projection
# [15] ckpt2 side projection
# [16] ckpt2 radius
# [17] ckpt2 clockwise
# [18] ckpt2 angle
#
# [19:259] lidar rays
# ---------------------------------------------------------------------------

LIDAR_START = 19
LIDAR_COUNT = 240

MAX_SPEED_STRAIGHT = 0.60
MAX_SPEED_TURN = 0.40
MAX_SPEED_RECOVERY = 0.30
MAX_SPEED_DANGER = 0.16

SPEED_KP = 1.20

# Lidar sectors
FRONT_WIDTH = 18
FRONT_SIDE_WIDTH = 28
SIDE_WIDTH = 40

# Safety distances
DANGER_DIST = 0.11
CAUTION_DIST = 0.30
ROAD_EDGE_CAUTION = 0.25
ROAD_EDGE_DANGER = 0.14
ROAD_EDGE_RELEASE = 0.29

YAW_DAMP_GAIN = 0.65

# Steering
STEER_MAX = 0.60
SMOOTH = 0.35

# Throttle
THROTTLE_CRUISE = 0.40
THROTTLE_CAUTION = 0.18
THROTTLE_BRAKE = -0.55

# Navigation
NAV_TURN_STEER = 0.25

# Debug
DEBUG = False
DEBUG_EVERY = 5                 # print one full telemetry line every 5 steps
DEBUG_EVENT_WARNINGS = False    # print extra warnings for suspicious behavior
DEBUG_RAW_OBS = False           # set True only if I ask for it; huge output
DEBUG_FULL_LIDAR = False        # set True only if I ask for it; very huge output


class TeacherSolution:
    def __init__(self, game):
        self._game = game
        self._prev_steer = 0.0
        self._step = 0
        self._last_cmd = "forward"
        self._prev_boundary_error = 0.0
        self._edge_recovering = False
        self._prev_road_center_error = 0.0

    @property
    def config(self):
        return {"image_observation": False}

    def _lidar_regions(self, obs):
        lidar = obs[LIDAR_START:LIDAR_START + LIDAR_COUNT]
        n = LIDAR_COUNT

        front = np.concatenate([
            lidar[:FRONT_WIDTH],
            lidar[n - FRONT_WIDTH:]
        ])

        front_right = lidar[FRONT_WIDTH:FRONT_WIDTH + FRONT_SIDE_WIDTH]

        right = lidar[
            FRONT_WIDTH + FRONT_SIDE_WIDTH:
            FRONT_WIDTH + FRONT_SIDE_WIDTH + SIDE_WIDTH
        ]

        front_left = lidar[
            n - FRONT_WIDTH - FRONT_SIDE_WIDTH:
            n - FRONT_WIDTH
        ]

        left = lidar[
            n - FRONT_WIDTH - FRONT_SIDE_WIDTH - SIDE_WIDTH:
            n - FRONT_WIDTH - FRONT_SIDE_WIDTH
        ]

        return {
            "front": float(np.min(front)),
            "front_left": float(np.min(front_left)),
            "front_right": float(np.min(front_right)),
            "left": float(np.min(left)),
            "right": float(np.min(right)),
            "front_mean": float(np.mean(front)),
            "front_left_mean": float(np.mean(front_left)),
            "front_right_mean": float(np.mean(front_right)),
            "left_mean": float(np.mean(left)),
            "right_mean": float(np.mean(right)),
            "raw": lidar,
        }

    def _debug_print(self, payload):
        print("[TEL] " + json.dumps(payload, separators=(",", ":")))

    def do_iteration(self, simulator_output, user_input=None):
        obs = simulator_output.get("observation", None)
        info = simulator_output.get("info", {}) or {}

        if not isinstance(obs, np.ndarray) or len(obs) < 259:
            return user_input if user_input is not None else [0.0, 0.25]

        # -------------------------------------------------------------------
        # Raw state
        # -------------------------------------------------------------------
        left_boundary = float(obs[0])
        right_boundary = float(obs[1])
        heading = float(obs[2])
        speed = float(obs[3])
        current_steering = float(obs[4])
        last_action_steer = float(obs[5])
        last_action_throttle = float(obs[6])
        yaw_rate = float(obs[7])
        lateral = float(obs[8])

        ckpt1_forward = float(obs[9])
        ckpt1_side = float(obs[10])
        ckpt1_radius = float(obs[11])
        ckpt1_clockwise = float(obs[12])
        ckpt1_angle = float(obs[13])

        ckpt2_forward = float(obs[14])
        ckpt2_side = float(obs[15])
        ckpt2_radius = float(obs[16])
        ckpt2_clockwise = float(obs[17])
        ckpt2_angle = float(obs[18])

        # -------------------------------------------------------------------
        # Navigation command
        # -------------------------------------------------------------------
        cmd = str(info.get("navigation_command", "forward")).lower()
         # -------------------------------------------------------------------
        # Camera perception / future-risk input
        # -------------------------------------------------------------------
        perception = info.get("perception") or {}

        perception_available = isinstance(perception, dict) and bool(perception)

        perception_best_action = perception.get("best_action")
        perception_action_risks = perception.get("action_risks", {}) or {}

        perception_go_risk = float(perception_action_risks.get("go", 0.0))
        perception_max_ego_iou = float(perception.get("max_ego_iou", 0.0) or 0.0)
        perception_danger = bool(perception.get("danger", False))
        ##
        if cmd != self._last_cmd:
            print(
                f"\n[NAV_CHANGE] step={self._step} "
                f"{self._last_cmd} -> {cmd} "
                f"lat={lateral:.3f} hd={heading:.3f} "
                f"leftB={left_boundary:.3f} rightB={right_boundary:.3f}"
            )
            self._last_cmd = cmd

        # -------------------------------------------------------------------
        # Lidar
        # -------------------------------------------------------------------
        lidar = self._lidar_regions(obs)

        min_front = lidar["front"]
        min_front_left = lidar["front_left"]
        min_front_right = lidar["front_right"]
        min_left = lidar["left"]
        min_right = lidar["right"]

        # -------------------------------------------------------------------
        # 1. Lane keeping
        # -------------------------------------------------------------------
                # -------------------------------------------------------------------
        # 1. Lane keeping
        # -------------------------------------------------------------------
        road_width = max(left_boundary + right_boundary, 1e-6)

        boundary_error = (left_boundary - right_boundary) / road_width
        boundary_rate = boundary_error - self._prev_boundary_error

        CENTER_DEADBAND = 0.04
        if abs(boundary_error) < CENTER_DEADBAND:
            effective_error = 0.0
        else:
            effective_error = np.sign(boundary_error) * (
                abs(boundary_error) - CENTER_DEADBAND
            )

        lane_lateral_raw = (
            effective_error * 0.34 +
            boundary_rate * 0.25
        )
        lane_lateral = float(np.clip(lane_lateral_raw, -0.20, 0.20))

        yaw_damp_s = float(np.clip(-yaw_rate * 0.45, -0.10, 0.10))

        lane_heading_raw = 0.0
        lane_heading = 0.0

        lane_s = lane_lateral + yaw_damp_s

        self._prev_boundary_error = boundary_error

        # -------------------------------------------------------------------
        # 2. Navigation
        # -------------------------------------------------------------------
        if cmd == "left":
            nav_s = NAV_TURN_STEER
        elif cmd == "right":
            nav_s = -NAV_TURN_STEER
        else:
            nav_s = 0.0

        # -------------------------------------------------------------------
        # 3. Road-edge protection
        # -------------------------------------------------------------------
        edge_left_urg = 0.0
        edge_right_urg = 0.0
        edge_left_component = 0.0
        edge_right_component = 0.0

        if left_boundary < ROAD_EDGE_CAUTION:
            edge_left_urg = (ROAD_EDGE_CAUTION - left_boundary) / ROAD_EDGE_CAUTION
            edge_left_component = -0.70 * edge_left_urg

        if right_boundary < ROAD_EDGE_CAUTION:
            edge_right_urg = (ROAD_EDGE_CAUTION - right_boundary) / ROAD_EDGE_CAUTION
            edge_right_component = +0.70 * edge_right_urg

        edge_s = edge_left_component + edge_right_component
        edge_s = float(np.clip(edge_s, -0.70, 0.70))
        min_edge = min(left_boundary, right_boundary)

        CENTER_RELEASE_ERROR = 0.10

        if min_edge < ROAD_EDGE_CAUTION:
            self._edge_recovering = True

        # Stop special edge recovery once we are back near the road center
        if abs(boundary_error) < CENTER_RELEASE_ERROR:
            self._edge_recovering = False

        near_edge = self._edge_recovering
        danger_edge = min_edge < ROAD_EDGE_DANGER
        # -------------------------------------------------------------------
        # 4. Collision avoidance
        # -------------------------------------------------------------------
        avoid_s = 0.0
        avoid_urg = 0.0
        chosen_avoid_side = "none"

        closest_vehicle = min(min_front, min_front_left, min_front_right)

        left_open = min_front_left + min_left
        right_open = min_front_right + min_right

        can_go_left = left_boundary > ROAD_EDGE_CAUTION
        can_go_right = right_boundary > ROAD_EDGE_CAUTION

        if closest_vehicle < CAUTION_DIST:
            avoid_urg = (CAUTION_DIST - closest_vehicle) / CAUTION_DIST

            if can_go_left and can_go_right:
                if left_open > right_open:
                    avoid_s = +0.50
                    chosen_avoid_side = "left"
                else:
                    avoid_s = -0.50
                    chosen_avoid_side = "right"
            elif can_go_left:
                avoid_s = +0.50
                chosen_avoid_side = "left_only"
            elif can_go_right:
                avoid_s = -0.50
                chosen_avoid_side = "right_only"
            else:
                avoid_s = 0.0
                chosen_avoid_side = "blocked_both"

            avoid_s *= avoid_urg

        avoid_s = float(np.clip(avoid_s, -0.55, 0.55))

        # -------------------------------------------------------------------
        # 5. Steering merge
        # -------------------------------------------------------------------
        if danger_edge:
            merge_mode = "edge_emergency"
            w_avoid, w_edge, w_lane, w_nav = 0.00, 0.80, 0.20, 0.00

        elif near_edge:
            merge_mode = "edge_recovery"
            w_avoid, w_edge, w_lane, w_nav = 0.00, 0.65, 0.35, 0.00

        elif avoid_urg > 0.65:
            merge_mode = "high_avoidance"
            w_avoid, w_edge, w_lane, w_nav = 0.65, 0.10, 0.25, 0.00

        elif avoid_urg > 0.25:
            merge_mode = "medium_avoidance"
            w_avoid, w_edge, w_lane, w_nav = 0.40, 0.20, 0.30, 0.10

        else:
            merge_mode = "normal"
            w_avoid, w_edge, w_lane, w_nav = 0.00, 0.20, 0.65, 0.15

        contrib_avoid = avoid_s * w_avoid
        contrib_edge = edge_s * w_edge
        contrib_lane = lane_s * w_lane
        contrib_nav = nav_s * w_nav

        steer_raw_unclipped = (
            contrib_avoid +
            contrib_edge +
            contrib_lane +
            contrib_nav
        )

        steer_raw = float(np.clip(
            steer_raw_unclipped,
            -STEER_MAX,
            STEER_MAX
        ))

        steer_before_smoothing = steer_raw
        steer = SMOOTH * self._prev_steer + (1.0 - SMOOTH) * steer_raw
        steer = float(np.clip(steer, -STEER_MAX, STEER_MAX))

        smoothing_lag = steer_raw - steer

        # -------------------------------------------------------------------
        # 6. Throttle
        # -------------------------------------------------------------------
        turning = cmd in ("left", "right")

        # Camera-based safety flags
        camera_stop = (
            perception_danger
            or perception_best_action == "stop"
            or perception_max_ego_iou >= 0.08
        )

        camera_brake = (
            camera_stop
            or perception_best_action == "brake"
            or perception_go_risk >= 0.08
        )

        camera_slow = (
            camera_brake
            or perception_best_action == "slow_down"
            or perception_go_risk >= 0.03
        )

        # Base throttle from lidar distance
        if camera_stop:
            throttle_base_mode = "camera_stop"
            throttle_base = -0.80

        elif camera_brake:
            throttle_base_mode = "camera_brake"
            throttle_base = -0.60

        elif min_front < DANGER_DIST:
            throttle_base_mode = "brake"
            throttle_base = THROTTLE_BRAKE

        elif min_front < CAUTION_DIST:
            throttle_base_mode = "caution"
            t = (min_front - DANGER_DIST) / (CAUTION_DIST - DANGER_DIST)
            throttle_base = THROTTLE_CAUTION + t * (
                THROTTLE_CRUISE - THROTTLE_CAUTION
            )

        else:
            throttle_base_mode = "cruise"
            throttle_base = THROTTLE_CRUISE

        # Dynamic speed target
        if camera_stop:
            target_speed = 0.0

        elif camera_brake:
            target_speed = 0.10

        elif camera_slow:
            target_speed = min(MAX_SPEED_RECOVERY, 0.22)

        elif danger_edge or min_front < DANGER_DIST or avoid_urg > 0.65:
            target_speed = MAX_SPEED_DANGER

        elif near_edge or avoid_urg > 0.25:
            target_speed = MAX_SPEED_RECOVERY

        elif turning:
            target_speed = MAX_SPEED_TURN

        else:
            target_speed = MAX_SPEED_STRAIGHT

        # Closed-loop speed controller
        speed_error = target_speed - speed
        speed_cap_throttle = SPEED_KP * speed_error
        speed_cap_throttle = float(np.clip(
            speed_cap_throttle,
            THROTTLE_BRAKE,
            THROTTLE_CRUISE
        ))

        # Existing stability slowdowns
        steer_slowdown = 1.0 - 0.45 * abs(steer)
        lane_error = abs(boundary_error)
        lane_slowdown = 1.0 - 0.40 * min(lane_error, 1.0)
        turn_slowdown = 0.82 if turning else 1.0

        throttle_from_driving = (
            throttle_base *
            steer_slowdown *
            lane_slowdown *
            turn_slowdown
        )

        # The speed cap is allowed to reduce throttle or apply braking
        throttle_unclipped = min(throttle_from_driving, speed_cap_throttle)

        throttle = float(np.clip(
            throttle_unclipped,
            THROTTLE_BRAKE,
            THROTTLE_CRUISE
        ))
        # -------------------------------------------------------------------
        # 7. Detailed telemetry
        # -------------------------------------------------------------------
        if DEBUG and self._step % DEBUG_EVERY == 0:
            if self._step % 30 == 0:
                print(
                    f"[MAP_LANE] step={self._step} "
                    f"lat_m={info.get('lane_lateral_m', 999):+.3f} "
                    f"width={info.get('lane_width_m', 999):.3f} "
                    f"lane_s={lane_s:+.3f}"
                )
            payload = {
                "step": self._step,
                "cmd": cmd,

                "state": {
                    "left_boundary": round(left_boundary, 4),
                    "right_boundary": round(right_boundary, 4),
                    "lateral": round(lateral, 4),
                    "heading": round(heading, 4),
                    "speed": round(speed, 4),
                    "yaw_rate": round(yaw_rate, 4),
                    "obs_steering": round(current_steering, 4),
                    "last_action_steer": round(last_action_steer, 4),
                    "last_action_throttle": round(last_action_throttle, 4),
                    "target_speed": round(target_speed, 4),
                    "speed_error": round(speed_error, 4),
                    "speed_cap_throttle": round(speed_cap_throttle, 4),
                },

                "nav_geometry": {
                    "ckpt1_forward": round(ckpt1_forward, 4),
                    "ckpt1_side": round(ckpt1_side, 4),
                    "ckpt1_radius": round(ckpt1_radius, 4),
                    "ckpt1_clockwise": round(ckpt1_clockwise, 4),
                    "ckpt1_angle": round(ckpt1_angle, 4),
                    "ckpt2_forward": round(ckpt2_forward, 4),
                    "ckpt2_side": round(ckpt2_side, 4),
                    "ckpt2_radius": round(ckpt2_radius, 4),
                    "ckpt2_clockwise": round(ckpt2_clockwise, 4),
                    "ckpt2_angle": round(ckpt2_angle, 4),
                },

                "lidar_min": {
                    "front": round(min_front, 4),
                    "front_left": round(min_front_left, 4),
                    "front_right": round(min_front_right, 4),
                    "left": round(min_left, 4),
                    "right": round(min_right, 4),
                },

                "lidar_mean": {
                    "front": round(lidar["front_mean"], 4),
                    "front_left": round(lidar["front_left_mean"], 4),
                    "front_right": round(lidar["front_right_mean"], 4),
                    "left": round(lidar["left_mean"], 4),
                    "right": round(lidar["right_mean"], 4),
                },

                "lane": {
                    "lane_lateral_raw": round(lane_lateral_raw, 4),
                    "lane_lateral": round(lane_lateral, 4),
                    "lane_heading_raw": round(lane_heading_raw, 4),
                    "lane_heading": round(lane_heading, 4),
                    "lane_total": round(lane_s, 4),
                },

                "edge": {
                    "left_urg": round(edge_left_urg, 4),
                    "right_urg": round(edge_right_urg, 4),
                    "left_component": round(edge_left_component, 4),
                    "right_component": round(edge_right_component, 4),
                    "edge_total": round(edge_s, 4),
                },

                "avoidance": {
                    "closest_vehicle": round(closest_vehicle, 4),
                    "avoid_urg": round(avoid_urg, 4),
                    "left_open": round(left_open, 4),
                    "right_open": round(right_open, 4),
                    "can_go_left": can_go_left,
                    "can_go_right": can_go_right,
                    "chosen_side": chosen_avoid_side,
                    "avoid_total": round(avoid_s, 4),
                },

                "steering": {
                    "merge_mode": merge_mode,
                    "weights": {
                        "avoid": w_avoid,
                        "edge": w_edge,
                        "lane": w_lane,
                        "nav": w_nav,
                    },
                    "signals": {
                        "avoid_s": round(avoid_s, 4),
                        "edge_s": round(edge_s, 4),
                        "lane_s": round(lane_s, 4),
                        "nav_s": round(nav_s, 4),
                    },
                    "contributions": {
                        "avoid": round(contrib_avoid, 4),
                        "edge": round(contrib_edge, 4),
                        "lane": round(contrib_lane, 4),
                        "nav": round(contrib_nav, 4),
                    },
                    "steer_raw_unclipped": round(steer_raw_unclipped, 4),
                    "steer_raw": round(steer_before_smoothing, 4),
                    "prev_steer": round(self._prev_steer, 4),
                    "final_steer": round(steer, 4),
                    "smoothing_lag": round(smoothing_lag, 4),
                },

                "throttle": {
                    "mode": throttle_base_mode,
                    "base": round(throttle_base, 4),
                    "steer_slowdown": round(steer_slowdown, 4),
                    "lane_error": round(lane_error, 4),
                    "lane_slowdown": round(lane_slowdown, 4),
                    "turn_slowdown": round(turn_slowdown, 4),
                    "unclipped": round(throttle_unclipped, 4),
                    "final": round(throttle, 4),
                },
            }

            if DEBUG_RAW_OBS:
                payload["raw_obs"] = [round(float(x), 4) for x in obs.tolist()]

            if DEBUG_FULL_LIDAR:
                payload["full_lidar"] = [
                    round(float(x), 4) for x in lidar["raw"].tolist()
                ]

            self._debug_print(payload)

        # -------------------------------------------------------------------
        # 8. Warnings for suspicious behavior
        # -------------------------------------------------------------------
        if DEBUG_EVENT_WARNINGS:
            if right_boundary < ROAD_EDGE_CAUTION and steer < 0:
                print(
                    f"[WARN] step={self._step} near RIGHT edge "
                    f"but final steer is RIGHT: "
                    f"rightB={right_boundary:.3f}, steer={steer:+.3f}, "
                    f"lane={lane_s:+.3f}, edge={edge_s:+.3f}, "
                    f"nav={nav_s:+.3f}, avoid={avoid_s:+.3f}"
                )

            if right_boundary < ROAD_EDGE_CAUTION and edge_s <= 0:
                print(
                    f"[WARN] step={self._step} near RIGHT edge "
                    f"but edge_s is not steering left: "
                    f"rightB={right_boundary:.3f}, edge_s={edge_s:+.3f}"
                )

            if lateral < 0.45 and lane_s <= 0:
                print(
                    f"[WARN] step={self._step} car is RIGHT of lane center "
                    f"but lane_s is not steering left: "
                    f"lat={lateral:.3f}, lane_s={lane_s:+.3f}"
                )

            if abs(smoothing_lag) > 0.20:
                print(
                    f"[WARN] step={self._step} large smoothing lag: "
                    f"raw={steer_raw:+.3f}, final={steer:+.3f}, "
                    f"lag={smoothing_lag:+.3f}"
                )

            if right_boundary < ROAD_EDGE_CAUTION and nav_s < 0:
                print(
                    f"[WARN] step={self._step} navigation wants RIGHT "
                    f"while near RIGHT edge: "
                    f"cmd={cmd}, nav_s={nav_s:+.3f}, "
                    f"rightB={right_boundary:.3f}"
                )

        self._prev_steer = steer
        self._step += 1

        return [steer, throttle]