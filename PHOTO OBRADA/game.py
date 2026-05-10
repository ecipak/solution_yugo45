import sys
import time
import numpy as np
from solution import Solution
from teacher_solution import TeacherSolution
from logger import ActionLogger, DatasetWriter
from control import ControlState
from pathlib import Path
import cv2
from perception_risk_module import PerceptionRiskModule

from metadrive.obs.state_obs import LidarStateObservation
from metadrive.component.sensors.rgb_camera import RGBCamera

# ---------------------------------------------------------------------------
# Dependency checks
# ---------------------------------------------------------------------------
try:
    import pygame
except ImportError:
    sys.exit("pygame not found. Install with:  pip install pygame")

try:
    from metadrive import MetaDriveEnv
except ImportError:
    sys.exit("MetaDrive not found. Install with:  pip install metadrive-simulator")

# ---------------------------------------------------------------------------
# CONFIG — tune these to feel how you like
# ---------------------------------------------------------------------------
CONFIG = {
    # Control ramping
    "STEER_STEP": 0.05,  # steering added per frame while A/D held
    "STEER_DECAY": 0.07,  # steering reduced per frame toward 0 on release
    "THROTTLE_STEP": 0.05,  # throttle added per frame while W held
    "THROTTLE_DECAY": 0.02,  # throttle reduced per frame toward 0 on W release
    "BRAKE_VALUE": -1,  # throttle value while S held (use 0.0 to just cut)
    "RESET_ON_SPACE": False,  # whether SPACE resets to zero
    # Simulation
    "MAX_STEPS": 10_000,  # safety limit
    "LOG_FILE": "user_input_log.json",
    "DATA_MODE": "model",  # "model" or "human" or "dagger" or "human_assist" or model
    "DATASET_FILE": f"datasets/driving_{int(time.time())}.jsonl",
    "SAVE_FRAMES": True,
    "FRAME_ROOT_DIR": "frames",
    "USE_PERCEPTION": True,
    "PERCEPTION_MODEL_PATH": "yolo_carla_best.pt",
    "FRAME_WIDTH": 640,
    "FRAME_HEIGHT": 360,
    "FRAME_JPEG_QUALITY": 90,
    "SHOW_STATUS": False,
    "FRAME_SAVE_EVERY": 10,
    "PERCEPTION_ACTIVE_EVERY": 5,
    "PERCEPTION_IDLE_EVERY": 60,
    "PERCEPTION_ACTIVE_HOLD_FRAMES": 40,
    "LIDAR_WAKE_NEAR": 0.45,
    "LIDAR_WAKE_DELTA": 0.05,
    "ENV_CONFIG": {
        "use_render": True,
        "manual_control": False,
        "traffic_density": 0.3,
        "num_scenarios": 8,
        "start_seed": 293,
        "map": "SOC",  # Straight, rOundabout, Curve
        "accident_prob": 0.0,
        "decision_repeat": 1,
    },
}


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

BAR_WIDTH = 40


def _bar(value: float, low: float = -1.0, high: float = 1.0) -> str:
    """Return an ASCII bar centred on zero."""
    fraction = (value - low) / (high - low)  # 0..1
    pos = int(fraction * BAR_WIDTH)
    bar = ["-"] * BAR_WIDTH
    center = BAR_WIDTH // 2
    # mark center
    bar[center] = "|"
    # mark value
    pos = max(0, min(BAR_WIDTH - 1, pos))
    bar[pos] = "#"
    return "[" + "".join(bar) + "]"






def print_controls():
    print("""
╔══════════════════════════════════════════════════════════════╗
║              MetaDrive Keyboard Controller                   ║
╠══════════════════════════════════════════════════════════════╣
║  A / D    Steer left / right  (auto-center decay on release) ║
║  W        Accelerate          (auto-decay on release)        ║
║  S        Brake / cut throttle (instant 0, stays 0 on rls)   ║
║  SPACE    Reset steering & throttle instantly (if enabled)   ║
║  Q / ESC  Quit and save log                                  ║
╠══════════════════════════════════════════════════════════════╣
║  Steer step   : 0.05 / frame   Steer decay  : 0.07 / frame   ║
║  Throttle step: 0.05 / frame   Throttle dec : 0.02 / frame   ║
╚══════════════════════════════════════════════════════════════╝
""")


def extract_config_from_solution(solution: Solution) -> dict:
    solution_config = solution.config

    result_config = {}

    if "image_observation" in solution_config:
        result_config = {"image_observation": solution_config["image_observation"]}

    if "sensors" in solution_config:
        result_config["sensors"] = solution_config["sensors"]

    vehicle = solution_config.get("vehicle_config", {})
    keys = "image_source"

    vehicle_config = {k: vehicle[k] for k in keys if k in vehicle}

    if vehicle_config:
        result_config["vehicle_config"] = vehicle_config

    return result_config


def get_lidar_observation(env):
    vehicle = env.agent
    lidar_sensor = env.engine.get_sensor("lidar")

    lidar_config = vehicle.config.get("lidar")
    num_lasers = lidar_config.get("num_lasers")
    distance = lidar_config.get("distance")
    show_lidar = vehicle.config.get("show_lidar", False)

    cloud_points, _ = lidar_sensor.perceive(
        vehicle,
        env.engine.physics_world.dynamic_world,
        num_lasers,
        distance,
        show_lidar,
    )

    return np.array(cloud_points)


def sim_out_to_dict(sim_out):
    obs, reward, terminated, truncated, info = sim_out
    return {
        "observation": obs,
        "reward": reward,
        "terminated": terminated,
        "truncated": truncated,
        "info": info,
    }


class Game:
    def _lidar_activity(self, obs):
        """
        Returns whether lidar sees something near or a meaningful recent change.
        Uses the same observation layout as the controller:
        obs[19:259] = 240 lidar rays.
        """
        if not isinstance(obs, np.ndarray) or len(obs) < 259:
            return False, {}

        lidar = obs[19:259]
        n = len(lidar)

        front_width = 18
        front_side_width = 28

        front = np.concatenate([
            lidar[:front_width],
            lidar[n - front_width:]
        ])

        front_right = lidar[front_width:front_width + front_side_width]
        front_left = lidar[n - front_width - front_side_width:n - front_width]

        signature = np.array([
            float(np.min(front)),
            float(np.min(front_left)),
            float(np.min(front_right)),
            float(np.mean(front)),
            float(np.mean(front_left)),
            float(np.mean(front_right)),
        ], dtype=np.float32)

        near = (
            min(signature[0], signature[1], signature[2])
            < float(self.config["LIDAR_WAKE_NEAR"])
        )

        changed = False
        max_delta = 0.0

        if self._prev_lidar_signature is not None:
            max_delta = float(np.max(np.abs(signature - self._prev_lidar_signature)))
            changed = max_delta > float(self.config["LIDAR_WAKE_DELTA"])

        self._prev_lidar_signature = signature

        return near or changed, {
            "near": near,
            "changed": changed,
            "max_delta": max_delta,
            "front_min": float(signature[0]),
            "front_left_min": float(signature[1]),
            "front_right_min": float(signature[2]),
        }

    def _get_rgb_frame(self, env):
        camera = env.engine.get_sensor("rgb_camera")
        frame_bgr = camera.perceive(to_float=False)
        return frame_bgr

    def __init__(self, config=CONFIG, intercepts=[]):
        self._prev_lidar_signature = None
        self._perception_active_until = -1
        self._last_perception_output = None
        self.loggers = []
        self.handlers = {}
        self.intercepts = intercepts
        self.config = config
        self.dataset_writer = DatasetWriter(self.config["DATASET_FILE"])
        self.episode_id = 0
        run_stamp = time.strftime("%Y%m%d_%H%M%S")
        self.frame_dir = Path(self.config["FRAME_ROOT_DIR"]) / f"run_{run_stamp}"
        self.frame_dir.mkdir(parents=True, exist_ok=True)

    def start(self):
        print_controls()

        # ------------------------------------------------------------------
        # Init pygame (for keyboard reading only — MetaDrive has its own GL)
        # ------------------------------------------------------------------
        pygame.init()
        # A small window just to capture key events; MetaDrive opens its own.
        pg_screen = pygame.display.set_mode((520, 60))
        pygame.display.set_caption("MetaDrive Controls (focus here for input)")

        # ------------------------------------------------------------------
        # Init helpers
        # ------------------------------------------------------------------
        control = ControlState(self.config)

        step = 0
        running = True

        # ------------------------------------------------------------------
        # Init solution
        # ------------------------------------------------------------------
        solution = Solution(self)
        teacher_solution = TeacherSolution(self)
        perception_module = None

        if self.config.get("USE_PERCEPTION", False):
            perception_module = PerceptionRiskModule(
                model_path=self.config["PERCEPTION_MODEL_PATH"],
                conf=0.10,
                imgsz=640,
                predict_ahead=1,   # because live input is every simulator frame
                min_history=5,
                max_history=10,
            )

        config = extract_config_from_solution(solution)
        self.config["ENV_CONFIG"].update(config)
        # Keep the normal 259-value lidar/state observation,
        # but also attach an RGB camera for frame capture.
        existing_sensors = dict(self.config["ENV_CONFIG"].get("sensors", {}))
        existing_sensors["rgb_camera"] = (
            RGBCamera,
            self.config["FRAME_WIDTH"],
            self.config["FRAME_HEIGHT"],
        )

        self.config["ENV_CONFIG"].update({
            "agent_observation": LidarStateObservation,
            "image_observation": True,
            "norm_pixel": False,
            "sensors": existing_sensors,
        })
        # ------------------------------------------------------------------
        # Init MetaDrive
        # ------------------------------------------------------------------
        print("[MetaDrive] Initializing environment …")
        env = MetaDriveEnv(self.config["ENV_CONFIG"])
        obs, info = env.reset()
        print("[MetaDrive] Environment ready.\n")

        sim_out = {
            "observation": obs,
            "reward": 0.0,
            "terminated": False,
            "truncated": False,
            "info": info,
        }
        # ------------------------------------------------------------------
        # Main loop
        # ------------------------------------------------------------------
        try:
            while running and step < self.config["MAX_STEPS"]:
                # --- Pygame event pump (must call to keep window responsive) ---
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False

                    # Call custom event handlers if subscribed
                    if event.type in self.handlers:
                        self.handlers[event.type](event)

                keys = pygame.key.get_pressed()

                # Q or ESC → quit
                if keys[pygame.K_q] or keys[pygame.K_ESCAPE]:
                    running = False
                    break

                # --- Update control state ---
                steering, throttle = control.update(keys)
                user_input = [steering, throttle]

                # MetaDrive's default observation doesn't include lidar, but some solutions may expect it - so we add it in if needed.
                obs = sim_out["observation"]  # observation dict


                if isinstance(obs, dict) and "lidar" not in obs:
                    obs["lidar"] = get_lidar_observation(env)

                # Possibly intercept or modify the observation before passing to the solution
                for intercept in self.intercepts:
                    obs = intercept(obs)

                sim_out["observation"] = obs
                                # Get current RGB camera frame in memory
                frame_bgr = self._get_rgb_frame(env)
                perception_output = self._last_perception_output

                lidar_triggered, lidar_activity = self._lidar_activity(obs)

                if lidar_triggered:
                    self._perception_active_until = max(
                        self._perception_active_until,
                        step + int(self.config["PERCEPTION_ACTIVE_HOLD_FRAMES"]),
                    )

                perception_active = step <= self._perception_active_until

                should_run_perception = False

                if perception_module is not None:
                    if perception_active:
                        should_run_perception = (
                            step % int(self.config["PERCEPTION_ACTIVE_EVERY"]) == 0
                        )
                    else:
                        should_run_perception = (
                            step % int(self.config["PERCEPTION_IDLE_EVERY"]) == 0
                        )

                    if should_run_perception:
                        # Only get the RGB frame when we truly need YOLO
                        frame_bgr = self._get_rgb_frame(env)

                        if frame_bgr is not None:
                            raw_perception = perception_module.process_frame(frame_bgr)

                            perception_output = {
                                "best_action": raw_perception.get("best_action"),
                                "action_risks": raw_perception.get("action_risks", {}),
                                "detections": raw_perception.get("detections", []),
                                "avg_prediction_iou": raw_perception.get("avg_prediction_iou"),
                                "ego_box": raw_perception.get("ego_box"),
                                "max_ego_iou": raw_perception.get("max_ego_iou", 0.0),
                                "danger": raw_perception.get("danger", False),
                                "danger_threshold": raw_perception.get("danger_threshold"),
                                "danger_objects": raw_perception.get("danger_objects", []),
                                "ran_this_frame": True,
                                "perception_active": perception_active,
                                "lidar_activity": lidar_activity,
                            }

                            self._last_perception_output = perception_output

                elif perception_output is not None:
                    perception_output = dict(perception_output)
                    perception_output["ran_this_frame"] = False
                    perception_output["perception_active"] = perception_active
                    perception_output["lidar_activity"] = lidar_activity

                info = sim_out.get("info", {}) or {}
                info["perception"] = perception_output
                sim_out["info"] = info


                                # Keep the exact pre-action state for the dataset
                obs_before = obs
                info_before = sim_out.get("info", {}) or {}

                # Neural model action from solution.py
                model_action = solution.do_iteration(sim_out, user_input=user_input)

                # Rule-based teacher action from teacher_solution.py
                teacher_action = teacher_solution.do_iteration(sim_out, user_input=user_input)

                data_mode = str(self.config.get("DATA_MODE", "controller")).lower()

                # Hold LEFT SHIFT when you want to take over steering
                human_override = keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]

                if data_mode == "human":
                    next_action = user_input
                    training_action = user_input
                    action_source = "human"

                elif data_mode == "controller":
                    next_action = teacher_action
                    training_action = teacher_action
                    action_source = "controller"

                elif data_mode == "dagger":
                    # Model drives, teacher labels
                    next_action = model_action
                    training_action = teacher_action
                    action_source = "dagger_controller"

                elif data_mode == "human_assist":
                    if human_override:
                        # You correct steering; controller keeps reliable throttle
                        next_action = [
                            float(user_input[0]),
                            float(teacher_action[1]),
                        ]

                        # Save your steering correction as the label
                        training_action = [
                            float(user_input[0]),
                            float(teacher_action[1]),
                        ]
                        action_source = "human_correction"
                    else:
                        # Model drives normally
                        next_action = model_action

                        # Teacher still labels the normal model-driven states
                        training_action = teacher_action
                        action_source = "dagger_controller"
                elif data_mode == "model":
                    # Model drives by itself
                    next_action = model_action
                    training_action = model_action
                    action_source = "model"
                else:
                    raise ValueError(
                        "DATA_MODE must be 'human', 'controller', 'dagger', 'human_assist', or 'model'"
                    )

                # Step the environment using the action that actually drives the car
                next_sim_out = sim_out_to_dict(env.step(next_action))

                # Save one full transition
                self.dataset_writer.log(
                    episode_id=self.episode_id,
                    step=step,
                    source=action_source,

                    observation=obs_before,

                    # Label used for future training
                    action_steering=float(training_action[0]),
                    action_throttle=float(training_action[1]),

                    # Action that actually drove the car
                    executed_steering=float(next_action[0]),
                    executed_throttle=float(next_action[1]),

                    human_override=bool(human_override),

                    human_steering=float(user_input[0]),
                    human_throttle=float(user_input[1]),

                    model_steering=float(model_action[0]),
                    model_throttle=float(model_action[1]),

                    teacher_steering=float(teacher_action[0]),
                    teacher_throttle=float(teacher_action[1]),

                    steering_disagreement=float(
                        abs(model_action[0] - teacher_action[0])
                    ),
                    throttle_disagreement=float(
                        abs(model_action[1] - teacher_action[1])
                    ),

                    navigation_command=info_before.get(
                        "navigation_command",
                        "forward",
                    ),

                    reward=float(next_sim_out.get("reward", 0.0)),
                    terminated=bool(next_sim_out.get("terminated", False)),
                    truncated=bool(next_sim_out.get("truncated", False)),

                    next_observation=next_sim_out.get("observation"),
                    next_info=next_sim_out.get("info", {}),
                )

                sim_out = next_sim_out

                # --- Log ---
                info = sim_out.get("info", {})

                self._notify_loggers(
                    step,
                    user_steering=steering,
                    user_throttle=throttle,
                    action_steering=float(next_action[0]),
                    action_throttle=float(next_action[1]),
                    reward=float(sim_out.get("reward", 0.0)),
                    terminated=bool(sim_out.get("terminated", False)),
                    truncated=bool(sim_out.get("truncated", False)),
                    speed=info.get("speed", None),
                    velocity=info.get("velocity", None),
                    position=info.get("position", None),
                    crash=info.get("crash", False),
                    out_of_road=info.get("out_of_road", False),
                    arrive_dest=info.get("arrive_dest", False),
                    info=info,
                )

                # --- Display ---

                # Refresh pygame display (tiny window; just keeps it alive)
                pg_screen.fill((20, 20, 20))
                font = pygame.font.SysFont("monospace", 13)
                pg_screen.blit(
                    font.render(
                        f"S:{steering:+.2f}  T:{throttle:+.2f}  step:{step}",
                        True,
                        (200, 230, 200),
                    ),
                    (8, 22),
                )
                pygame.display.flip()

                # --- Episode reset on termination ---
                if sim_out["terminated"] or sim_out["truncated"]:
                    self.episode_id += 1
                    print(f"\n[Episode ended at step {step}] Resetting …")
                    running = False  # Set to False to exit after one episode; set to True to keep going
                    _, _ = env.reset()
                    control.reset()

                step += 1

        except KeyboardInterrupt:
            print("\n[Interrupted by Ctrl+C]")

        finally:
            print("\n[Shutting down …]")
            env.close()
            pygame.quit()
            self._save_loggers()
            self._summarize_loggers()
            self.dataset_writer.close() 

    def subscribe_logger(self, logger: ActionLogger):
        self.loggers.append(logger)

    def _notify_loggers(self, step: int, **kwargs):
        for logger in self.loggers:
            logger.log(step, **kwargs)

    def _save_loggers(self):
        for logger in self.loggers:
            logger.save()

    def _summarize_loggers(self):
        for logger in self.loggers:
            logger.summary()

    def subscribe_event_handler(self, event_type, handler):
        """Subscribe a custom event handler function that will be called with (event) when the specified pygame event_type occurs.
        Example usage:
            def my_keydown_handler(event):
                if event.key == pygame.K_f:
                    print("F key was pressed!")

            game.subscribe_event_handler(pygame.KEYDOWN, my_keydown_handler)
        """
        self.handlers[event_type] = handler

    def unsubscribe_event_handler(self, event_type):
        """Unsubscribe a previously subscribed event handler for the specified pygame event_type."""
        if event_type in self.handlers:
            del self.handlers[event_type]
