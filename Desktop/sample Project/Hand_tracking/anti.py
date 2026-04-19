"""
Hand Tracking Antigravity Simulator
Controls:
  - Open palm = ANTIGRAVITY (objects float up)
  - Closed fist = NORMAL GRAVITY (objects fall)
  - Hand position X = control horizontal force
  - Pinch gesture = attract all objects to hand
"""

import cv2
import mediapipe as mp
import pygame
import random
import math
import sys
import threading

# ── Pygame setup ──────────────────────────────────────────────
pygame.init()
WIDTH, HEIGHT = 900, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("✋ Hand Antigravity Sim")
clock = pygame.time.Clock()

# ── Colors ────────────────────────────────────────────────────
BG        = (8, 8, 20)
PARTICLE  = (80, 200, 255)
GLOW      = (40, 100, 180)
ANTIGRAV  = (100, 255, 180)
NORMAL_G  = (255, 100, 100)
WHITE     = (255, 255, 255)
YELLOW    = (255, 220, 60)
PURPLE    = (180, 80, 255)

font_big  = pygame.font.SysFont("consolas", 28, bold=True)
font_sm   = pygame.font.SysFont("consolas", 16)

# ── Shared state from hand tracker ────────────────────────────
hand_state = {
    "detected": False,
    "open": False,        # True = antigravity
    "pinch": False,       # attract
    "hand_x": 0.5,        # normalized 0..1
    "hand_y": 0.5,
    "fingers": 0,
}

# ── Particle class ────────────────────────────────────────────
class Particle:
    def __init__(self):
        self.reset()

    def reset(self):
        self.x = random.uniform(50, WIDTH - 50)
        self.y = random.uniform(100, HEIGHT - 100)
        self.vx = random.uniform(-1, 1)
        self.vy = random.uniform(-1, 1)
        self.radius = random.randint(6, 18)
        self.color = random.choice([PARTICLE, ANTIGRAV, PURPLE, YELLOW])
        self.trail = []

    def update(self, gravity, hand_x_px, hand_y_px):
        # Trail
        self.trail.append((int(self.x), int(self.y)))
        if len(self.trail) > 12:
            self.trail.pop(0)

        if hand_state["pinch"] and hand_state["detected"]:
            # Attract toward hand
            dx = hand_x_px - self.x
            dy = hand_y_px - self.y
            dist = max(math.hypot(dx, dy), 1)
            force = 3000 / (dist * dist + 100)
            self.vx += (dx / dist) * force
            self.vy += (dy / dist) * force
        else:
            # Gravity
            self.vy += gravity * 0.3

            # Hand horizontal wind
            if hand_state["detected"]:
                wind = (hand_state["hand_x"] - 0.5) * 0.4
                self.vx += wind

        # Damping
        self.vx *= 0.98
        self.vy *= 0.98

        # Clamp speed
        speed = math.hypot(self.vx, self.vy)
        if speed > 12:
            self.vx = (self.vx / speed) * 12
            self.vy = (self.vy / speed) * 12

        self.x += self.vx
        self.y += self.vy

        # Bounce walls
        if self.x < self.radius:
            self.x = self.radius; self.vx *= -0.7
        if self.x > WIDTH - self.radius:
            self.x = WIDTH - self.radius; self.vx *= -0.7
        if self.y < self.radius:
            self.y = self.radius; self.vy *= -0.7
        if self.y > HEIGHT - self.radius:
            self.y = HEIGHT - self.radius; self.vy *= -0.7

    def draw(self, surface):
        # Draw trail
        for i, (tx, ty) in enumerate(self.trail):
            alpha = int(180 * i / len(self.trail))
            tr = max(1, int(self.radius * i / len(self.trail)))
            trail_surf = pygame.Surface((tr * 2, tr * 2), pygame.SRCALPHA)
            pygame.draw.circle(trail_surf, (*self.color, alpha), (tr, tr), tr)
            surface.blit(trail_surf, (tx - tr, ty - tr))

        # Glow
        glow_surf = pygame.Surface((self.radius * 4, self.radius * 4), pygame.SRCALPHA)
        pygame.draw.circle(glow_surf, (*self.color, 40), (self.radius * 2, self.radius * 2), self.radius * 2)
        surface.blit(glow_surf, (int(self.x) - self.radius * 2, int(self.y) - self.radius * 2))

        # Core
        pygame.draw.circle(surface, self.color, (int(self.x), int(self.y)), self.radius)
        pygame.draw.circle(surface, WHITE, (int(self.x) - self.radius // 3, int(self.y) - self.radius // 3), max(2, self.radius // 4))


# ── Hand Tracker (runs in background thread) ──────────────────
def run_hand_tracker():
    import time
    time.sleep(1)  # wait for pygame to init first

    # ── New MediaPipe 0.10+ API ──
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
    import urllib.request, os

    # Download model if not present
    model_path = "hand_landmarker.task"
    if not os.path.exists(model_path):
        print("[↓] Downloading hand landmark model (~8MB)...")
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
        try:
            urllib.request.urlretrieve(url, model_path)
            print("[✓] Model downloaded!")
        except Exception as e:
            print(f"[!] Model download failed: {e}")
            return

    options = HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[!] No webcam found.")
        return

    print("[✓] Webcam started. Show your hand!")

    with HandLandmarker.create_from_options(options) as detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Convert to MediaPipe Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_image)

            if result.hand_landmarks:
                lm = result.hand_landmarks[0]  # list of NormalizedLandmark

                hand_state["detected"] = True
                hand_state["hand_x"] = lm[0].x
                hand_state["hand_y"] = lm[0].y

                # Count raised fingers
                tips  = [8, 12, 16, 20]
                bases = [6, 10, 14, 18]
                count = sum(1 for t, b in zip(tips, bases) if lm[t].y < lm[b].y)
                if lm[4].x > lm[3].x:
                    count += 1

                hand_state["fingers"] = count
                hand_state["open"]    = count >= 4

                # Pinch detection
                pinch_dist = math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y)
                hand_state["pinch"] = pinch_dist < 0.05

                # Draw dots on webcam preview
                h, w = frame.shape[:2]
                for landmark in lm:
                    cx, cy = int(landmark.x * w), int(landmark.y * h)
                    cv2.circle(frame, (cx, cy), 4, (0, 255, 180), -1)
            else:
                hand_state["detected"] = False

            # Show small webcam feed
            small = cv2.resize(frame, (220, 160))
            cv2.imshow("Hand Tracker", small)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


# ── Start tracker in background ───────────────────────────────
tracker_thread = threading.Thread(target=run_hand_tracker, daemon=True)
tracker_thread.start()

# ── Particles ─────────────────────────────────────────────────
particles = [Particle() for _ in range(40)]

# ── Stars background ──────────────────────────────────────────
stars = [(random.randint(0, WIDTH), random.randint(0, HEIGHT), random.random()) for _ in range(120)]

# ── Main loop ─────────────────────────────────────────────────
def draw_stars(surface):
    for sx, sy, brightness in stars:
        c = int(brightness * 180)
        pygame.draw.circle(surface, (c, c, c), (sx, sy), 1)

def draw_hud(surface, gravity):
    # Mode indicator
    if not hand_state["detected"]:
        mode_text = "NO HAND DETECTED"
        mode_color = (160, 160, 160)
    elif hand_state["pinch"]:
        mode_text = f"✦ ATTRACT MODE"
        mode_color = YELLOW
    elif hand_state["open"]:
        mode_text = f"↑ ANTI-GRAVITY  [{hand_state['fingers']} fingers]"
        mode_color = ANTIGRAV
    else:
        mode_text = f"↓ GRAVITY  [{hand_state['fingers']} fingers]"
        mode_color = NORMAL_G

    label = font_big.render(mode_text, True, mode_color)
    surface.blit(label, (20, 16))

    # Gravity bar
    bar_w = 200
    bar_x, bar_y = 20, 58
    pygame.draw.rect(surface, (40, 40, 60), (bar_x, bar_y, bar_w, 14), border_radius=7)
    fill = int((gravity + 10) / 20 * bar_w)
    fill = max(0, min(bar_w, fill))
    bar_color = ANTIGRAV if gravity < 0 else NORMAL_G
    pygame.draw.rect(surface, bar_color, (bar_x, bar_y, fill, 14), border_radius=7)
    g_label = font_sm.render(f"g = {gravity:+.1f}", True, WHITE)
    surface.blit(g_label, (bar_x + bar_w + 8, bar_y - 2))

    # Controls help
    hints = [
        "Open palm  → Antigravity",
        "Closed fist → Normal gravity",
        "Pinch       → Attract objects",
        "Move hand   → Wind force",
        "R           → Reset particles",
    ]
    for i, h in enumerate(hints):
        hl = font_sm.render(h, True, (100, 120, 160))
        surface.blit(hl, (WIDTH - 240, 16 + i * 20))


running = True
gravity = 5.0   # positive = down, negative = up

while running:
    clock.tick(60)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_r:
                for p in particles:
                    p.reset()
            if event.key == pygame.K_ESCAPE:
                running = False

    # ── Update gravity target ──────────────────────────────
    if hand_state["detected"]:
        if hand_state["pinch"]:
            target_gravity = 0
        elif hand_state["open"]:
            target_gravity = -8.0   # antigravity!
        else:
            target_gravity = 8.0    # normal gravity
    else:
        target_gravity = 5.0        # default

    # Smooth gravity transition
    gravity += (target_gravity - gravity) * 0.08

    # Hand position in pixels
    hx = int(hand_state["hand_x"] * WIDTH)
    hy = int(hand_state["hand_y"] * HEIGHT)

    # ── Draw ──────────────────────────────────────────────
    screen.fill(BG)
    draw_stars(screen)

    # Draw hand cursor if detected
    if hand_state["detected"]:
        cursor_color = YELLOW if hand_state["pinch"] else (ANTIGRAV if hand_state["open"] else NORMAL_G)
        pygame.draw.circle(screen, cursor_color, (hx, hy), 18, 2)
        pygame.draw.circle(screen, (*cursor_color, 60), (hx, hy), 35, 1)
        if hand_state["pinch"]:
            for angle in range(0, 360, 45):
                rad = math.radians(angle + pygame.time.get_ticks() * 0.1)
                ex = hx + int(math.cos(rad) * 28)
                ey = hy + int(math.sin(rad) * 28)
                pygame.draw.circle(screen, YELLOW, (ex, ey), 3)

    # Update & draw particles
    for p in particles:
        p.update(gravity, hx, hy)
        p.draw(screen)

    draw_hud(screen, gravity)

    pygame.display.flip()

pygame.quit()
sys.exit()