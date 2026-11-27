import math
import time
from dataclasses import dataclass, field

import cv2
import mediapipe as mp
import numpy as np
import pygame

from geometry import FACES, VERTICES, project, rotation_matrix

BLUE = (75, 144, 225)
INK = (155, 201, 250)
SIZE = (960, 640)
HOLD = 0.55


def clamp(value, low, high):
    return max(low, min(high, value))


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def fingers_extended(hand):
    return [distance(hand[i], hand[0]) > distance(hand[i - 2], hand[0]) * 1.12
            for i in (8, 12, 16, 20)]


@dataclass
class Scene:
    shape: str = 'cube'
    radius: float = 100
    pitch: float = 0.3
    yaw: float = 0.5
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    previous_right: tuple | None = None
    candidate: str | None = None
    candidate_since: float = 0
    latched: bool = False
    locked: bool = False
    status: str = 'Orbit'

    def update(self, hands, dt, now):
        left, right = hands.get('Left'), hands.get('Right')
        gesture = None
        if left and right:
            l, r = fingers_extended(left), fingers_extended(right)
            if l == [True, False, False, False] and r == l:
                gesture = 'cube'
            elif all(l) and all(r):
                gesture = 'sphere'
            elif not any(l) and not any(r):
                gesture = 'lock'

        if gesture != self.candidate:
            self.candidate, self.candidate_since, self.latched = gesture, now, False
        if gesture and not self.latched and now - self.candidate_since >= HOLD:
            if gesture == 'lock':
                self.locked = not self.locked
            elif not self.locked:
                self.shape = gesture
            self.latched = True

        if self.locked or gesture:
            self.previous_right = None
            self.velocity *= 0
            self.status = 'Locked' if self.locked else 'Gesture'
            return

        if left:
            span = max(distance(left[0], left[9]), 0.025)
            pinch = distance(left[4], left[8]) / span
            target = clamp(5 + (pinch - 0.10) / 1.3 * 175, 5, 180)
            self.radius += (target - self.radius) * (1 - math.exp(-dt * 12))

        if right:
            current = (right[9].x, right[9].y)
            if self.previous_right is not None:
                dx = current[0] - self.previous_right[0]
                dy = current[1] - self.previous_right[1]
                motion = np.clip(np.array([dy, dx]) * 7 / max(dt, 0.001), -8, 8)
                self.velocity = self.velocity * 0.55 + motion * 0.45
            self.previous_right = current
        else:
            self.previous_right = None
            self.velocity *= math.exp(-dt * 2.2)

        self.pitch += self.velocity[0] * dt
        self.yaw += self.velocity[1] * dt
        self.status = 'Spin' if np.linalg.norm(self.velocity) > 0.5 else 'Orbit'


def draw_cube(surface, center, scene):
    points = VERTICES @ rotation_matrix(scene.pitch, scene.yaw).T
    screen = project(points, center, scene.radius)
    ordered = sorted(FACES, key=lambda f: points[list(f), 2].mean())
    for face in ordered:
        p = [tuple(screen[i]) for i in face]
        normal = np.cross(points[face[1]] - points[face[0]], points[face[2]] - points[face[0]])
        normal /= np.linalg.norm(normal)
        light = 0.45 + 0.55 * max(0, np.dot(normal, np.array([0.2, 0.5, 0.84])))
        layer = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        pygame.draw.polygon(layer, (*[int(c * light) for c in BLUE], 64), p)
        surface.blit(layer, (0, 0))
        pygame.draw.aalines(surface, INK, True, p)


def sphere_texture(radius):
    surface = pygame.Surface((radius * 2 + 2, radius * 2 + 2), pygame.SRCALPHA)
    center = (radius + 1, radius + 1)
    for r in range(radius, 0, -2):
        t = r / radius
        shade = 0.35 + 0.65 * math.sqrt(max(0, 1 - t*t))
        pygame.draw.circle(surface, (*[int(c * shade) for c in BLUE], 95), center, r)
    pygame.draw.circle(surface, INK, center, radius, 1)
    return surface


def draw_sphere(surface, center, scene, cache):
    radius = max(2, round(scene.radius))
    if radius not in cache:
        if len(cache) >= 48:
            cache.pop(next(iter(cache)))
        cache[radius] = sphere_texture(radius)
    texture = cache[radius]
    surface.blit(texture, texture.get_rect(center=center))
    matrix = rotation_matrix(scene.pitch, scene.yaw)
    angles = np.linspace(0, 2 * math.pi, 65)
    lines = []
    for latitude in np.linspace(-math.pi/3, math.pi/3, 5):
        lines.append(np.column_stack((np.cos(angles)*math.cos(latitude),
                     np.full_like(angles, math.sin(latitude)), np.sin(angles)*math.cos(latitude))))
    for longitude in np.linspace(0, math.pi, 6, endpoint=False):
        lines.append(np.column_stack((np.cos(angles)*math.cos(longitude),
                     np.sin(angles), np.cos(angles)*math.sin(longitude))))
    for line in lines:
        rotated = line @ matrix.T
        projected = np.column_stack((center[0] + rotated[:, 0]*radius,
                                     center[1] - rotated[:, 1]*radius))
        for i in range(len(line)-1):
            if rotated[i, 2] >= 0 and rotated[i+1, 2] >= 0:
                pygame.draw.aaline(surface, INK, projected[i], projected[i+1])


def main():
    pygame.init()
    screen = pygame.display.set_mode(SIZE, pygame.RESIZABLE)
    pygame.display.set_caption('JARVIS | Gesture Interface')
    font = pygame.font.SysFont('monospace', 15)
    title = pygame.font.SysFont('monospace', 24, bold=True)
    clock = pygame.time.Clock()
    scene, cache = Scene(), {}
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        pygame.quit()
        raise RuntimeError('Cannot open webcam. Check camera permissions.')
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    try:
        with mp.solutions.hands.Hands(max_num_hands=2, model_complexity=0,
                min_detection_confidence=0.65, min_tracking_confidence=0.65) as tracker:
            running = True
            while running:
                dt = min(clock.tick(60) / 1000, 0.1)
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_1:
                            scene.shape = 'cube'
                        elif event.key == pygame.K_2:
                            scene.shape = 'sphere'
                        elif event.key == pygame.K_SPACE:
                            scene.locked = not scene.locked
                if not running:
                    break
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError('Webcam stopped delivering frames.')
                rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
                result = tracker.process(rgb)
                hands = {label.classification[0].label: hand.landmark for label, hand in zip(
                    result.multi_handedness or [], result.multi_hand_landmarks or [])}
                scene.update(hands, dt, time.monotonic())
                w, h = screen.get_size()
                screen.fill((7, 13, 24))
                for x in range(0, w, 40):
                    pygame.draw.line(screen, (14, 28, 43), (x, 0), (x, h))
                for y in range(0, h, 40):
                    pygame.draw.line(screen, (14, 28, 43), (0, y), (w, y))
                center = (w // 2, h // 2)
                if scene.shape == 'cube':
                    draw_cube(screen, center, scene)
                else:
                    draw_sphere(screen, center, scene, cache)
                screen.blit(title.render('JARVIS / INTERFACE', True, INK), (20, 18))
                for i, line in enumerate((f'OBJECT  {scene.shape.upper()}', f'MODE    {scene.status.upper()}',
                                          f'SIZE    {scene.radius:05.1f}', f'HANDS   {len(hands)}')):
                    screen.blit(font.render(line, True, INK), (20, 58 + 21*i))
                preview = pygame.surfarray.make_surface(np.swapaxes(rgb, 0, 1))
                preview = pygame.transform.smoothscale(preview, (160, 120))
                screen.blit(preview, (max(0, w-180), 20))
                screen.blit(font.render('1 cube   2 sphere   SPACE lock   ESC exit', True, INK), (20, h-28))
                pygame.display.flip()
    finally:
        camera.release()
        pygame.quit()


if __name__ == '__main__':
    main()
