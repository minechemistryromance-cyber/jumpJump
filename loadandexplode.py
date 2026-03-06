import math
import random
from dataclasses import dataclass, field
from typing import List, Tuple, Dict
import pygame

Vec2 = Tuple[float, float]

WIDTH, HEIGHT = 1000, 700
GRAVITY = 0.5
PARTICLE_RADIUS = 6
NUM_PARTICLES = 250
CELL_SIZE = 40

# Physics constants
AIR_DRAG = 0.999          # Air resistance (1.0 = no drag)
FRICTION = 0.95           # Ground friction coefficient
RESTITUTION = 0.85        # Bounciess (coefficient of restitution)
COLLISION_ITERATIONS = 2  # Multiple iterations for stability


def vec_add(a: Vec2, b: Vec2) -> Vec2:
    return a[0] + b[0], a[1] + b[1]


def vec_sub(a: Vec2, b: Vec2) -> Vec2:
    return a[0] - b[0], a[1] - b[1]


def vec_mul(a: Vec2, s: float) -> Vec2:
    return a[0] * s, a[1] * s


def vec_dot(a: Vec2, b: Vec2) -> float:
    return a[0] * b[0] + a[1] * b[1]


def vec_length(a: Vec2) -> float:
    return math.hypot(a[0], a[1])


def vec_normalize(a: Vec2) -> Vec2:
    length = vec_length(a)
    if length == 0:
        return (0.0, 0.0)
    return (a[0] / length, a[1] / length)


@dataclass
class Particle:
    pos: Vec2
    vel: Vec2
    color: Tuple[int, int, int]
    mass: float = 1.0
    radius: float = PARTICLE_RADIUS

    def kinetic_energy(self) -> float:
        speed = vec_length(self.vel)
        return 0.5 * self.mass * speed * speed

    def momentum(self) -> Vec2:
        return vec_mul(self.vel, self.mass)

    def apply_force(self, force: Vec2, dt: float = 1.0):
        # F = ma -> a = F/m -> dv = a*dt
        acceleration = vec_mul(force, dt / self.mass)
        self.vel = vec_add(self.vel, acceleration)

    def update(self, dt: float = 1.0):
        # Apply gravity (F = mg)
        gravity_force = (0, GRAVITY * self.mass)
        self.apply_force(gravity_force, dt)

        # Apply air drag (quadratic drag approximation simplified)
        self.vel = vec_mul(self.vel, AIR_DRAG)

        # Update position using velocity
        self.pos = vec_add(self.pos, vec_mul(self.vel, dt))

        # Handle boundary collisions with proper physics
        x, y = self.pos
        vx, vy = self.vel
        on_ground = False

        if x < self.radius:
            x = self.radius
            vx = -vx * RESTITUTION

        if x > WIDTH - self.radius:
            x = WIDTH - self.radius
            vx = -vx * RESTITUTION

        if y < self.radius:
            y = self.radius
            vy = -vy * RESTITUTION

        if y > HEIGHT - self.radius:
            y = HEIGHT - self.radius
            vy = -vy * RESTITUTION
            on_ground = True
            # Apply friction when on ground
            vx *= FRICTION

        self.pos = (x, y)
        self.vel = (vx, vy)

    def draw(self, screen):
        # Draw particle with slight 3D effect based on velocity
        speed = vec_length(self.vel)
        brightness = min(255, int(150 + speed * 5))
        color = (
            min(255, int(self.color[0] * brightness / 200)),
            min(255, int(self.color[1] * brightness / 200)),
            min(255, int(self.color[2] * brightness / 200)),
        )
        pygame.draw.circle(screen, color, (int(self.pos[0]), int(self.pos[1])), int(self.radius))
        # Highlight
        highlight_pos = (int(self.pos[0] - self.radius * 0.3), int(self.pos[1] - self.radius * 0.3))
        pygame.draw.circle(screen, (255, 255, 255), highlight_pos, max(1, int(self.radius * 0.25)))


class SpatialGrid:
    def __init__(self):
        self.cells: Dict[Tuple[int, int], List[Particle]] = {}

    def _cell_coords(self, pos: Vec2) -> Tuple[int, int]:
        return int(pos[0] // CELL_SIZE), int(pos[1] // CELL_SIZE)

    def clear(self):
        self.cells.clear()

    def insert(self, particle: Particle):
        cell = self._cell_coords(particle.pos)
        self.cells.setdefault(cell, []).append(particle)

    def nearby(self, particle: Particle) -> List[Particle]:
        cx, cy = self._cell_coords(particle.pos)
        neighbors = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                neighbors.extend(self.cells.get((cx + dx, cy + dy), []))
        return neighbors


def resolve_collision(p1: Particle, p2: Particle):
    """Elastic collision with momentum and energy conservation."""
    delta = vec_sub(p1.pos, p2.pos)
    dist = vec_length(delta)
    min_dist = p1.radius + p2.radius

    if dist == 0 or dist >= min_dist:
        return

    # Normalize collision vector
    norm = vec_mul(delta, 1 / dist)

    # Separate particles (position correction)
    overlap = min_dist - dist
    total_mass = p1.mass + p2.mass
    p1.pos = vec_add(p1.pos, vec_mul(norm, overlap * p2.mass / total_mass))
    p2.pos = vec_sub(p2.pos, vec_mul(norm, overlap * p1.mass / total_mass))

    # Relative velocity
    rel_vel = vec_sub(p1.vel, p2.vel)
    rel_vel_normal = vec_dot(rel_vel, norm)

    # Don't resolve if velocities are separating
    if rel_vel_normal > 0:
        return

    # Calculate impulse using conservation of momentum and restitution
    # j = -(1 + e) * v_rel · n / (1/m1 + 1/m2)
    impulse_magnitude = -(1 + RESTITUTION) * rel_vel_normal / (1 / p1.mass + 1 / p2.mass)

    impulse = vec_mul(norm, impulse_magnitude)

    # Apply impulse to velocities (preserves momentum)
    p1.vel = vec_add(p1.vel, vec_mul(impulse, 1 / p1.mass))
    p2.vel = vec_sub(p2.vel, vec_mul(impulse, 1 / p2.mass))


def create_particles(n: int) -> List[Particle]:
    particles = []
    for _ in range(n):
        # Vary mass with radius for more interesting dynamics
        radius = random.uniform(4, 10)
        mass = radius ** 2 * 0.1  # Mass proportional to area
        particles.append(
            Particle(
                pos=(random.uniform(100, WIDTH - 100), random.uniform(50, HEIGHT - 300)),
                vel=(random.uniform(-3, 3), random.uniform(-3, 3)),
                color=(random.randint(100, 255), random.randint(100, 255), random.randint(100, 255)),
                mass=mass,
                radius=radius,
            )
        )
    return particles


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Physics Particle Simulation")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 14)

    particles = create_particles(NUM_PARTICLES)
    grid = SpatialGrid()

    running = True
    while running:
        dt = clock.tick(60) / 16.67  # Normalize to ~60fps

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                # Add explosion force from mouse click
                mx, my = pygame.mouse.get_pos()
                for p in particles:
                    delta = vec_sub(p.pos, (mx, my))
                    dist = vec_length(delta)
                    if dist > 0 and dist < 150:
                        force_mag = 500 / (dist + 10)
                        force_dir = vec_normalize(delta)
                        p.apply_force(vec_mul(force_dir, force_mag * p.mass), dt)

        screen.fill((10, 10, 20))

        # Multiple collision iterations for stability
        for _ in range(COLLISION_ITERATIONS):
            grid.clear()
            for p in particles:
                grid.insert(p)

            for p in particles:
                for other in grid.nearby(p):
                    if other is not p:
                        resolve_collision(p, other)

        # Calculate total energy for display
        total_ke = sum(p.kinetic_energy() for p in particles)
        total_pe = sum(p.mass * GRAVITY * (HEIGHT - p.pos[1]) for p in particles)

        for p in particles:
            p.update(dt)
            p.draw(screen)

        # Display physics info
        info_text = f"KE: {total_ke:.0f}  PE: {total_pe:.0f}  Total: {total_ke + total_pe:.0f}  FPS: {clock.get_fps():.0f}"
        text_surface = font.render(info_text, True, (200, 200, 200))
        screen.blit(text_surface, (10, 10))

        hint_text = "Click to create explosion"
        hint_surface = font.render(hint_text, True, (150, 150, 150))
        screen.blit(hint_surface, (10, 30))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()