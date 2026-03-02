from vpython import *
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

# ============================================================
# 1) INPUTS: change only this block for new projectile tests
# ============================================================

PARAMS = {
    # Launch configuration
    "launch_pos": vector(0, 1.1, 0),     # start at x=0 so no translation headaches
    "speed": 18*3.14*0.25,                       # m/s (calculated from arm_radius × angular_velocity)
    "theta_deg": 5,                   # degrees above horizontal
    "mass": 0.000004,                         # kg
    "radius": 0.1,                      # m (visual/geometry only - projectile radius)
    "arm_radius": 0.25,                 # m (25 cm) - radius of arm that launches projectile

    # Environment / integration
    "g": vector(0, -9.8, 0),             # m/s^2
    "dt": 0.001,                         # s
    "steps_per_second": 1000,            # rate(...) for animation

    # Stop condition (touching ground when center <= radius)
    "ground_y": 0.0,                     # top surface of ground at y=0
    "stop_at_contact": True,             # stop when ball touches ground

    # Visual preferences
    "follow_camera": True,
    "trail": True,
    "trail_retain": 600,
    "trail_interval": 2,

    # Bounce model (first bounce)
    "max_bounces": 1,                 # number of bounces to simulate (0 = no bounce)
    "restitution": 0.35,              # coefficient of restitution (0-1). 1 = perfectly elastic
    "ground_friction": 0.0,           # tangential speed loss factor on bounce (0-1). 0 = no loss
    "min_bounce_vy": 0.5,             # m/s; stop if post-bounce vertical speed is below this
}

# ============================================================
# 2) Scene setup (visual only)
# ============================================================

scene.title = "Range to radius and angular speed relation. Pre-lateral Impact analysis."
scene.width = 1300
scene.height = 900
scene.background = color.black
scene.forward = vector(-1, -0.1, -1)
scene.ambient = color.gray(0.7)

distant_light(direction=vector(1, -1, 0), color=color.white)
distant_light(direction=vector(-1, -0.2, -1), color=color.gray(0.8))

# Build ground relative to launch point so you can move launch_pos freely
launch_pos = PARAMS["launch_pos"]
ground_y = PARAMS["ground_y"]
ground_thickness = 0.4
ground = box(
    pos=vector(launch_pos.x, ground_y - ground_thickness/2, 0),
    size=vector(100, ground_thickness, 12),
    color=vector(0.25, 0.55, 0.25),
    shininess=0.2
)

# Axes indicator anchored near launch point (so it stays relevant)
axis_origin = vector(launch_pos.x - 2, ground_y, 0)
axis_len = 2
arrow(pos=axis_origin, axis=vector(axis_len, 0, 0), color=color.red, shaftwidth=0.03)
arrow(pos=axis_origin, axis=vector(0, axis_len, 0), color=color.green, shaftwidth=0.03)
arrow(pos=axis_origin, axis=vector(0, 0, axis_len), color=color.blue, shaftwidth=0.03)
label(pos=axis_origin + vector(axis_len, 0, 0), text="x", box=False, height=12, color=color.red)
label(pos=axis_origin + vector(0, axis_len, 0), text="y", box=False, height=12, color=color.green)
label(pos=axis_origin + vector(0, 0, axis_len), text="z", box=False, height=12, color=color.blue)

# HUD positioned relative to launch position
hud = label(
    pos=vector(launch_pos.x - 9.5, launch_pos.y + 4, 0),
    text="",
    height=14,
    box=False,
    color=color.white,
    opacity=0
)

# ============================================================
# 3) Simulation function (physics unchanged)
# ============================================================

def run_projectile(params: dict, return_range: bool = False):
    # Unpack
    g = params["g"]
    dt = params["dt"]
    steps_per_second = params["steps_per_second"]

    m = params["mass"]
    v0 = params["speed"]
    theta = params["theta_deg"] * pi / 180

    ground_y = params["ground_y"]
    stop_at_contact = params["stop_at_contact"]
    follow_camera = params["follow_camera"]
    launch_pos = params["launch_pos"]
    max_bounces = params.get("max_bounces", 0)
    restitution = params.get("restitution", 0.32)
    ground_friction = params.get("ground_friction", 0.0)
    min_bounce_vy = params.get("min_bounce_vy", 0.5)

    # Create projectile
    ball = sphere(
        pos=params["launch_pos"],
        radius=params["radius"],
        color=vector(1.0, 0.85, 0.2),
        shininess=0.9,
        make_trail=params["trail"],
        interval=params["trail_interval"],
        trail_color=vector(1.0, 0.7, 0.1)
    )

    # Copy initial position (avoid aliasing)
    r0 = vector(ball.pos.x, ball.pos.y, ball.pos.z)

    # Momentum initialisation (same physics as your code)
    ball.m = m
    ball.p = m * v0 * vector(cos(theta), sin(theta), 0)

    rho = 1.2
    R = 0.0004
    C = 0.47
    A = pi * R**2

    t = 0.0

    # Ground contact height (center of sphere at contact)
    y_contact = ground_y + ball.radius
    bounce_count = 0

    # Stop at first contact
    if stop_at_contact:
        max_bounces = 1

    # Run until we've used up bounces and the ball is below the contact height
    while True:
        rate(steps_per_second)
        
        # Calculate velocity (needed for drag)
        ball.v = ball.p / ball.m
        
        # Physics: gravity + air resistance (drag force)
        F_drag = -0.5 * rho * A * C * (ball.v.mag**2) * ball.v.norm()
        Fnet = ball.m * g + F_drag

        # Integrate
        ball.p = ball.p + Fnet * dt
        ball.pos = ball.pos + ball.p * dt / ball.m
        t = t + dt

        # Bounce handling (ground impact)
        if ball.pos.y <= y_contact:
            if bounce_count < max_bounces:
                # Snap to contact surface to avoid sinking
                ball.pos.y = y_contact

                v = ball.p / ball.m
                if v.y < 0:
                    # Reverse and damp vertical component
                    v.y = -restitution * v.y

                    # Optional tangential loss (x/z)
                    v.x = (1.0 - ground_friction) * v.x
                    v.z = (1.0 - ground_friction) * v.z

                    ball.p = ball.m * v
                    bounce_count += 1

                    # If bounce is too small, stop to avoid endless micro-bounces
                    if v.y < min_bounce_vy:
                        break
            else:
                # No bounces left
                break

        # Readouts (visual only)
        v = ball.p / ball.m
        dr = ball.pos - r0
        hud.text = (
            f"t = {t:0.3f} s\n"
            f"pos = <{ball.pos.x:0.2f}, {ball.pos.y:0.2f}, {ball.pos.z:0.2f}> m\n"
            f"v = <{v.x:0.2f}, {v.y:0.2f}, {v.z:0.2f}> m/s\n"
            f"dr = <{dr.x:0.2f}, {dr.y:0.2f}, {dr.z:0.2f}> m"
        )

        if follow_camera:
            # Camera follows projectile, maintaining height relative to launch position
            scene.center = vector(ball.pos.x, launch_pos.y + 0.7, 0)

    dr_final = ball.pos - r0
    range_magnitude = dr_final.mag
    
    print("dr final = ", dr_final, " m")
    print("t final = ", t, " s")
    print("range = ", range_magnitude, " m")
    print("bounces = ", bounce_count)
    
    if return_range:
        return range_magnitude

# ============================================================
# 4) Analysis Functions
# ============================================================

def analyze_speed_vs_range(base_params: dict, speed_min: float, speed_max: float, num_points: int = 20):
    """
    Analyze the effect of initial speed on projectile range.
    
    Args:
        base_params: Base parameter dictionary
        speed_min: Minimum speed value to test (m/s)
        speed_max: Maximum speed value to test (m/s)
        num_points: Number of speed values to test
    """
    speeds = np.linspace(speed_min, speed_max, num_points)
    ranges = []
    
    print(f"Analyzing speed vs range: {num_points} points from {speed_min} to {speed_max} m/s")
    
    for i, speed in enumerate(speeds):
        print(f"Running simulation {i+1}/{num_points}: speed = {speed:.2f} m/s")
        
        # Create modified params with new speed
        test_params = base_params.copy()
        test_params["speed"] = speed
        
        # Run simulation and collect range
        range_val = run_projectile(test_params, return_range=True)
        ranges.append(range_val)
        
        # Pause between simulations to allow viewing
        scene.pause()
    
    # Create plot
    plt.figure(figsize=(10, 6))
    plt.plot(speeds, ranges, 'b-o', linewidth=2, markersize=6)
    plt.xlabel('Initial Speed (m/s)', fontsize=12)
    plt.ylabel('Range (m)', fontsize=12)
    plt.title('Effect of Initial Speed on Projectile Range', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    return speeds, ranges

def analyze_radius_angular_velocity_vs_range(base_params: dict, 
                                               radius_range=None, 
                                               angular_vel_range=None, 
                                               fixed_radius=None,
                                               fixed_angular_vel=None,
                                               num_points: int = 15):
    """
    Analyze the effect of arm radius and angular velocity on projectile range.
    Since v = arm_radius × angular_velocity, this function can vary either or both.
    Note: radius_range refers to ARM radius (5-40 cm), not projectile radius.
    
    Args:
        base_params: Base parameter dictionary
        radius_range: [min, max] for arm radius sweep (m, typically 0.05-0.40). If None, uses fixed_radius
        angular_vel_range: [min, max] for angular velocity sweep (rad/s). If None, uses fixed_angular_vel
        fixed_radius: Fixed arm radius value when sweeping angular velocity (m)
        fixed_angular_vel: Fixed angular velocity when sweeping arm radius (rad/s)
        num_points: Number of points to test
    
    Returns:
        For 3D mode (both varied): (R_arm, Omega, ranges) - meshgrid arrays
        For 2D arm radius mode: (arm_radii, ranges) - numpy arrays
        For 2D angular velocity mode: (angular_vels, ranges) - numpy arrays
    """
    # Determine analysis mode
    if radius_range is not None and angular_vel_range is not None:
        # 3D surface plot: vary both
        mode = "3d"
        arm_radii = np.linspace(radius_range[0], radius_range[1], num_points)
        angular_vels = np.linspace(angular_vel_range[0], angular_vel_range[1], num_points)
        R_arm, Omega = np.meshgrid(arm_radii, angular_vels)
        speeds = R_arm * Omega  # v = arm_radius × angular_velocity
        ranges = np.zeros_like(R_arm)
        
        print(f"Analyzing 3D: {num_points}x{num_points} grid")
        print(f"Arm Radius: {radius_range[0]} to {radius_range[1]} m ({radius_range[0]*100:.1f} to {radius_range[1]*100:.1f} cm)")
        print(f"Angular velocity: {angular_vel_range[0]} to {angular_vel_range[1]} rad/s")
        
        total_sims = num_points * num_points
        sim_count = 0
        
        for i in range(num_points):
            for j in range(num_points):
                sim_count += 1
                arm_radius = arm_radii[i]
                angular_vel = angular_vels[j]
                speed = arm_radius * angular_vel
                
                print(f"Running simulation {sim_count}/{total_sims}: R_arm={arm_radius:.3f} m ({arm_radius*100:.1f} cm), ω={angular_vel:.2f} rad/s, v={speed:.2f} m/s")
                
                test_params = base_params.copy()
                test_params["speed"] = speed
                test_params["arm_radius"] = arm_radius  # Store arm radius for reference
                # Don't change projectile radius - it's separate
                
                range_val = run_projectile(test_params, return_range=True)
                ranges[j, i] = range_val  # Note: j,i because meshgrid
                
                scene.pause()
        
        # 3D surface plot
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        surf = ax.plot_surface(R_arm, Omega, ranges, cmap='viridis', alpha=0.8)
        ax.set_xlabel('Arm Radius (m)', fontsize=11)
        ax.set_ylabel('Angular Velocity (rad/s)', fontsize=11)
        ax.set_zlabel('Range (m)', fontsize=11)
        ax.set_title('Effect of Arm Radius and Angular Velocity on Range\n(v = arm_radius × angular_velocity)', 
                     fontsize=14, fontweight='bold')
        plt.colorbar(surf, ax=ax, shrink=0.5, aspect=20)
        plt.tight_layout()
        plt.show()
        
        return R_arm, Omega, ranges
        
    elif radius_range is not None:
        # 2D plot: vary arm radius, fixed angular velocity
        if fixed_angular_vel is None:
            # Use current speed and arm_radius to calculate angular velocity
            current_speed = base_params["speed"]
            current_arm_radius = base_params.get("arm_radius", base_params["radius"])  # Fallback to radius if arm_radius not set
            fixed_angular_vel = current_speed / current_arm_radius
        
        mode = "arm_radius"
        arm_radii = np.linspace(radius_range[0], radius_range[1], num_points)
        speeds = arm_radii * fixed_angular_vel
        ranges = []
        
        print(f"Analyzing arm radius vs range: {num_points} points")
        print(f"Arm Radius: {radius_range[0]} to {radius_range[1]} m ({radius_range[0]*100:.1f} to {radius_range[1]*100:.1f} cm)")
        print(f"Fixed angular velocity: {fixed_angular_vel:.2f} rad/s")
        
        for i, arm_radius in enumerate(arm_radii):
            speed = arm_radius * fixed_angular_vel
            print(f"Running simulation {i+1}/{num_points}: R_arm={arm_radius:.3f} m ({arm_radius*100:.1f} cm), v={speed:.2f} m/s")
            
            test_params = base_params.copy()
            test_params["speed"] = speed
            test_params["arm_radius"] = arm_radius  # Store arm radius for reference
            # Don't change projectile radius - it's separate
            
            range_val = run_projectile(test_params, return_range=True)
            ranges.append(range_val)
            
            scene.pause()
        
        # 2D plot
        plt.figure(figsize=(10, 6))
        plt.plot(arm_radii, ranges, 'g-o', linewidth=2, markersize=6)
        plt.xlabel('Arm Radius (m)', fontsize=12)
        plt.ylabel('Range (m)', fontsize=12)
        plt.title(f'Effect of Arm Radius on Range (ω = {fixed_angular_vel:.2f} rad/s, v = R_arm × ω)', 
                  fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        return arm_radii, ranges
        
    elif angular_vel_range is not None:
        # 2D plot: vary angular velocity, fixed arm radius
        if fixed_radius is None:
            fixed_radius = base_params.get("arm_radius", base_params["radius"])  # Use arm_radius if available
        
        mode = "angular_velocity"
        angular_vels = np.linspace(angular_vel_range[0], angular_vel_range[1], num_points)
        speeds = fixed_radius * angular_vels
        ranges = []
        
        print(f"Analyzing angular velocity vs range: {num_points} points")
        print(f"Angular velocity: {angular_vel_range[0]} to {angular_vel_range[1]} rad/s")
        print(f"Fixed arm radius: {fixed_radius:.3f} m ({fixed_radius*100:.1f} cm)")
        
        for i, angular_vel in enumerate(angular_vels):
            speed = fixed_radius * angular_vel
            print(f"Running simulation {i+1}/{num_points}: ω={angular_vel:.2f} rad/s, v={speed:.2f} m/s")
            
            test_params = base_params.copy()
            test_params["speed"] = speed
            test_params["arm_radius"] = fixed_radius  # Store arm radius for reference
            # Don't change projectile radius - it's separate
            
            range_val = run_projectile(test_params, return_range=True)
            ranges.append(range_val)
            
            scene.pause()
        
        # 2D plot
        plt.figure(figsize=(10, 6))
        plt.plot(angular_vels, ranges, 'r-o', linewidth=2, markersize=6)
        plt.xlabel('Angular Velocity (rad/s)', fontsize=12)
        plt.ylabel('Range (m)', fontsize=12)
        plt.title(f'Effect of Angular Velocity on Range (R_arm = {fixed_radius:.3f} m, v = R_arm × ω)', 
                  fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        return angular_vels, ranges
        
    else:
        raise ValueError("Must specify either radius_range or angular_vel_range (or both for 3D)")

# ============================================================
# 5) Run
# ============================================================

# Single simulation run
run_projectile(PARAMS)
scene.pause()

# ============================================================
# 6) Analysis Examples
# ============================================================

# Example 1: Analyze effect of initial speed on range
analyze_speed_vs_range(PARAMS, speed_min=10, speed_max=100, num_points=20)

# Example 2: Analyze effect of arm radius on range (with fixed angular velocity)
#Arm radius range: 5-40 cm (0.05-0.40 m)
#Current angular velocity is calculated from: v = R_arm × ω, so ω = v/R_arm
#analyze_radius_angular_velocity_vs_range(PARAMS, 
#                                           radius_range=[0.05, 0.40], 
#                                          num_points=15)

# Example 3: Analyze effect of angular velocity on range (with fixed arm radius)
#analyze_radius_angular_velocity_vs_range(PARAMS,
#                                           angular_vel_range=[18.85, 150.8],
#                                           fixed_radius=0.25,  # 25 cm arm radius
#                                           num_points=15)

# Example 4: 3D analysis of both arm radius and angular velocity
# For fertiliser spreaders: typical speeds are 3-24 rps (revolutions per second)
#analyze_radius_angular_velocity_vs_range(PARAMS,
#                                           radius_range=[0.05, 0.40],  # 5-40 cm arm radius
#                                           angular_vel_range=[18.85, 150.8],  # rad/s (3-24 rps)
#                                           num_points=10)
