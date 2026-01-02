"""
Render multiple pose variants for comparison.
Shows joint1=90, joint2=90, joint5=90 with varying joint3 and joint4.
"""

import numpy as np
import subprocess
import time

# Define variants
variants = [
    {
        "name": "Variant A - Light bend",
        "servo": [90, 90, 80, 80, 90],
        "description": "Joint3=80°, Joint4=80° (slight downward)"
    },
    {
        "name": "Variant B - Medium bend",
        "servo": [90, 90, 70, 70, 90],
        "description": "Joint3=70°, Joint4=70° (moderate downward)"
    },
    {
        "name": "Variant C - Mixed bend",
        "servo": [90, 90, 75, 80, 90],
        "description": "Joint3=75°, Joint4=80° (elbow more bent)"
    },
    {
        "name": "Variant D - Heavy elbow",
        "servo": [90, 90, 60, 75, 90],
        "description": "Joint3=60°, Joint4=75° (elbow heavily bent)"
    }
]

print("="*60)
print("POSE VARIANTS - Slightly Bent Downward")
print("="*60)
print("\nBase Configuration:")
print("  Joint1 (Base): 90° - centered")
print("  Joint2 (Shoulder): 90° - neutral/horizontal")
print("  Joint5 (Wrist2): 90° - neutral")
print("\nVariants show different amounts of downward bending:")
print()

for i, variant in enumerate(variants, 1):
    print(f"{i}. {variant['name']}")
    print(f"   {variant['description']}")
    print(f"   Servo angles: {variant['servo']}")
    
    # Convert to radians
    radians = [(s - 90) * np.pi / 180 for s in variant['servo']]
    print(f"   Radians: {[f'{r:.3f}' for r in radians]}")
    print()

print("="*60)
print("\nPress Enter to visualize each variant in PyBullet...")
print("Close the PyBullet window to see the next variant.")
print("="*60)

for i, variant in enumerate(variants, 1):
    input(f"\nPress Enter to view {variant['name']}...")
    
    # Convert to radians for visualization
    radians = [(s - 90) * np.pi / 180 for s in variant['servo']]
    radians_str = ' '.join([f'{r:.3f}' for r in radians])
    
    print(f"\nRendering {variant['name']}...")
    print(f"  {variant['description']}")
    
    # Run visualization
    cmd = f'python visualize_starting_pose.py --custom {radians_str}'
    subprocess.run(cmd, shell=True)

print("\n" + "="*60)
print("All variants displayed!")
print("="*60)
