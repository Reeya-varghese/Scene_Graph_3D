#!/usr/bin/env python3
import subprocess
import os

os.chdir('/Users/reeya/Downloads/scene_graph_3d')

# Set git configuration to avoid editor
os.environ['GIT_EDITOR'] = 'true'

try:
    # Try to abort any ongoing rebase
    subprocess.run(['git', 'rebase', '--abort'], capture_output=True)
except:
    pass

try:
    # Reset to origin/main
    result = subprocess.run(['git', 'reset', '--hard', 'origin/main'], capture_output=True, text=True)
    print("Reset output:", result.stdout, result.stderr)
    
    # Push to origin main
    result = subprocess.run(['git', 'push', '-u', 'origin', 'main'], capture_output=True, text=True)
    print("Push output:", result.stdout, result.stderr)
    print("Push return code:", result.returncode)
except Exception as e:
    print(f"Error: {e}")
